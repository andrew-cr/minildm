"""
Generate a large set of decoded samples from a Flow Matching model for FID evaluation.
Note this script doesn't actually compute FID, it just saves the images.
To find an FID value, use the flow_model_fid.py script.

Example Usage:
    uv run flow_model_gen_fid_samples.py <flow_run> <vae_run> <output_dir> --num_samples 10000 --batch_size 100
"""
import os
import torch
import torch.nn as nn
import argparse
import re
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from minildm.utils import load_model_from_run
from minildm.sampling import euler_solve
import math
from tqdm import tqdm
from pathlib import Path

def main():
    # Get project root (parent of 'scripts')
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Sample from a Flow Matching model and decode with VAE")
    parser.add_argument("flow_run", type=str, help="Path to Flow Matching Hydra run directory")
    parser.add_argument("vae_run", type=str, help="Path to VAE Hydra run directory")
    parser.add_argument("output_dir", type=str, help="Path to output directory")
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of images to sample")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size for sampling")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of Euler steps")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_ema", action="store_true", help="Load EMA weights if available")
    parser.add_argument("--vae_checkpoint_prefix", type=str, default="best_val", choices=["best_val", "best_fid", "current", "best", "checkpoint"], help="Load specific weights prefix")
    parser.add_argument("--flow_checkpoint_prefix", type=str, default="current", choices=["best_val", "best_fid", "current", "best", "checkpoint"], help="Load specific weights prefix")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    print(f"Loading VAE from {args.vae_run}")
    vae = load_model_from_run(args.vae_run, device=device, checkpoint_prefix=args.vae_checkpoint_prefix)
    
    print(f"Loading Flow Matching model from {args.flow_run}")
    flow_model = load_model_from_run(args.flow_run, device=device, use_ema=args.use_ema, checkpoint_prefix=args.flow_checkpoint_prefix)

    flow_model.network = torch.compile(
        flow_model.network,
        fullgraph=True,      # Forces an error if the model can't be compiled into a single graph
        mode="max-autotune", # Spends extra time finding the best convolution kernels
        dynamic=False,       # Explicitly tell the compiler shapes will not change
    )
    
    # Get latent shape from flow model config or by looking at its architecture
    latent_channels = flow_model.network.in_channels
    latent_size = int(math.sqrt(flow_model.network.num_patches))
    
    print(f"Sampling {args.num_samples} latents with {args.num_steps} steps...")
    x0 = torch.randn((args.num_samples, latent_channels, latent_size, latent_size), device=device)
    
    y = torch.randint(0, 10, (x0.shape[0],), device=device)

    assert args.num_samples % args.batch_size == 0, "Batch size must divide num samples equally"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)  # don't want to overwrite samples, caller must delete samples
    
    with torch.no_grad():
        for b_idx in tqdm(range(args.num_samples // args.batch_size)):
            x0_batch = x0[b_idx*args.batch_size:(b_idx+1)*args.batch_size]
            y_batch = y[b_idx*args.batch_size:(b_idx+1)*args.batch_size]
            
            if args.precision == "fp16":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    latents = euler_solve(flow_model, x0_batch, args.num_steps, y=y_batch, cfg_scale=args.cfg_scale)
            elif args.precision == "bf16":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    latents = euler_solve(flow_model, x0_batch, args.num_steps, y=y_batch, cfg_scale=args.cfg_scale)
            elif args.precision == "fp32":
                latents = euler_solve(flow_model, x0_batch, args.num_steps, y=y_batch, cfg_scale=args.cfg_scale)
            else:
                raise ValueError(f"Unknown precision: {args.precision}")
            # VAE decoding
            samples = vae.decode(latents)
            
            # Un-normalize from [-1, 1] to [0, 1]
            samples = (samples + 1) / 2
            samples = samples.clamp(0, 1)
            
            for i in range(samples.shape[0]):
                sample = samples[i]
                sample_path = output_dir / f"{b_idx*args.batch_size + i:05d}.png"
                vutils.save_image(sample, sample_path, nrow=1, padding=0, normalize=False)
                
if __name__ == "__main__":
    main()