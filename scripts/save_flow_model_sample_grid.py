"""
Generate and save a grid of samples as a single image from a Flow Matching model.

Usage:
    uv run save_flow_model_sample_grid.py <flow_run> <vae_run> --num_samples 25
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
from pathlib import Path

def main():
    # Get project root (parent of 'scripts')
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Sample from a Flow Matching model and decode with VAE")
    parser.add_argument("flow_run", type=str, help="Path to Flow Matching Hydra run directory")
    parser.add_argument("vae_run", type=str, help="Path to VAE Hydra run directory")
    parser.add_argument("--num_samples", type=int, default=25, help="Number of images to sample")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of Euler steps")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_ema", action="store_true", help="Load EMA weights if available")
    parser.add_argument("--vae_checkpoint_prefix", type=str, default="best_val", choices=["best_val", "best_fid", "current", "best", "checkpoint"], help="Load specific weights prefix")
    parser.add_argument("--flow_checkpoint_prefix", type=str, default="best_val", choices=["best_val", "best_fid", "current", "best", "checkpoint"], help="Load specific weights prefix")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    print(f"Loading VAE from {args.vae_run}")
    vae = load_model_from_run(args.vae_run, device=device, checkpoint_prefix=args.vae_checkpoint_prefix)
    
    print(f"Loading Flow Matching model from {args.flow_run}")
    flow_model = load_model_from_run(args.flow_run, device=device, use_ema=args.use_ema, checkpoint_prefix=args.flow_checkpoint_prefix)
    
    # Get latent shape from flow model config or by looking at its architecture
    latent_channels = flow_model.network.in_channels
    latent_size = int(math.sqrt(flow_model.network.num_patches))
    
    print(f"Sampling {args.num_samples} latents with {args.num_steps} steps...")
    x0 = torch.randn((args.num_samples, latent_channels, latent_size, latent_size), device=device)
    
    y = torch.randint(0, 10, (x0.shape[0],), device=device)
    
    with torch.no_grad():
        latents = euler_solve(flow_model, x0, args.num_steps, y=y, cfg_scale=args.cfg_scale)
        
        print(f"Decoding {args.num_samples} latents...")
        # VAE decoding
        samples = vae.decode(latents)
        
        # Un-normalize from [-1, 1] to [0, 1]
        samples = (samples + 1) / 2
        samples = samples.clamp(0, 1)
        
        # Save results
        match = re.search(r"(\d{4}-\d{2}-\d{2})[/\\](\d{2}-\d{2}-\d{2})", args.flow_run)
        if match:
            date_str, time_str = match.groups()
            output_dir = PROJECT_ROOT / "analysis" / date_str / time_str
        else:
            raise ValueError("No match found")
            
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "samples.png"
        
        grid = vutils.make_grid(samples, nrow=int(args.num_samples**0.5), padding=2, normalize=False)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
        plt.axis("off")
        plt.title(f"Flow Matching Samples ({args.num_steps} steps)")
        plt.tight_layout()
        plt.savefig(output_path)
        print(f"Samples saved to {output_path}")

if __name__ == "__main__":
    main()
