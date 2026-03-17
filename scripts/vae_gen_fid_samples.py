"""
Reconstruct the CIFAR-10 validation set using a VAE and save as individual images.
Note this doesn't actually compute an FID value, it just saves the images

Usage:
    uv run vae_gen_fid_samples.py <vae_run> <output_dir> --batch_size 100
"""
import os
import torch
import torch.nn as nn
import argparse
import torchvision.utils as vutils
from minildm.utils import load_model_from_run
from minildm.data import get_cifar10_dataloaders, CIFAR10Config
from tqdm import tqdm
from pathlib import Path

def main():
    # Get project root (parent of 'scripts')
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Reconstruct CIFAR10 validation set using VAE and save as PNG")
    parser.add_argument("vae_run", type=str, help="Path to VAE Hydra run directory")
    parser.add_argument("output_dir", type=str, help="Path to output directory")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size for reconstruction")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vae_checkpoint_prefix", type=str, default="best_val", choices=["best_val", "best_fid", "current", "best", "checkpoint"], help="Load specific weights prefix")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    print(f"Loading VAE from {args.vae_run}")
    vae = load_model_from_run(args.vae_run, device=device, checkpoint_prefix=args.vae_checkpoint_prefix)
    vae.eval()
    
    # Load CIFAR10 validation set
    data_cfg = CIFAR10Config(batch_size=args.batch_size, root=str(PROJECT_ROOT / "data"))
    _, val_loader = get_cifar10_dataloaders(data_cfg, device=device)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Reconstructing validation set into {output_dir}...")
    
    count = 0
    with torch.no_grad():
        for batch in tqdm(val_loader):
            images, _ = batch
            images = images.to(device)
            
            reconstructions = vae(images)
            
            # Un-normalize from [-1, 1] to [0, 1]
            reconstructions = (reconstructions + 1) / 2
            reconstructions = reconstructions.clamp(0, 1)
            
            for i in range(reconstructions.shape[0]):
                sample = reconstructions[i]
                sample_path = output_dir / f"{count:05d}.png"
                vutils.save_image(sample, sample_path, nrow=1, padding=0, normalize=False)
                count += 1
                
    print(f"Done. Reconstructed {count} images.")

if __name__ == "__main__":
    main()
