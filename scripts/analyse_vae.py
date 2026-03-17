"""
Visualize VAE reconstructions by comparing original images with their reconstructions.

Example Usage:
    uv run scripts/analyse_vae.py <run_dir> --checkpoint_prefix best_val
"""
import os
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from hydra.utils import instantiate
from typing import Optional, Union, Tuple
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from minildm.data import get_cifar10_dataloaders, CIFAR10Config
import re
from pathlib import Path

from minildm.utils import load_model_from_run

if __name__ == "__main__":
    import argparse
    # Get project root (parent of 'scripts')
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Load VAE and visualize reconstructions")
    parser.add_argument("run_dir", type=str, help="Path to Hydra run directory")
    parser.add_argument("--device", type=str, default="cpu", help="Device to load model on")
    parser.add_argument("--use_ema", action="store_true", help="Load EMA weights if available")
    parser.add_argument("--checkpoint_prefix", type=str, default="best_val", choices=["best_val", "best_fid", "current", "best"], help="Load specific weights prefix")
    
    args = parser.parse_args()
    
    try:
        model = load_model_from_run(args.run_dir, device=args.device, use_ema=args.use_ema, checkpoint_prefix=args.checkpoint_prefix)
        print("Model loaded successfully!")
        
        # Ensure deterministic reconstruction
        model.reg.sample = False
        
        # Load validation data
        data_cfg = CIFAR10Config(root=str(PROJECT_ROOT / "data"), batch_size=25)
        _, val_loader = get_cifar10_dataloaders(data_cfg, device=torch.device(args.device))
        
        # Get a batch of images
        images, _ = next(iter(val_loader))
        images = images.to(args.device)
        
        # Run reconstruction
        with torch.no_grad():
            reconstructions = model(images)
        
        print(f"Reconstruction successful. Images shape: {images.shape}, Reconstructions shape: {reconstructions.shape}")
        
        # Prepare for visualization
        # Un-normalize from [-1, 1] to [0, 1]
        images = (images + 1) / 2
        reconstructions = (reconstructions + 1) / 2
        
        # Clamp to [0, 1] to avoid clipping warnings
        images = images.clamp(0, 1)
        reconstructions = reconstructions.clamp(0, 1)
        
        # Limit to 25 images
        images = images[:25]
        reconstructions = reconstructions[:25]
        
        # Create a grid: 5x5 originals and 5x5 reconstructions side-by-side
        # We can create a 5x10 grid where each row has 5 originals followed by 5 reconstructions
        combined = []
        for i in range(5):
            combined.append(images[i*5 : (i+1)*5])
            combined.append(reconstructions[i*5 : (i+1)*5])
        combined = torch.cat(combined, dim=0)
        
        grid = vutils.make_grid(combined, nrow=5, padding=2, normalize=False)
        
        # Extract date and time for organized output
        # Assuming run_dir has outputs/YYYY-MM-DD/HH-MM-SS or similar
        # We'll try to find YYYY-MM-DD followed by HH-MM-SS
        match = re.search(r"(\d{4}-\d{2}-\d{2})[/\\](\d{2}-\d{2}-\d{2})", args.run_dir)
        if match:
            date_str, time_str = match.groups()
            output_dir = PROJECT_ROOT / "analysis" / date_str / time_str
        else:
            output_dir = PROJECT_ROOT / "analysis" / "unknown"
            
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "reconstructions.png"
        
        # Save Using Matplotlib for better control (optional but good for showing)
        plt.figure(figsize=(15, 15))
        plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
        plt.axis("off")
        plt.title(f"VAE Reconstructions (Sample Z: {model.reg.sample})\n Even rows: Originals, Odd rows: Reconstructions")
        plt.tight_layout()
        plt.savefig(output_path)
        print(f"Reconstructions saved to {output_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
