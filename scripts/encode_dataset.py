"""
Encode the CIFAR-10 dataset into latents using a pretrained VAE and save to disk.

Example Usage:
    uv run encode_dataset.py <run_dir> --batch_size 256
"""
import os
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from hydra.utils import instantiate
from typing import Optional, Union, Tuple
import re
from minildm.data import get_cifar10_dataloaders, CIFAR10Config
from tqdm import tqdm
from pathlib import Path

from minildm.utils import load_model_from_run

@torch.no_grad()
def encode_dataset(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    all_latents = []
    all_labels = []
    
    for batch in tqdm(loader, desc="Encoding"):
        images = batch[0].to(device)
        latents = model.encode(images)
        all_latents.append(latents.cpu())
        labels = batch[1]
        all_labels.append(labels.cpu())
        
    return torch.cat(all_latents, dim=0), torch.cat(all_labels, dim=0)

if __name__ == "__main__":
    import argparse
    # Get project root (parent of 'scripts')
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Encode CIFAR10 dataset using pretrained VAE")
    parser.add_argument("run_dir", type=str, help="Path to Hydra run directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run encoding on")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for encoding")
    parser.add_argument("--use_ema", action="store_true", help="Load EMA weights if available")
    parser.add_argument("--checkpoint_prefix", type=str, default="best_val", choices=["best_val", "best_fid", "current", "best", "checkpoint"], help="Load specific weights prefix")
    
    args = parser.parse_args()
    device = torch.device(args.device)
    
    try:
        # Load VAE
        model = load_model_from_run(args.run_dir, device=device, use_ema=args.use_ema, checkpoint_prefix=args.checkpoint_prefix)
        print("Model loaded successfully!")
        
        # Ensure deterministic encoding
        model.reg.sample = False
        
        # Load CIFAR10 data
        data_cfg = CIFAR10Config(root=str(PROJECT_ROOT / "data"), batch_size=args.batch_size)
        train_loader, val_loader = get_cifar10_dataloaders(data_cfg, device=device)
        
        # Extract date and time from run_dir for directory naming
        # Assuming run_dir has outputs/YYYY-MM-DD/HH-MM-SS/...
        match = re.search(r"(\d{4}-\d{2}-\d{2})[/\\](\d{2}-\d{2}-\d{2})", args.run_dir)
        if match:
            date_str = match.group(1)
            time_str = match.group(2)
            timestamp = f"{date_str}_{time_str}"
        else:
            raise ValueError(f"Could not find date and time in run_dir: {args.run_dir}")
            
        output_dir = PROJECT_ROOT / "data" / f"latents_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Encode train set
        print("Encoding train set...")
        train_latents, train_labels = encode_dataset(model, train_loader, device)
        train_path = output_dir / "train.pt"
        payload = {'latents': train_latents, 'labels': train_labels}
        torch.save(payload, train_path)
        print(f"Saved train latents to {train_path} (Shape: {train_latents.shape})")
        
        # Encode val set
        print("Encoding val set...")
        val_latents, val_labels = encode_dataset(model, val_loader, device)
        val_path = output_dir / "val.pt"
        payload = {'latents': val_latents, 'labels': val_labels}
        torch.save(payload, val_path)
        print(f"Saved val latents to {val_path} (Shape: {val_latents.shape})")
        
        print("\nEncoding complete!")
        print(f"All latents saved to {output_dir}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
