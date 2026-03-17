"""
Utility functions and logging helpers for MiniLDM experiments.

This module includes model loading from Hydra runs, FID calculation wrappers,
image grid logging to Weights & Biases, and other miscellaneous helpers.
"""

import os
import re
import sys
import shutil
import subprocess
import torch
import torch.nn as nn
import wandb
import numpy as np
from omegaconf import OmegaConf
from hydra.utils import instantiate
from typing import Optional, Union, Tuple
from glob import glob

from minildm.sampling import euler_solve

class FIDCalc:
    """Base class for FID calculation."""
    def __call__(self, global_step: int, device: torch.device) -> Optional[float]:
        raise NotImplementedError

class FIDCalcFlow(FIDCalc):
    """FID calculation for Flow Matching models."""
    def __init__(
        self,
        flow_run: str,
        vae_run: str,
        cifar_stats: str,
        num_samples: int = 10000,
        batch_size: int = 100,
        num_steps: int = 50,
        use_ema: bool = True,
        vae_checkpoint_prefix: str = "best_val",
        flow_checkpoint_prefix: str = "current",
        cfg: float = 1.0,
        precision: str = "fp16",
    ):
        self.flow_run = flow_run
        self.vae_run = vae_run
        self.cifar_stats = cifar_stats
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.use_ema = use_ema
        self.cfg = cfg
        self.vae_checkpoint_prefix = vae_checkpoint_prefix
        self.flow_checkpoint_prefix = flow_checkpoint_prefix
        self.precision = precision

    def __call__(self, global_step: int, device: torch.device) -> float:
        # Resolve the script path relative to this file so it works regardless of cwd.
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "scripts",
            "flow_model_gen_fid_samples.py",
        )

        samples_dir = os.path.join(self.flow_run, "samples")

        # --- Step 1: Generate samples ---
        gen_cmd = [
            sys.executable,
            script_path,
            self.flow_run,
            self.vae_run,
            samples_dir,
            "--num_samples", str(self.num_samples),
            "--batch_size", str(self.batch_size),
            "--num_steps", str(self.num_steps),
            "--vae_checkpoint_prefix", self.vae_checkpoint_prefix,
            "--flow_checkpoint_prefix", self.flow_checkpoint_prefix,
            "--cfg_scale", str(self.cfg),
            "--precision", self.precision,
        ]
        if self.use_ema:
            gen_cmd.append("--use_ema")

        print(f"[FIDCalcFlow] Generating {self.num_samples} samples into {samples_dir} ...")
        subprocess.run(gen_cmd, check=True, cwd=self.flow_run)

        # --- Step 2: Compute FID ---
        fid_cmd = [
            sys.executable,
            "-m", "pytorch_fid",
            self.cifar_stats,
            samples_dir,
        ]

        print(f"[FIDCalcFlow] Running pytorch_fid ...")
        result = subprocess.run(
            fid_cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        output = result.stdout + result.stderr
        fid_match = re.search(r"FID:\s*([\d.]+)", output)
        if not fid_match:
            raise RuntimeError(
                f"Could not parse FID value from pytorch_fid output:\n{output}"
            )
        fid_value = float(fid_match.group(1))
        print(f"[FIDCalcFlow] FID = {fid_value}")

        # --- Step 3: Clean up samples ---
        shutil.rmtree(samples_dir)
        print(f"[FIDCalcFlow] Deleted samples directory: {samples_dir}")

        return fid_value

class FIDCalcVAE(FIDCalc):
    """FID calculation for VAE models (on reconstructions)."""
    def __init__(
        self,
        vae_run: str,
        cifar_stats: str,
        num_samples: int = 10000,
        batch_size: int = 100,
        use_ema: bool = False,
    ):
        self.vae_run = vae_run
        self.cifar_stats = cifar_stats
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.use_ema = use_ema

    def __call__(self, global_step: int, device: torch.device) -> float:
        # Resolve the script path relative to this file so it works regardless of cwd.
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "scripts",
            "vae_gen_fid_samples.py",
        )

        samples_dir = os.path.join(self.vae_run, "reconstructions")

        # --- Step 1: Generate reconstructions ---
        gen_cmd = [
            sys.executable,
            script_path,
            self.vae_run,
            samples_dir,
            "--batch_size", str(self.batch_size),
            "--vae_checkpoint_prefix", "current", # Evaluate current training model
        ]
        # In current train.py, VAE doesn't use EMA by default in config, but wrapper supports it if needed.
        # However, vae_gen_fid_samples uses load_model_from_run which doesn't explicitly take use_ema yet.
        # But wait, load_model_from_run DOES take use_ema.
        # Let's check vae_gen_fid_samples.py I just wrote. It doesn't have --use_ema arg yet.
        
        print(f"[FIDCalcVAE] Generating reconstructions into {samples_dir} ...")
        subprocess.run(gen_cmd, check=True, cwd=self.vae_run)

        # --- Step 2: Compute FID ---
        fid_cmd = [
            sys.executable,
            "-m", "pytorch_fid",
            self.cifar_stats,
            samples_dir,
        ]

        print(f"[FIDCalcVAE] Running pytorch_fid ...")
        result = subprocess.run(
            fid_cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        output = result.stdout + result.stderr
        fid_match = re.search(r"FID:\s*([\d.]+)", output)
        if not fid_match:
            raise RuntimeError(
                f"Could not parse FID value from pytorch_fid output:\n{output}"
            )
        fid_value = float(fid_match.group(1))
        print(f"[FIDCalcVAE] FID = {fid_value}")

        # --- Step 3: Clean up samples ---
        shutil.rmtree(samples_dir)
        print(f"[FIDCalcVAE] Deleted reconstructions directory: {samples_dir}")

        return fid_value

class SampleImages:
    """Base class for image sampling and logging."""
    def __call__(self, model: nn.Module, global_step: int, device: torch.device) -> None:
        raise NotImplementedError

class SampleImagesFlow(SampleImages):
    """Image sampling for Flow Matching models."""
    def __init__(
        self,
        vae_run_dir: str,
        num_steps: int = 50,
        latent_channels: int = 8,
        latent_size: int = 8,
        num_images: int = 25,
    ):
        self.vae_run_dir = vae_run_dir
        self.num_steps = num_steps
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.num_images = num_images

    @torch.no_grad()
    def __call__(self, model: nn.Module, global_step: int, device: torch.device) -> None:
        vae_model = load_model_from_run(self.vae_run_dir, device=device, use_ema=False, checkpoint_prefix="best_val")
        vae_model.eval()

        model.eval()

        # Sample noise and run the ODE to produce latents
        x0 = torch.randn(self.num_images, self.latent_channels, self.latent_size, self.latent_size, device=device)
        y = torch.randint(0, 10, (self.num_images,), device=device)  # random labels
        latents = euler_solve(model, x0, steps=self.num_steps, y=y)  # (25, C, H, W)

        # Decode latents → pixel space  (25, 3, 32, 32)  expected to be in [-1, 1]
        decoded = vae_model.decode(latents)  # (25, 3, H, W)

        # Normalise to [0, 1] and convert to uint8
        decoded = (decoded.clamp(-1.0, 1.0) + 1.0) / 2.0  # [0, 1]
        decoded = (decoded * 255).byte().permute(0, 2, 3, 1).cpu().numpy()  # (25, H, W, 3)

        # Build 5x5 grid
        h, w = decoded.shape[1], decoded.shape[2]
        grid = np.zeros((5 * h, 5 * w, 3), dtype=np.uint8)
        for idx in range(self.num_images):
            row, col = divmod(idx, 5)
            grid[row * h:(row + 1) * h, col * w:(col + 1) * w] = decoded[idx]

        del vae_model  # free memory immediately

        if wandb.run is not None:
            wandb.log({"samples": wandb.Image(grid)}, step=global_step)
            print(f"[SampleImagesFlow] Logged {self.num_images} samples at step {global_step}")

class SampleImagesVAE(SampleImages):
    """Image sampling (reconstruction) for VAE models."""
    def __init__(
        self,
        num_images: int = 25,
    ):
        self.num_images = num_images

    @torch.no_grad()
    def __call__(self, model: nn.Module, global_step: int, device: torch.device) -> None:
        from minildm.data import get_cifar10_dataloaders, CIFAR10Config
        model.eval()
        
        # Load a small batch for visualization
        data_cfg = CIFAR10Config(batch_size=self.num_images)
        _, val_loader = get_cifar10_dataloaders(data_cfg, device=device)
        
        images, _ = next(iter(val_loader))
        images = images.to(device)
        
        # Original model might be compiled
        reconstructions = model(images)
        
        # Prepare for visualization
        images = (images.clamp(-1.0, 1.0) + 1.0) / 2.0
        reconstructions = (reconstructions.clamp(-1.0, 1.0) + 1.0) / 2.0
        
        images = (images * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        reconstructions = (reconstructions * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        
        h, w = images.shape[1], images.shape[2]
        grid = np.zeros((10 * h, 5 * w, 3), dtype=np.uint8) # 5x5 original, 5x5 reconstruction
        
        for i in range(5):
            # Row 2*i: originals
            for j in range(5):
                grid[(2*i)*h:(2*i+1)*h, j*w:(j+1)*w] = images[i*5 + j]
            # Row 2*i + 1: reconstructions
            for j in range(5):
                grid[(2*i+1)*h:(2*i+2)*h, j*w:(j+1)*w] = reconstructions[i*5 + j]

        if wandb.run is not None:
            wandb.log({"reconstructions": wandb.Image(grid)}, step=global_step)
            print(f"[SampleImagesVAE] Logged reconstructions at step {global_step}")

def load_model_from_run(run_dir: str, device: Union[str, torch.device] = "cpu", use_ema: bool = False, checkpoint_prefix: str = "best_val") -> nn.Module:
    """
    Generic function to load a model from a Hydra run directory.
    
    Args:
        run_dir: Path to the Hydra run directory (containing .hydra/ and checkpoint.pt)
        device: Device to load the model onto.
        use_ema: Whether to load EMA weights if available.
        
    Returns:
        The initialized model with loaded weights.
    """
    config_path = os.path.join(run_dir, ".hydra", "config.yaml")

    # Find checkpoint based on prefix
    ckpts = glob(os.path.join(run_dir, f"{checkpoint_prefix}*.pt"))
    assert len(ckpts) == 1, f"Found {len(ckpts)} checkpoints with prefix '{checkpoint_prefix}' in {run_dir}. Expected exactly 1."
    checkpoint_path = ckpts[0]

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found at {config_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    # Load config
    cfg = OmegaConf.load(config_path)
    
    # Instantiate model
    model = instantiate(cfg.model)
    model.to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if use_ema and "ema" in checkpoint:
        print(f"Loading EMA weights from {checkpoint_path}")
        state_dict = checkpoint["ema"]
    else:
        ckpt_type = "current" if "current" in checkpoint_path else "best" if "best" in checkpoint_path else "model"
        print(f"Loading {ckpt_type} weights from {checkpoint_path}")
        state_dict = checkpoint.get("model", checkpoint) # Handle simple state dicts if needed
    
    # Handle cases where model might be compiled or wrapped
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("_orig_mod.", "")
        new_state_dict[new_key] = v
    model.load_state_dict(new_state_dict)
    
    model.eval()
    return model



