"""
Calculate the FID score for a trained Flow Matching model.

Example Usage:
    uv run flow_model_fid.py <flow_run> <vae_run> <cifar_stats_path> --num_samples 10000
"""
import argparse
import torch
from minildm.utils import FIDCalcFlow
from pathlib import Path

def main():
    # Get project root (parent of 'scripts')
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Calculate FID for a Flow Matching model.")
    parser.add_argument("flow_run", type=str, help="Path to Flow Matching run directory")
    parser.add_argument("vae_run", type=str, help="Path to VAE run directory")
    parser.add_argument("cifar_stats", type=str, help="Path to CIFAR10 stats (.npz)")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--vae_checkpoint_prefix", type=str, default="best_val")
    parser.add_argument("--flow_checkpoint_prefix", type=str, default="best_fid")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    calc = FIDCalcFlow(
        flow_run=args.flow_run,
        vae_run=args.vae_run,
        cifar_stats=args.cifar_stats,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        use_ema=args.use_ema,
        cfg=args.cfg,
        precision=args.precision,
        vae_checkpoint_prefix=args.vae_checkpoint_prefix,
        flow_checkpoint_prefix=args.flow_checkpoint_prefix,
    )
    
    device = torch.device(args.device)
    fid = calc(global_step=0, device=device)
    print(f"Final FID: {fid}")

if __name__ == "__main__":
    main()
