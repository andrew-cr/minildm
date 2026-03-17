"""
Save each CIFAR-10 training image as an individual PNG file.

Usage:
    uv run save_cifar10_images.py
"""

import os

import torchvision.datasets as datasets
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import sys
import subprocess

# Get project root (parent of 'scripts')
PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "cifar10_raw_images"
DATA_ROOT = PROJECT_ROOT / "data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load without any transform so images stay as raw PIL images
train_dataset = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True, transform=None)

print(f"Saving {len(train_dataset)} images to {OUTPUT_DIR} ...")

for idx, (img, label) in enumerate(tqdm(train_dataset)):
    # img is a PIL Image (H x W x C, uint8)
    out_path = OUTPUT_DIR / f"{idx:05d}_label{label}.png"
    img.save(out_path)

print(f"Calculating statistics for future FID calculations")
FID_STATS_PATH = PROJECT_ROOT / "data" / "cifar_10_stats.npz"

# --- Step 2: Compute FID ---
fid_cmd = [
    sys.executable,
    "-m", "pytorch_fid",
    "--save-stats",
    str(OUTPUT_DIR),
    str(FID_STATS_PATH),
]

try:
    result = subprocess.run(
        fid_cmd,
        check=True,
        capture_output=True,
        text=True,
    )
except subprocess.CalledProcessError as e:
    print("Command failed!")
    print("STDOUT:\n", e.stdout)
    print("STDERR:\n", e.stderr)
    raise e

print(f"FID statistics saved to {FID_STATS_PATH}")
