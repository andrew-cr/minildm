"""
CIFAR-10 data loading and preprocessing utilities for MiniLDM.

This module provides data loading, wrapping, and preprocessing for both
pixel-space (CIFAR-10) and latent-space datasets
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from jaxtyping import Float
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
import os

@dataclass
class CIFAR10Config:
  root: str = "./data"
  batch_size: int = 128
  num_workers: int = 4
  download: bool = True


class CIFAR10Wrapper(Dataset):
  """Wrapper to return (image, label) for CIFAR-10."""

  def __init__(self, images: Tensor, labels: Tensor):
    self.images = images
    self.labels = labels

  def __len__(self) -> int:
    return len(self.images)

  def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
    return self.images[idx], self.labels[idx]


def get_dataloaders(
  cfg: ToyDatasetConfig,
  *,
  device: torch.device | None = None,
) -> Tuple[DataLoader, DataLoader]:
  """Construct train and validation dataloaders for the toy dataset."""
  assert cfg.num_train_samples > 0
  assert cfg.num_val_samples > 0
  assert cfg.dim > 0
  assert cfg.batch_size > 0

  train_dataset = ToyDataset(cfg.num_train_samples, cfg.dim, device=device)
  val_dataset = ToyDataset(cfg.num_val_samples, cfg.dim, device=device)

  train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.batch_size,
    shuffle=True,
    num_workers=cfg.num_workers,
  )

  val_loader = DataLoader(
    val_dataset,
    batch_size=cfg.batch_size,
    shuffle=False,
    num_workers=cfg.num_workers,
  )

  return train_loader, val_loader


def get_cifar10_dataloaders(
  cfg: CIFAR10Config,
  *,
  device: torch.device,
) -> Tuple[DataLoader, DataLoader]:
  """Construct train and validation dataloaders for CIFAR-10."""
  import torchvision.datasets as datasets
  import torchvision.transforms as transforms

  transform = transforms.Compose(
    [
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # this scales [0, 1] -> [-1, 1]
    ]
  )
  train_dataset = datasets.CIFAR10(
    root=cfg.root, train=True, download=cfg.download, transform=transform
  )
  val_dataset = datasets.CIFAR10(
    root=cfg.root, train=False, download=cfg.download, transform=transform
  )

  # Eagerly load the entire dataset to the specified device
  print(f"Loading CIFAR10 to {device}...")

  def to_tensor_dataset(ds):
    loader = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=cfg.num_workers)
    all_imgs, all_labels = zip(*[(batch[0], batch[1]) for batch in loader])
    imgs = torch.cat(all_imgs).to(device, memory_format=torch.channels_last)
    labels = torch.cat(all_labels).to(device)
    return imgs, labels

  train_imgs, train_labels = to_tensor_dataset(train_dataset)
  val_imgs, val_labels = to_tensor_dataset(val_dataset)


  train_loader = DataLoader(
    CIFAR10Wrapper(train_imgs, train_labels),
    batch_size=cfg.batch_size,
    shuffle=True,
  )
  val_loader = DataLoader(
    CIFAR10Wrapper(val_imgs, val_labels),
    batch_size=cfg.batch_size,
    shuffle=False,
  )

  return train_loader, val_loader


@dataclass
class LatentDatasetConfig:
  root: str
  batch_size: int = 128
  num_workers: int = 0


class LatentDataset(Dataset):
  def __init__(self, root: str, train: bool = True, device: torch.device | None = None):

    filename = "train.pt" if train else "val.pt"
    path = os.path.join(root, filename)
    print(f"Loading latents from {path} to {device}...")
    payload = torch.load(path, map_location=device)
    self.latents = payload['latents']
    self.labels = payload['labels']

  def __len__(self) -> int:
    return len(self.latents)

  def __getitem__(self, idx: int) -> Tuple[Float[Tensor, "C H W"], Float[Tensor, ""]]:
    z = self.latents[idx]
    y = self.labels[idx]
    return z, y


def get_latent_dataloaders(
  cfg: LatentDatasetConfig,
  *,
  device: torch.device,
) -> Tuple[DataLoader, DataLoader]:
  """Construct train and validation dataloaders for the latent dataset."""
  train_dataset = LatentDataset(cfg.root, train=True, device=device)
  val_dataset = LatentDataset(cfg.root, train=False, device=device)

  train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.batch_size,
    shuffle=True,
  )
  val_loader = DataLoader(
    val_dataset,
    batch_size=cfg.batch_size,
    shuffle=False,
  )

  return train_loader, val_loader

