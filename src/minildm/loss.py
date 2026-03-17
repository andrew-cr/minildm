"""
Loss functions for training MiniLDM models.

This module implements the training objectives for both Variational Autoencoders (VAE)
and Flow Matching models, including MSE, KL-divergence, and LPIPS perceptual loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from typing import Tuple, Dict
import lpips

class BaseLoss(nn.Module):
  """ Abstract base class showing interface"""

  def forward(
    self,
    model: nn.Module,
    x: Float[Tensor, "B C H W"],
    y: Float[Tensor, "B"],
  ) -> Tuple[Float[Tensor, ""], Dict[str, Tensor]]:
    """Compute loss and return auxiliary metrics."""
    raise NotImplementedError

class VAELoss(BaseLoss):
  """ VAE loss including MSE and KL divergence"""

  def __init__(self, kl_weight: float, lpips_weight: float) -> None:
    super().__init__()
    self.kl_weight = kl_weight
    self.lpips_weight = lpips_weight
    if self.lpips_weight > 0:
      self.lpips_loss = lpips.LPIPS(net='alex')

  
  def forward(
    self,
    model: nn.Module,
    x: Float[Tensor, "B 3 H W"],
    y: Float[Tensor, "B"],
  ) -> Tuple[Float[Tensor, ""], Dict[str, Tensor]]:
    # model should be an AutoEncoder
    z_mean_logvar = model.encoder(x)  # [B, 2*z_channels, H, W]
    z_mean, z_logvar = torch.chunk(z_mean_logvar, 2, dim=1)  # [B, z_channels, H, W], [B, z_channels, H, W]
    z_std = torch.exp(0.5 * z_logvar)  # [B, z_channels, H, W]
    latent_sample = z_mean + z_std * torch.randn_like(z_mean)  # [B, z_channels, H, W]
    pred = model.decoder(latent_sample)  # [B, 3, H, W]

    # Sum MSE over pixel dims, mean over batch dim
    mse = torch.nn.functional.mse_loss(pred, x, reduction="none").sum(dim=[1,2,3]).mean()  # scalar
    kl = 0.5 * (z_std**2 + z_mean**2 - 1 - z_logvar).sum(dim=[1,2,3]).mean()  # scalar
    if self.lpips_weight > 0:
      lpips = self.lpips_loss(pred, x).mean()  # scalar
    else:
      lpips = torch.zeros_like(mse)

    metrics = {
      "mse": mse,
      "kl": kl,
      "lpips": lpips,
      "z_mean_abs": z_mean.abs().mean(),
      "z_std": z_std.mean(),
    }

    return mse + self.kl_weight * kl + self.lpips_weight * lpips, metrics


class FlowMatchingLoss(BaseLoss):
  """Flow matching v-prediction loss."""

  def __init__(self) -> None:
    super().__init__()

  def forward(
    self,
    model: nn.Module,
    x: Float[Tensor, "B C H W"],
    y: Float[Tensor, "B"],
  ) -> Tuple[Float[Tensor, ""], Dict[str, Tensor]]:
    xt, x0, t = model.corrupt(x)
    x1 = x

    v_pred = model.get_v_prediction(xt, t, y)
    v_target = x1 - x0
    
    mse = torch.nn.functional.mse_loss(v_pred, v_target, reduction="none").sum(dim=(1,2,3)).mean()  # scalar
    
    return mse, {}

