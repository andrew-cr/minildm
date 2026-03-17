"""
High-level model interfaces and wrappers for MiniLDM.

This module defines the core AutoEncoder and FlowMatching classes,
providing unified interfaces for encoding, decoding, and corrupting data.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from typing import Tuple
from minildm.network import Decoder, Encoder, DiT


@dataclass
class AutoEncoderParams:
  resolution: int
  in_channels: int
  ch: int
  out_ch: int
  ch_mult: list[int]
  num_res_blocks: int
  z_channels: int
  scale_factor: float
  shift_factor: float
  num_groups: int


class DiagonalGaussian(nn.Module):

  def __init__(self, sample: bool = True, chunk_dim: int = 1):
    super().__init__()
    self.sample = sample
    self.chunk_dim = chunk_dim

  def forward(self, z: Float[Tensor, "B 2*z_channels H W"]) -> Float[Tensor, "B z_channels H W"]:
    mean, logvar = torch.chunk(
      z, 2, dim=self.chunk_dim
    )  # [B, z_channels, H, W], [B, z_channels, H, W]
    if self.sample:
      std = torch.exp(0.5 * logvar)  # [B, z_channels, H, W]
      return mean + std * torch.randn_like(mean)  # [B, z_channels, H, W]
    else:
      return mean  # [B, z_channels, H, W]


class AutoEncoder(nn.Module):

  def __init__(
    self,
    resolution: int,
    in_channels: int,
    ch: int,
    out_ch: int,
    ch_mult: list[int],
    num_res_blocks: int,
    z_channels: int,
    scale_factor: float,
    shift_factor: float,
    num_groups: int,
    sample_z: bool = False,
  ):
    super().__init__()
    self.params = AutoEncoderParams(
      resolution=resolution,
      in_channels=in_channels,
      ch=ch,
      out_ch=out_ch,
      ch_mult=ch_mult,
      num_res_blocks=num_res_blocks,
      z_channels=z_channels,
      scale_factor=scale_factor,
      shift_factor=shift_factor,
      num_groups=num_groups,
    )
    self.encoder = Encoder(
      resolution=resolution,
      in_channels=in_channels,
      ch=ch,
      ch_mult=ch_mult,
      num_res_blocks=num_res_blocks,
      z_channels=z_channels,
      num_groups=num_groups,
    )
    self.decoder = Decoder(
      resolution=resolution,
      in_channels=in_channels,
      ch=ch,
      out_ch=out_ch,
      ch_mult=ch_mult,
      num_res_blocks=num_res_blocks,
      z_channels=z_channels,
      num_groups=num_groups,
    )
    self.reg = DiagonalGaussian(sample=sample_z)

    self.scale_factor = scale_factor
    self.shift_factor = shift_factor

  def encode(self, x: Tensor) -> Tensor:
    z = self.reg(self.encoder(x))
    z = self.scale_factor * (z - self.shift_factor)
    return z

  def decode(self, z: Tensor) -> Tensor:
    z = z / self.scale_factor + self.shift_factor
    return self.decoder(z)

  def forward(self, x: Tensor) -> Tensor:
    return self.decode(self.encode(x))


class FlowMatching(nn.Module):
  def __init__(self, num_classes: int, **kwargs):
    super().__init__()
    self.num_classes = num_classes
    self.network = DiT(num_classes=num_classes, **kwargs)

  def get_v_prediction(self, xt: Float[Tensor, "B C H W"], t: Float[Tensor, "B"], y: Float[Tensor, "B"]) -> Float[Tensor, "B C H W"]:
    out = self.network(xt, t, y)  # B C H W
    return out

  def get_v_prediction_cfg(
    self,
    xt: Float[Tensor, "B C H W"],
    t: Float[Tensor, "B"],
    y: Float[Tensor, "B"],
    cfg_scale: float,
  ) -> Float[Tensor, "B C H W"]:
    assert not self.network.training, "network must be in eval mode for cfg"
    
    # Conditional pass
    v_cond = self.get_v_prediction(xt, t, y)
    
    # Unconditional pass (null label is num_classes)
    y_null = torch.full_like(y, fill_value=self.num_classes)
    v_null = self.get_v_prediction(xt, t, y_null)
    
    # Combine
    return v_null + cfg_scale * (v_cond - v_null)
  
  def corrupt(self, x1: Float[Tensor, "B C H W"]) -> Tuple[Float[Tensor, "B C H W"], Float[Tensor, "B C H W"], Float[Tensor, "B"]]:
    """
      Takes clean datapoint x1 and return xt (corrupted), x0 (noise), t (time)
    """
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
    
    t_view = t.view(-1, 1, 1, 1)
    xt = t_view * x1 + (1.0 - t_view) * x0

    return xt, x0, t