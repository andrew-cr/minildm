"""
Main training script for VAE and Flow Matching models using Hydra configuration.

Example Usage:
    uv run train.py --config-name autoencoder training.batch_size=128
    uv run train.py --config-name flow_matching training.batch_size=128
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict
from typing import Any, Dict, Tuple

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.profiler
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from minildm.data import CIFAR10Config, LatentDatasetConfig, get_cifar10_dataloaders, get_dataloaders, get_latent_dataloaders
from minildm.utils import FIDCalc, SampleImages
from minildm.model import AutoEncoder, FlowMatching


class WarmupThenConstantLR:
  """Linear warmup for a fixed number of steps, then constant LR."""

  def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, max_steps: int) -> None:
    self.optimizer = optimizer
    self.warmup_steps = warmup_steps
    self.max_steps = max_steps
    self.step_count = 0
    # Capture initial learning rates
    self.base_lrs = [group["lr"] for group in optimizer.param_groups]

  def step(self) -> None:
    self.step_count += 1
    for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
      if self.warmup_steps > 0 and self.step_count <= self.warmup_steps:
        scale = self.step_count / float(self.warmup_steps)
      else:
        scale = 1.0
      group["lr"] = base_lr * scale


class EMA:
  """Exponential moving average of model parameters."""

  def __init__(self, model: nn.Module, decay: float) -> None:
    assert 0.0 < decay < 1.0, "EMA decay must be in (0, 1)"
    self.decay = decay
    self.shadow: Dict[str, Tensor] = {}
    self._init_shadow(model)

  def _init_shadow(self, model: nn.Module) -> None:
    for name, param in model.named_parameters():
      self.shadow[name] = param.detach().clone()

  def update(self, model: nn.Module) -> None:
    for name, param in model.named_parameters():
      assert name in self.shadow, f"Parameter {name} not found in EMA shadow"
      new_average = self.decay * self.shadow[name] + (1.0 - self.decay) * param.detach()
      self.shadow[name] = new_average

  def copy_to(self, model: nn.Module) -> None:
    with torch.no_grad():
      for name, param in model.named_parameters():
        assert name in self.shadow, f"Parameter {name} not found in EMA shadow"
        param.copy_(self.shadow[name])
        

class DummyProfiler:
  """A no-op profiler that mimics the torch.profiler.profile interface."""

  def __enter__(self) -> DummyProfiler:
    return self

  def __exit__(self, *args: Any) -> None:
    pass

  def step(self) -> None:
    pass

  def start(self) -> None:
    pass

  def stop(self) -> None:
    pass


def set_seed(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)


def resolve_device(cfg_device: str) -> torch.device:
  if cfg_device == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  if cfg_device == "cuda":
    assert torch.cuda.is_available(), "CUDA requested but not available"
    return torch.device("cuda")
  if cfg_device == "cpu":
    return torch.device("cpu")
  raise AssertionError(f"Unknown device config: {cfg_device}")


def init_wandb(cfg: DictConfig) -> None:
  if not cfg.logging.use_wandb:
    return
  wandb.init(
    project=cfg.logging.project,
    name=cfg.logging.run_name,
    config=OmegaConf.to_container(cfg, resolve=True),
  )


def log_to_wandb(step: int, metrics: Dict[str, float]) -> None:
  if not wandb.run:
    return
  wandb.log(metrics, step=step)


def save_checkpoint(
  step: int,
  model: nn.Module,
  ema: EMA | None,
  optimizer: torch.optim.Optimizer,
  scheduler: WarmupThenConstantLR,
  cfg: DictConfig,
  checkpoint_dir: str,
  filename: str,
) -> str:
  path = os.path.join(checkpoint_dir, filename)
  payload: Dict[str, Any] = {
    "step": step,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": {
      "step_count": scheduler.step_count,
      "base_lrs": scheduler.base_lrs,
    },
    "config": OmegaConf.to_container(cfg, resolve=True),
  }
  if ema is not None:
    payload["ema"] = ema.shadow
  torch.save(payload, path)
  assert os.path.exists(path), f"Checkpoint file {path} not found after saving"
  return path


def validate(
  model: nn.Module,
  val_loader: torch.utils.data.DataLoader,
  loss_fn: nn.Module,
  device: torch.device,
  global_step: int,
) -> float:
  model.eval()

  metric_buffers: Dict[str, list[Tensor]] = {}
  
  with torch.no_grad():
    for batch in val_loader:
      torch.compiler.cudagraph_mark_step_begin()

      x, y = batch
      # loss_fn signature is loss_fn(model, x, y) -> (loss, metrics)
      loss, metrics = loss_fn(model, x, y)
      
      if "loss" not in metric_buffers:
        metric_buffers["loss"] = []
      metric_buffers["loss"].append(loss.clone().detach())
      
      for key, value in metrics.items():
        if key not in metric_buffers:
          metric_buffers[key] = []
        metric_buffers[key].append(value.clone().detach())

  if not metric_buffers:
    return 0.0

  means = {key: torch.stack(val).mean().item() for key, val in metric_buffers.items()}
  
  metric_str = " ".join([f"{k}={v:.6f}" for k, v in means.items()])
  print(f"[val] step={global_step} {metric_str}")
  
  wandb_stats = {f"val/{k}": v for k, v in means.items()}
  log_to_wandb(global_step, wandb_stats)

  # Ensure training model is back in train mode
  model.train()
  return means["loss"]


@hydra.main(config_path="configs", config_name="autoencoder", version_base=None)
def main(cfg: DictConfig) -> None:
  set_seed(int(cfg.training.seed))
  device = resolve_device(cfg.training.device)
  print(f"Using device: {device}")

  # some sanity checking
  assert cfg.training.fid_every_n_steps >= cfg.training.save_every_n_steps, "can't run FID without saving first!"

  # Data
  if cfg.data.dataset == "toy":
    data_cfg = ToyDatasetConfig(
      num_train_samples=int(cfg.data.num_train_samples),
      num_val_samples=int(cfg.data.num_val_samples),
      dim=int(cfg.data.dim),
      batch_size=int(cfg.training.batch_size),
    )
    train_loader, val_loader = get_dataloaders(data_cfg, device=device)
  elif cfg.data.dataset == "cifar10":
    data_cfg = CIFAR10Config(
      root=cfg.data.root,
      batch_size=int(cfg.training.batch_size),
      num_workers=int(cfg.data.num_workers),
      download=cfg.data.download,
    )
    train_loader, val_loader = get_cifar10_dataloaders(data_cfg, device=device)
  elif cfg.data.dataset == "latent":
    data_cfg = LatentDatasetConfig(
      root=cfg.data.root,
      batch_size=int(cfg.training.batch_size),
    )
    train_loader, val_loader = get_latent_dataloaders(data_cfg, device=device)
  else:
    raise ValueError(f"Unknown dataset: {cfg.data.dataset}")

  # Model components
  model = instantiate(cfg.model)
  model = model.to(device, memory_format=torch.channels_last)
  model.train()

  if cfg.training.compile:
    if isinstance(model, AutoEncoder):
      model.encoder = torch.compile(
          model.encoder,
          fullgraph=True,      # Forces an error if the model can't be compiled into a single graph
          mode="max-autotune", # Spends extra time finding the best convolution kernels
          dynamic=False,       # Explicitly tell the compiler shapes will not change
      )
      model.decoder = torch.compile(
          model.decoder,
          fullgraph=True,      # Forces an error if the model can't be compiled into a single graph
          mode="max-autotune", # Spends extra time finding the best convolution kernels
          dynamic=False,       # Explicitly tell the compiler shapes will not change
      )
    elif isinstance(model, FlowMatching):
      model.network = torch.compile(
          model.network,
          fullgraph=True,      # Forces an error if the model can't be compiled into a single graph
          mode="max-autotune", # Spends extra time finding the best convolution kernels
          dynamic=False,       # Explicitly tell the compiler shapes will not change
      )
    else:
      raise ValueError(f"Unknown model type: {type(model)}")

  print("Number of parameters", sum(p.numel() for p in model.parameters()))

  loss_fn = instantiate(cfg.loss).to(device)
  optimizer = instantiate(cfg.optimizer, params=model.parameters())
  scheduler = instantiate(cfg.scheduler, optimizer=optimizer)

  ema: EMA | None = None
  if cfg.training.use_ema:
    ema = EMA(model, decay=float(cfg.training.ema_decay))

  # Logging
  init_wandb(cfg)
  fid_logger: FIDCalc = instantiate(cfg.fid)
  image_logger: SampleImages = instantiate(cfg.image_sampling)
  train_losses_buffer: list[Tensor] = []
  loop_times_buffer: list[float] = []
  metric_losses_buffer: Dict[str, list[Tensor]] = {}

  global_step = 0

  checkpoint_dir = cfg.logging.checkpoint_path
  best_val_loss = float("inf")
  best_fid = float("inf")
  last_current_path = None
  last_best_val_path = None
  last_best_fid_path = None

  if cfg.training.precision == "fp16":
    scaler = torch.amp.GradScaler("cuda")
  else:
    scaler = None

  while global_step < int(cfg.training.num_train_steps):
    if cfg.training.use_profiler:
      prof = torch.profiler.profile(
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=20, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./profiler_logs'),
        record_shapes=True,
        with_stack=True,
      )
    else:
      prof = DummyProfiler()
    prof.start()

    batch_iter = iter(train_loader)

    while global_step < int(cfg.training.num_train_steps):
      torch.compiler.cudagraph_mark_step_begin()
      start_time = time.perf_counter()
      with torch.profiler.record_function("data_loading"):
        try:
          batch = next(batch_iter)
        except StopIteration:
          batch_iter = iter(train_loader)
          batch = next(batch_iter)

      model.train()  # ensure train mode before each training step

      x, y = batch

      with torch.profiler.record_function("forward_pass"):
        if cfg.training.precision == "fp16":
          with torch.amp.autocast("cuda", dtype=torch.float16):
            loss, metrics = loss_fn(model, x, y)
        elif cfg.training.precision == "bf16":
          with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = loss_fn(model, x, y)
        elif cfg.training.precision == "fp32":
          loss, metrics = loss_fn(model, x, y)
        else:
          raise ValueError(f"Unknown precision {cfg.training.precision}")
      
      with torch.profiler.record_function("backward_pass"):
        if cfg.training.precision == "fp16":
          scaler.scale(loss).backward()
        else:
          loss.backward()
      
      with torch.profiler.record_function("optimizer_step"):

        if cfg.training.grad_clip_norm is not None:
          if cfg.training.precision == "fp16":
            scaler.unscale_(optimizer)
          torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.training.grad_clip_norm))

        if cfg.training.precision == "fp16":
          scaler.step(optimizer)
          scaler.update()
        else:
          optimizer.step()

        optimizer.zero_grad()
        scheduler.step()
        if ema is not None:
          ema.update(model)

      train_losses_buffer.append(loss.clone().detach())

      for key, value in metrics.items():
        if key not in metric_losses_buffer:
          metric_losses_buffer[key] = []
        metric_losses_buffer[key].append(value.clone().detach())

      global_step += 1

      if global_step % int(cfg.training.log_every_n_steps) == 0:
        with torch.profiler.record_function("logging"):
          if train_losses_buffer:
            losses_tensor = torch.stack(train_losses_buffer)
            mean_loss = losses_tensor.mean().item()
            max_loss = losses_tensor.max().item()
            mean_loop_time = float(sum(loop_times_buffer) / len(loop_times_buffer)) if loop_times_buffer else 0.0
            print(f"[train] step={global_step} loss={mean_loss:.6f} loop_time={mean_loop_time:.4f}s")
            log_to_wandb(global_step, {
              "train/loss": mean_loss,
              "train/max_loss": max_loss,
              "train/loop_time": mean_loop_time,
            })
            train_losses_buffer.clear()
            loop_times_buffer.clear()
          if metric_losses_buffer:
            wandb_data = {}
            for key, value in metric_losses_buffer.items():
              metric_tensor = torch.stack(value)
              mean_metric = metric_tensor.mean().item()
              max_metric = metric_tensor.max().item()
              wandb_data[f"train/{key}"] = mean_metric
              wandb_data[f"train/{key}_max"] = max_metric
            log_to_wandb(global_step, wandb_data)
            metric_losses_buffer.clear()

      if global_step % int(cfg.training.val_every_n_steps) == 0:
        with torch.profiler.record_function("validation"):
          val_loss = validate(
            model=model,
            val_loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            global_step=global_step,
          )
          if val_loss < best_val_loss:
            best_val_loss = val_loss
            new_best_name = f"best_val_{global_step}.pt"
            new_best_path = save_checkpoint(
              step=global_step,
              model=model,
              ema=ema,
              optimizer=optimizer,
              scheduler=scheduler,
              cfg=cfg,
              checkpoint_dir=checkpoint_dir,
              filename=new_best_name,
            )
            if last_best_val_path is not None and os.path.exists(last_best_val_path):
              os.remove(last_best_val_path)
            last_best_val_path = new_best_path

      if global_step % int(cfg.training.save_every_n_steps) == 0:
        with torch.profiler.record_function("checkpointing"):
          new_current_name = f"current_{global_step}.pt"
          new_current_path = save_checkpoint(
            step=global_step,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            cfg=cfg,
            checkpoint_dir=checkpoint_dir,
            filename=new_current_name,
          )
          if last_current_path is not None and os.path.exists(last_current_path):
            os.remove(last_current_path)
          last_current_path = new_current_path
      
      if global_step % int(cfg.training.image_every_n_steps) == 0:
        with torch.profiler.record_function("image_sampling"):
          image_logger(model, global_step, device)
          model.train()  # restore train mode after sampling

      if global_step % int(cfg.training.fid_every_n_steps) == 0:
        with torch.profiler.record_function("fid"):
          fid = fid_logger(global_step, device)
          if fid is not None:
            log_to_wandb(global_step, {
              "fid": fid,
            })
          if fid < best_fid:
            best_fid = fid
            new_best_name = f"best_fid_{global_step}.pt"
            new_best_path = save_checkpoint(
              step=global_step,
              model=model,
              ema=ema,
              optimizer=optimizer,
              scheduler=scheduler,
              cfg=cfg,
              checkpoint_dir=checkpoint_dir,
              filename=new_best_name,
            )
            if last_best_fid_path is not None and os.path.exists(last_best_fid_path):
              os.remove(last_best_fid_path)
            last_best_fid_path = new_best_path

      loop_times_buffer.append(time.perf_counter() - start_time)
      prof.step()

    prof.stop()


if __name__ == "__main__":
  main()

