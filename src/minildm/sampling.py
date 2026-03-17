"""
Provides a probability flow ODE solver (Euler) for the flow matching model.
"""

import torch
from torch import Tensor
from jaxtyping import Float
from typing import Optional, Callable

@torch.no_grad()
def euler_solve(
    model: torch.nn.Module,
    x0: Float[Tensor, "B C H W"],
    steps: int,
    y: Optional[Float[Tensor, "B"]] = None,
    cfg_scale: float = 1.0,
) -> Float[Tensor, "B C H W"]:
    """
    Performs Euler integration of the ODE dx/dt = v(x, t) from t=0 to t=1.
    
    Args:
        model: The FlowMatching model that predicts v.
        x0: Initial noise sampled from N(0, I).
        steps: Number of Euler steps.
        y: Optional class labels.
        
    Returns:
        The sampled latents at t=1.
    """
    device = x0.device
    curr_x = x0
    dt = 1.0 / steps
    
    for i in range(steps):
        torch.compiler.cudagraph_mark_step_begin()
        t_val = i / steps
        t = torch.full((x0.shape[0],), t_val, device=device, dtype=x0.dtype)
        
        if cfg_scale > 1.0:
            v = model.get_v_prediction_cfg(curr_x, t, y, cfg_scale)
        else:
            assert cfg_scale == 1.0
            v = model.get_v_prediction(curr_x, t, y)
        
        curr_x = curr_x + v * dt
        
    return curr_x
