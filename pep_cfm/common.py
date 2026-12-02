"""Gaussian sampling configuration and numerical helpers."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

Solver = Literal["euler", "midpoint"]


@dataclass(frozen=True)
class SamplingConfig:
    """Settings required to reproduce inference sampling."""

    seed: int = 46
    proj_seed: int = 0
    pseudo_file: str = ""
    jitter_std: float = 0.0
    ode_solver: Solver = "euler"
    ode_steps: int = 20
    inference_seed: int | None = None


def validate_sampling_config(config: SamplingConfig) -> None:
    """Validate sampling options shared by training and inference."""
    for key in ("seed", "proj_seed"):
        value = getattr(config, key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{key} must be an integer")
    if config.inference_seed is not None and (
        not isinstance(config.inference_seed, int)
        or isinstance(config.inference_seed, bool)
        or not 0 <= config.inference_seed < 2**32
    ):
        raise ValueError("inference_seed must be an integer between 0 and 4294967295")
    if (
        not isinstance(config.jitter_std, (int, float))
        or isinstance(config.jitter_std, bool)
        or not math.isfinite(config.jitter_std)
        or config.jitter_std < 0
    ):
        raise ValueError("jitter_std must be finite and nonnegative")
    if config.ode_solver not in ("euler", "midpoint"):
        raise ValueError("ode_solver must be euler or midpoint")
    if (
        not isinstance(config.ode_steps, int)
        or isinstance(config.ode_steps, bool)
        or config.ode_steps <= 0
    ):
        raise ValueError("ode_steps must be a positive integer")
    if not config.pseudo_file:
        raise ValueError("pseudo_file is required")


class GaussianPrior:
    """Draw independent standard-normal vectors of the requested batch size."""

    def sample(self, n: int, device: torch.device) -> Tensor:
        if n <= 0:
            raise ValueError("Prior sample count must be positive")
        return torch.randn(n, 32, device=device)


def resolve_device() -> torch.device:
    """Choose an available CUDA, Apple Metal, or CPU device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def integrate(
    v_net: Callable[[Tensor, Tensor, Tensor], Tensor],
    x: Tensor,
    h: Tensor,
    solver: Solver,
    steps: int,
) -> Tensor:
    """Integrate from time zero to one with Euler or explicit midpoint."""
    if steps <= 0 or solver not in ("euler", "midpoint"):
        raise ValueError("Expected a positive step count and solver 'euler' or 'midpoint'")
    dt = 1.0 / steps
    for i in range(steps):
        t = x.new_full((len(x), 1), i * dt)
        velocity = v_net(x, t, h)
        if solver == "midpoint":
            velocity = v_net(x + 0.5 * dt * velocity, t + 0.5 * dt, h)
        x = x + dt * velocity
    return x
