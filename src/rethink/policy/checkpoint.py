"""Saving checkpoints, and turning one back into a policy that can be run."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import torch

from rethink.config import Config
from rethink.policy.diffusion import DiffusionPolicy
from rethink.runtime import resolve_device


def save_atomically(contents: dict, path: str | Path) -> None:
    """Writes to a temporary file first, so an interrupted save never damages an existing checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(contents, temporary_path)
    os.replace(temporary_path, path)


def load_policy(
    path: str | Path, device: str = "auto", use_ema: bool = True, sampler: str | None = None, sampler_steps: int | None = None
) -> tuple[DiffusionPolicy, Config]:
    """
    Rebuilds the policy from any checkpoint, in eval mode. Uses the EMA weights unless told otherwise.
    `sampler` and `sampler_steps` replace the ones from training, e.g. "ddim" with 10 steps.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(checkpoint["config"])

    weights = "ema_model" if use_ema else "policy"
    if weights not in checkpoint:
        raise KeyError(f"{path} has no '{weights}' weights")

    policy = DiffusionPolicy.from_config(cfg)
    policy.load_state_dict(checkpoint[weights])
    if sampler is not None or sampler_steps is not None:
        cfg.diffusion = dataclasses.replace(
            cfg.diffusion, sampler=sampler or cfg.diffusion.sampler, num_inference_steps=sampler_steps or cfg.diffusion.num_inference_steps
        )
        policy.set_sampler(cfg.diffusion)
    return policy.to(resolve_device(device)).eval(), cfg
