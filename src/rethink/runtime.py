"""Small helpers shared by the command line programs."""
from __future__ import annotations

import logging
import random

import numpy as np
import torch


def configure_logging() -> None:
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s", force=True)
    for name in ("rethink", "__main__"):
        logging.getLogger(name).setLevel(logging.INFO)


def resolve_device(device_name: str = "auto") -> torch.device:
    allowed_devices = {"auto", "cpu", "cuda", "mps"}
    if device_name not in allowed_devices:
        raise ValueError(f"Invalid device '{device_name}'. Must be one of: {', '.join(sorted(allowed_devices))}")

    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
