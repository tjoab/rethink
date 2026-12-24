"""
Which starting layouts may be used for what, and where the policy's noise comes from.

An attempt is identified by two numbers. `layout_seed` fixes where the pusher and the T start. `noise_seed` is 0, 1, 2, ...
for repeated attempts at that same layout, each with different noise in the diffusion policy.
"""
from __future__ import annotations

import numpy as np
import torch

# First layout seed of each split. The splits never overlap
LAYOUT_SPLITS = {
    "paper": 100_000,     # the original paper's range
    "dev": 200_000,       # for developing and choosing settings
    "test": 300_000,      # for the final evaluation
    "practice": 400_000,  # for rollouts that the critic learns from
}
LAYOUTS_PER_SPLIT = 100_000


def get_layout_seeds(split: str, n_layouts: int, first_layout: int = 0) -> list[int]:
    if first_layout < 0 or first_layout + n_layouts > LAYOUTS_PER_SPLIT:
        raise ValueError(f"layouts {first_layout}..{first_layout + n_layouts - 1} fall outside the '{split}' split")
    return [LAYOUT_SPLITS[split] + first_layout + i for i in range(n_layouts)]


def make_noise_generator(layout_seed: int, noise_seed: int, step: int, plan_idx: int = 0, branch: int = 0) -> torch.Generator:
    """
    Noise for one new plan, as a pure function of where in the evaluation it is drawn. So two rules that ask for a plan at
    the same step of the same attempt get the same noise, and asking for more plans keeps the earlier ones.
    """
    key = np.random.SeedSequence([layout_seed, noise_seed, step, plan_idx, branch]).generate_state(1, np.uint64)[0]
    return torch.Generator().manual_seed(int(key >> np.uint64(1)))
