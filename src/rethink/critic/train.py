"""
Trains the critic on recorded practice.

    python -m rethink.critic.train --practice runs/<run>/practice --out runs/<run>/critic.pt
"""
from __future__ import annotations

import argparse
import copy
import logging
import time

import numpy as np
import torch

from rethink.critic.network import Critic, CriticConfig, CriticNetwork
from rethink.critic.practice_data import PracticeExamples, load_examples
from rethink.runtime import configure_logging, resolve_device

logger = logging.getLogger(__name__)

BATCH_SIZE = 2048
PEAK_LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.05
AVERAGING_RATE = 0.002     # the saved weights are a running average of the trained ones
VALIDATE_EVERY_NTH = 7     # neighbouring steps are nearly identical, so a subset is enough


def make_soft_targets(steps_left: torch.Tensor, bin_centers: torch.Tensor, max_steps_left: int) -> torch.Tensor:
    """Turns the true number of steps into target probabilities: nearly all of it on the closest possible answers."""
    width = 0.75 / (len(bin_centers) - 1)
    weights = torch.exp(-0.5 * ((bin_centers - (steps_left / max_steps_left)[:, None]) / width) ** 2)
    return weights / weights.sum(1, keepdim=True)


@torch.no_grad()
def explained_variance(network: CriticNetwork, data: dict[str, torch.Tensor], batch_size: int = 16384) -> float:
    predictions = torch.cat([
        network(data["observations"][i:i + batch_size], data["actions"][i:i + batch_size]) for i in range(0, len(data["steps_left"]), batch_size)
    ])
    return 1 - ((predictions - data["steps_left"]) ** 2).mean().item() / data["steps_left"].var().item()


def train_network(cfg: CriticConfig, train: dict, validation: dict, n_steps: int, seed: int, device: torch.device) -> CriticNetwork:
    torch.manual_seed(seed)
    batch_rng = np.random.default_rng(seed)
    network = CriticNetwork(cfg).to(device)
    averaged = copy.deepcopy(network).eval()
    optimizer = torch.optim.AdamW(network.parameters(), PEAK_LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, PEAK_LEARNING_RATE, n_steps, pct_start=0.05)

    start_time = time.perf_counter()
    for step in range(1, n_steps + 1):
        rows = torch.from_numpy(batch_rng.integers(0, len(train["steps_left"]), BATCH_SIZE)).to(device)
        targets = make_soft_targets(train["steps_left"][rows], network.bin_centers, cfg.max_steps_left)
        logits = network.compute_logits(train["observations"][rows], train["actions"][rows])
        loss = -(targets * logits.log_softmax(-1)).sum(1).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for average, trained in zip(averaged.parameters(), network.parameters()):
                average.lerp_(trained, AVERAGING_RATE)

        if step % max(1, n_steps // 5) == 0:
            logger.info(
                f"network {seed}, step {step}/{n_steps}: loss {loss.item():.3f}, "
                f"explains {explained_variance(averaged, validation):.1%} of steps left on held-out layouts, {time.perf_counter() - start_time:.0f}s"
            )
    return averaged.cpu()


def train_critic(examples: PracticeExamples, cfg: CriticConfig, n_networks: int, n_steps: int, device: torch.device) -> Critic:
    held_out = examples.layout_seeds % 10 == 0
    tensors = {name: torch.from_numpy(getattr(examples, name)) for name in ("observations", "actions", "steps_left")}
    train = {name: values[~held_out].to(device) for name, values in tensors.items()}
    validation = {name: values[held_out][::VALIDATE_EVERY_NTH].to(device) for name, values in tensors.items()}
    logger.info(f"{len(train['steps_left'])} training examples, {len(validation['steps_left'])} from held-out layouts")
    return Critic([train_network(cfg, train, validation, n_steps, seed, device) for seed in range(n_networks)])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--practice", required=True, help="Folder made by rethink.critic.practice_data.")
    p.add_argument("--out", required=True, help="Where to save the critic (.pt).")
    p.add_argument("--n-networks", type=int, default=3)
    p.add_argument("--n-steps", type=int, default=10_000, help="Training steps per network.")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    configure_logging()

    cfg = CriticConfig()
    examples = load_examples(args.practice, cfg.actions_judged, cfg.max_steps_left)
    train_critic(examples, cfg, args.n_networks, args.n_steps, resolve_device(args.device)).save(args.out)
    logger.info(f"Critic saved to {args.out}")


if __name__ == "__main__":
    main()
