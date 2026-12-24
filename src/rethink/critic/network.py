"""
The critic. It answers one question: "if the robot follows this plan, how many steps until it is done?"

The policy can't tell us that. It only learned to copy what a person would do next, not how things turn out. So we let it
practise on thousands of layouts and record everything (see practice_data.py). Once an episode is over, we can look back and
turn every moment of it into an example: the robot saw this, did these 8 actions, and was done 80 steps later. The critic
learns to predict that last number.

It doesn't answer with a single number, but with how likely each one is: 0 steps, 5 steps, 10 steps, ... up to 300. The same
push can slide the T right in or go slightly wrong and cost another 100 steps, so there is often more than one likely
ending. To compare plans we use the average.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass
class CriticConfig:
    actions_judged: int = 8    # it looks at the next 8 actions of a plan
    max_steps_left: int = 300  # the highest answer it can give. Failed episodes count as this too
    n_bins: int = 61           # the number of possible answers: 0, 5, 10, ... 300 steps
    hidden_dim: int = 512
    n_blocks: int = 3
    dropout: float = 0.1


def make_features(observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """
    Describes a situation and a plan in the way that is easiest to learn from: where the pusher and the T are, how they are
    moving, and where the plan goes compared to the T. The divisions only bring all numbers to a similar size.

    observations: (B, 2, 18), the previous and the current one. Each holds the pusher's position and the 8 corners of the T
    actions: (B, actions_judged, 2), the positions the plan sends the pusher to
    """
    previous_pusher, pusher = observations[:, 0, :2], observations[:, 1, :2]
    previous_block, block = observations[:, 0, 2:].reshape(-1, 8, 2), observations[:, 1, 2:].reshape(-1, 8, 2)
    return torch.cat([
        (pusher - 256) / 128,
        (pusher - previous_pusher) / 16,
        ((block - 256) / 128).flatten(1),
        ((block - previous_block) / 8).flatten(1),
        ((block - pusher[:, None]) / 64).flatten(1),
        ((actions - pusher[:, None]) / 64).flatten(1),
        (torch.diff(actions, dim=1) / 16).flatten(1),
        ((actions[:, 1::2, None] - block[:, None]) / 64).flatten(1),  # every second action against every keypoint
    ], dim=1)


class CriticNetwork(nn.Module):
    """One network. For a situation and a plan, it gives a probability for each possible number of steps left (a "bin")."""
    def __init__(self, cfg: CriticConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n_features = make_features(torch.zeros(1, 2, 18), torch.zeros(1, cfg.actions_judged, 2)).shape[1]
        self.input_layer = nn.Linear(n_features, cfg.hidden_dim)
        self.residual_blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.GELU(),
                nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            ) for _ in range(cfg.n_blocks)
        )
        self.output_layer = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.n_bins))
        self.register_buffer("bin_centers", torch.linspace(0, 1, cfg.n_bins))  # as a fraction of max_steps_left

    def compute_logits(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(make_features(observations, actions))
        for block in self.residual_blocks:
            x = x + block(x)
        return self.output_layer(x)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Expected number of steps left: (B,)."""
        probabilities = self.compute_logits(observations, actions).softmax(-1)
        return (probabilities * self.bin_centers).sum(-1) * self.cfg.max_steps_left


class Critic(nn.Module):
    """The trained critic: the average prediction of a few networks that started from different random weights."""
    def __init__(self, networks: list[CriticNetwork]) -> None:
        super().__init__()
        self.networks = nn.ModuleList(networks)
        self.cfg = networks[0].cfg

    @property
    def actions_judged(self) -> int:
        return self.cfg.actions_judged

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.stack([network(observations, actions) for network in self.networks]).mean(0)

    @torch.no_grad()
    def predict_steps_left(self, observations: np.ndarray, plans: list[np.ndarray]) -> np.ndarray:
        """Compares several plans for one situation. Only the first `actions_judged` actions of each plan count."""
        actions = np.stack([plan[:self.actions_judged] for plan in plans])
        return self(torch.from_numpy(np.repeat(observations[None], len(plans), axis=0)), torch.from_numpy(actions)).numpy()

    def save(self, path: str | Path) -> None:
        torch.save({"config": asdict(self.cfg), "networks": [network.state_dict() for network in self.networks]}, path)

    @classmethod
    def load(cls, path: str | Path) -> Critic:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        networks = []
        for state in checkpoint["networks"]:
            network = CriticNetwork(CriticConfig(**checkpoint["config"]))
            network.load_state_dict(state)
            networks.append(network)
        return cls(networks).eval()
