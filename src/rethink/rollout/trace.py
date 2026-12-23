"""Everything that happened in one rollout, for statistics, videos and learning from it later."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RolloutTrace:
    """
    The recording of one rollout: what the robot saw and did at every step, and which plans it chose from at every decision.

    There are T env steps and D decisions. actions[t] takes observations[t] to observations[t + 1].
    A score is the env's step reward, clip(coverage / 0.95, 0, 1), so 1 means solved.
    """
    layout_seed: int
    noise_seed: int
    max_steps: int
    success: bool

    observations: np.ndarray       # (T + 1, obs_dim), starting with the reset state
    actions: np.ndarray            # (T, action_dim)
    scores: np.ndarray             # (T,)

    decision_steps: np.ndarray     # (D,), the env step each decision was made at
    action_horizons: np.ndarray    # (D,), how many actions of the chosen plan were to be run
    chosen_plans: np.ndarray       # (D, pred_horizon, action_dim), padded with NaN if the current plan was kept
    kept_current_plan: np.ndarray  # (D,), True where the robot kept following the plan it already had
    new_plans: np.ndarray          # (D, new_plans, pred_horizon, action_dim)

    @property
    def n_steps(self) -> int:
        return len(self.actions)

    @property
    def n_decisions(self) -> int:
        return len(self.decision_steps)

    def solved_within(self, step_limit: int) -> bool:
        return self.success and self.n_steps <= step_limit

    def steps_to_success(self, step_limit: int) -> int:
        """Counts an unsolved rollout as the full step limit."""
        return self.n_steps if self.solved_within(step_limit) else step_limit

    def best_score_within(self, step_limit: int) -> float:
        """The metric behind the Push-T numbers in the Diffusion Policy paper."""
        return float(self.scores[:step_limit].max(initial=0.0))

    def save(self, folder: str | Path) -> Path:
        path = Path(folder) / f"rollout_{self.layout_seed}_{self.noise_seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **vars(self))
        return path

    @classmethod
    def load(cls, path: str | Path) -> RolloutTrace:
        with np.load(path, allow_pickle=False) as data:
            return cls(**{name: data[name].item() if data[name].ndim == 0 else data[name] for name in data.files})


def load_traces(folder: str | Path) -> list[RolloutTrace]:
    paths = sorted(Path(folder).glob("rollout_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rollout traces in {folder}")
    return [RolloutTrace.load(path) for path in paths]
