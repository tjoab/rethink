"""
Makes the data that the critic learns from.

The policy plays thousands of episodes in the simulator, on layouts that are used for nothing else, and we record all of it,
failures included. When an episode is over we know how long it took, so we can look back and label every step with how many
more were needed. Each step becomes one training example: what the robot saw, what it did next, and how many steps were left.

    python -m rethink.critic.practice_data --policy runs/<run>/policy.pt
"""
from __future__ import annotations

import argparse
import logging
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from rethink.rollout.simulate import MAX_ROLLOUT_STEPS, RolloutPool, RolloutSpec
from rethink.rollout.trace import RolloutTrace
from rethink.rules import Situation
from rethink.runtime import configure_logging
from rethink.seeds import get_layout_seeds

logger = logging.getLogger(__name__)
EPISODES_PER_CHUNK = 1000


@dataclass
class ReplanAtRandomIntervals:
    """The rule used for practice, so that the critic sees plans that were followed briefly as well as for long."""
    shortest: int = 2
    longest: int = 12
    new_plans: ClassVar[int] = 1

    def choose_plan(self, situation: Situation) -> tuple[np.ndarray, int]:
        # The new plan itself seeds the interval, so practice is repeatable however the rollouts are scheduled
        seed = [zlib.crc32(situation.new_plans.tobytes()), situation.step]
        return situation.new_plans[0], int(np.random.default_rng(seed).integers(self.shortest, self.longest + 1))


@dataclass
class PracticeExamples:
    """The training examples, one row for every step of every practice episode."""
    observations: np.ndarray  # (N, 2, obs_dim), what the robot saw
    actions: np.ndarray       # (N, n_actions, action_dim), what it did next
    steps_left: np.ndarray    # (N,), how many steps it then needed to finish
    layout_seeds: np.ndarray  # (N,), to hold out whole layouts for validation


def make_examples(trace: RolloutTrace, n_actions: int, max_steps_left: int) -> PracticeExamples:
    """Looks back at one finished episode and labels every step with how many were left."""
    steps = np.arange(trace.n_steps)
    if trace.success:
        steps_left = np.minimum(trace.n_steps - steps, max_steps_left)
    else:
        # Late in a failed rollout we cannot know whether `max_steps_left` more steps would have been enough
        steps = steps[steps <= trace.n_steps - max_steps_left]
        steps_left = np.full(len(steps), max_steps_left)

    # Past the end the rollout is over, so repeating the last action is harmless
    actions = np.concatenate([trace.actions, np.repeat(trace.actions[-1:], n_actions, axis=0)])
    return PracticeExamples(
        observations=np.stack([trace.observations[np.maximum(steps - 1, 0)], trace.observations[steps]], axis=1),
        actions=actions[steps[:, None] + np.arange(n_actions)],
        steps_left=steps_left.astype(np.float32),
        layout_seeds=np.full(len(steps), trace.layout_seed),
    )


def _load_one(job: tuple[Path, int, int]) -> PracticeExamples:
    path, n_actions, max_steps_left = job
    return make_examples(RolloutTrace.load(path), n_actions, max_steps_left)


def load_examples(practice_dir: str | Path, n_actions: int, max_steps_left: int, n_workers: int = 8) -> PracticeExamples:
    paths = sorted(Path(practice_dir).glob("rollout_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no practice rollouts in {practice_dir}")
    with ProcessPoolExecutor(n_workers) as pool:
        parts = list(pool.map(_load_one, [(path, n_actions, max_steps_left) for path in paths], chunksize=50))
    return PracticeExamples(**{name: np.concatenate([getattr(part, name) for part in parts]) for name in vars(parts[0])})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="Checkpoint of the policy that practises.")
    p.add_argument("--out", default=None, help="Folder for the recorded rollouts. Default: practice/ next to the checkpoint.")
    p.add_argument("--n-episodes", type=int, default=8000, help="Each one starts from its own layout.")
    p.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddim")
    p.add_argument("--sampler-steps", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    configure_logging()

    out_dir = Path(args.out) if args.out else Path(args.policy).parent / "practice"
    if any(out_dir.glob("rollout_*.npz")):
        p.error(f"{out_dir} already holds practice rollouts. Choose another folder with --out.")

    start_time = time.perf_counter()
    with RolloutPool(dict(path=args.policy, sampler=args.sampler, sampler_steps=args.sampler_steps), args.workers) as pool:
        for first in range(0, args.n_episodes, EPISODES_PER_CHUNK):
            layouts = get_layout_seeds("practice", min(EPISODES_PER_CHUNK, args.n_episodes - first), first)
            traces = pool.run(ReplanAtRandomIntervals(), [RolloutSpec(s) for s in layouts], max_steps=MAX_ROLLOUT_STEPS, save_traces_to=out_dir)
            logger.info(f"{first + len(traces)} episodes, {np.mean([t.success for t in traces]):.1%} of the last ones solved, {time.perf_counter() - start_time:.0f}s")
    logger.info(f"Practice saved to {out_dir}")


if __name__ == "__main__":
    main()
