"""
Runs the policy in the gym-pusht simulator.

Many rollouts advance side by side: whenever some of them need new plans, those are sampled together in one batch. Every
rollout keeps its own noise (see seeds.py), so its result does not depend on what else is running.
"""
from __future__ import annotations

import multiprocessing
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
import numpy as np
import torch

from rethink.policy.checkpoint import load_policy
from rethink.policy.diffusion import DiffusionPolicy
from rethink.rollout.trace import RolloutTrace
from rethink.rules import Rule, Situation
from rethink.seeds import make_noise_generator

ENV_ID = "gym_pusht/PushT-v0"
MAX_ROLLOUT_STEPS = 600
SAMPLING_BATCH_SIZE = 32  # changing this changes the results slightly, see sample_plans



# ----------------------------------------------------------------
# Simulator
# ----------------------------------------------------------------

def make_env(max_steps: int = MAX_ROLLOUT_STEPS, render_mode: str | None = None) -> gym.Env:
    # "environment_state_agent_pos" is the keypoint observation that matches lerobot/pusht_keypoints
    return gym.make(
        ENV_ID, obs_type="environment_state_agent_pos", render_mode=render_mode, max_episode_steps=max_steps, disable_env_checker=True
    )


def flatten_observation(env_observation: dict) -> np.ndarray:
    """Pusher position followed by the keypoints of the T, as in the training data."""
    return np.concatenate([
        np.asarray(env_observation["agent_pos"], dtype=np.float32).ravel(),
        np.asarray(env_observation["environment_state"], dtype=np.float32).ravel(),
    ])



# ----------------------------------------------------------------
# A single rollout
# ----------------------------------------------------------------

@dataclass
class RolloutSpec:
    """
    What to roll out. The last three fields are for branching off an earlier rollout: `replay_actions` leads back to a moment
    in it, `forced_actions` are run from there before the rule takes over, and each `branch` continues with its own noise.
    """
    layout_seed: int
    noise_seed: int = 0
    replay_actions: np.ndarray | None = None
    forced_actions: np.ndarray | None = None
    branch: int = 0


class Rollout:
    def __init__(self, spec: RolloutSpec, rule: Rule, obs_horizon: int, max_steps: int) -> None:
        self.spec, self.rule, self.max_steps = spec, rule, max_steps
        self.env = make_env(max_steps)
        self.success = self.done = False

        first_observation = flatten_observation(self.env.reset(seed=spec.layout_seed)[0])
        self.recent_observations = deque([first_observation] * obs_horizon, maxlen=obs_horizon)
        self.observations, self.actions, self.scores = [first_observation], [], []
        self.decision_steps, self.action_horizons, self.chosen_plans, self.kept_current_plan, self.new_plans = [], [], [], [], []

        self.actions_to_run: deque = deque()
        self.actions_left_in_current_plan = np.zeros((0, 2), np.float32)
        if spec.replay_actions is not None:
            self.actions_to_run.extend(spec.replay_actions)
            while self.actions_to_run and not self.done:
                self.step()
        if spec.forced_actions is not None:
            self.actions_to_run.extend(spec.forced_actions)

    @property
    def n_steps(self) -> int:
        return len(self.actions)

    def needs_decision(self) -> bool:
        return not self.done and not self.actions_to_run

    def make_noise_generators(self) -> list[torch.Generator]:
        """One for each new plan the rule asks for."""
        spec = self.spec
        return [
            make_noise_generator(spec.layout_seed, spec.noise_seed, self.n_steps, plan_idx, spec.branch)
            for plan_idx in range(self.rule.new_plans)
        ]

    def decide(self, new_plans: np.ndarray) -> None:
        """`new_plans` is (new_plans, pred_horizon, action_dim). The rule picks what to run next."""
        current_plan = self.actions_left_in_current_plan
        plan, action_horizon = self.rule.choose_plan(Situation(
            step=self.n_steps, observations=np.stack(self.recent_observations),
            new_plans=new_plans, actions_left_in_current_plan=current_plan,
        ))
        self.actions_to_run.extend(plan[:action_horizon])
        self.actions_left_in_current_plan = plan[action_horizon:]

        padding = np.full((new_plans.shape[1] - len(plan), new_plans.shape[2]), np.nan, np.float32)
        self.decision_steps.append(self.n_steps)
        self.action_horizons.append(action_horizon)
        self.chosen_plans.append(np.concatenate([plan, padding]))
        self.kept_current_plan.append(plan is current_plan)
        self.new_plans.append(new_plans)

    def step(self) -> None:
        action = np.clip(self.actions_to_run.popleft(), self.env.action_space.low, self.env.action_space.high)
        env_observation, reward, terminated, truncated, _ = self.env.step(action)
        observation = flatten_observation(env_observation)

        self.recent_observations.append(observation)
        self.observations.append(observation)
        self.actions.append(action.astype(np.float32))
        # Rounded because the env sums the coverage in arbitrary order, so its last digits vary between identical rollouts
        self.scores.append(round(float(reward), 9))
        self.success = bool(terminated)
        self.done = self.success or truncated or self.n_steps >= self.max_steps

    def finish(self) -> RolloutTrace:
        self.env.close()
        return RolloutTrace(
            layout_seed=self.spec.layout_seed, noise_seed=self.spec.noise_seed, max_steps=self.max_steps, success=self.success,
            observations=np.stack(self.observations), actions=np.array(self.actions, np.float32), scores=np.array(self.scores),
            decision_steps=np.array(self.decision_steps, np.int32), action_horizons=np.array(self.action_horizons, np.int32),
            chosen_plans=np.array(self.chosen_plans, np.float32), kept_current_plan=np.array(self.kept_current_plan, bool),
            new_plans=np.array(self.new_plans, np.float32),
        )



# ----------------------------------------------------------------
# Many rollouts side by side
# ----------------------------------------------------------------

def sample_plans(policy: DiffusionPolicy, observations: torch.Tensor, generators: list[torch.Generator]) -> np.ndarray:
    """
    One plan per row of `observations` (rows, obs_horizon, obs_dim) -> (rows, pred_horizon, action_dim). Batches are always padded
    to the same size: results change very slightly with batch size, and contact amplifies that into a different rollout.
    """
    plans = []
    for start in range(0, len(observations), SAMPLING_BATCH_SIZE):
        batch = observations[start:start + SAMPLING_BATCH_SIZE]
        batch_generators = generators[start:start + SAMPLING_BATCH_SIZE]
        n_rows = len(batch)
        n_padding = SAMPLING_BATCH_SIZE - n_rows
        if n_padding:
            batch = torch.cat([batch, batch[:1].expand(n_padding, -1, -1)])
            batch_generators = batch_generators + [torch.Generator().manual_seed(0) for _ in range(n_padding)]
        plans.append(policy.sample(batch.to(policy.device), generator=batch_generators)[:n_rows, 0].cpu())
    return torch.cat(plans).numpy()


@torch.no_grad()
def run_rollouts(
    policy: DiffusionPolicy, rule: Rule, specs: list[RolloutSpec], max_steps: int = MAX_ROLLOUT_STEPS,
    save_traces_to: Path | None = None, n_side_by_side: int = 128,
) -> list[RolloutTrace]:
    """Traces come back in the order of `specs`."""
    traces: list[RolloutTrace | None] = [None] * len(specs)
    waiting = deque(enumerate(specs))
    running: dict[int, Rollout] = {}

    while waiting or running:
        while waiting and len(running) < n_side_by_side:
            idx, spec = waiting.popleft()
            running[idx] = Rollout(spec, rule, policy.obs_horizon, max_steps)

        # Rollouts wait for their new plans until a full batch is waiting, or nobody can move without one
        deciding = [rollout for rollout in running.values() if rollout.needs_decision()]
        if len(deciding) < len(running):
            n_full_batches = len(deciding) * rule.new_plans // SAMPLING_BATCH_SIZE
            deciding = deciding[:n_full_batches * SAMPLING_BATCH_SIZE // rule.new_plans]
        if deciding:
            observations = torch.from_numpy(np.stack([np.stack(r.recent_observations) for r in deciding]))
            plans = sample_plans(
                policy, observations.repeat_interleave(rule.new_plans, dim=0), [g for r in deciding for g in r.make_noise_generators()]
            )
            for rollout, new_plans in zip(deciding, plans.reshape(len(deciding), rule.new_plans, *plans.shape[1:])):
                rollout.decide(new_plans)

        for idx, rollout in list(running.items()):
            if not rollout.done and not rollout.needs_decision():
                rollout.step()
            if rollout.done:
                traces[idx] = rollout.finish()
                if save_traces_to is not None:
                    traces[idx].save(save_traces_to)
                del running[idx]
    return traces


_worker_policy: DiffusionPolicy | None = None

def _start_worker(policy_kwargs: dict) -> None:
    global _worker_policy
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    _worker_policy, _ = load_policy(**policy_kwargs)

def _run_in_worker(rule: Rule, specs: list[RolloutSpec], kwargs: dict) -> list[RolloutTrace]:
    return run_rollouts(_worker_policy, rule, specs, **kwargs)


class RolloutPool:
    """
    Splits rollouts over worker processes, because the simulator itself only uses one core. Same results as one process.
    `policy_kwargs` are the arguments of `load_policy`.
    """
    def __init__(self, policy_kwargs: dict, n_workers: int = 4) -> None:
        self.n_workers = n_workers
        self._pool = ProcessPoolExecutor(
            n_workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker, initargs=(policy_kwargs,)
        )

    def run(self, rule: Rule, specs: list[RolloutSpec], **kwargs) -> list[RolloutTrace]:
        futures = [self._pool.submit(_run_in_worker, rule, specs[i::self.n_workers], kwargs) for i in range(self.n_workers)]
        traces: list = [None] * len(specs)
        for i, future in enumerate(futures):
            traces[i::self.n_workers] = future.result()
        return traces

    def __enter__(self) -> RolloutPool:
        return self

    def __exit__(self, *_) -> None:
        self._pool.shutdown()
