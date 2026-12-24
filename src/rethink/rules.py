"""
Rules that decide, every few steps, which plan the robot follows.

A rule answers one question: given the plan the robot is following and some new ones, which plan do we run, and for how
many steps? Adding a rule takes one class with a `choose_plan` method and one entry in RULES.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
from typing import ClassVar, Protocol

import numpy as np

from rethink.critic.network import Critic


@dataclass
class Situation:
    """What the robot knows at the moment of deciding."""
    step: int
    observations: np.ndarray                  # (obs_horizon, obs_dim), what the new plans were conditioned on
    new_plans: np.ndarray                     # (new_plans, pred_horizon, action_dim)
    actions_left_in_current_plan: np.ndarray  # (k, action_dim), planned earlier but not run yet. Empty at the start


class Rule(Protocol):
    new_plans: int  # how many new plans the policy has to propose for every decision

    def choose_plan(self, situation: Situation) -> tuple[np.ndarray, int]:
        """Returns the plan to follow from now on, and how many of its actions to run before deciding again."""
        ...


@dataclass
class ReplanOnTimer:
    """The usual way: always take the new plan. `replan_every` is the action horizon (Ta) of the diffusion policy paper."""
    replan_every: int = 8
    new_plans: ClassVar[int] = 1

    def choose_plan(self, situation: Situation) -> tuple[np.ndarray, int]:
        return situation.new_plans[0], self.replan_every


@dataclass
class ReplanWhenUncertain:
    """Take a new plan only if the policy's proposals disagree: their variance (px^2, per action) is above `threshold`."""
    threshold: float
    new_plans: int = 8
    decide_every: int = 4
    actions_compared: int = 8

    def choose_plan(self, situation: Situation) -> tuple[np.ndarray, int]:
        current_plan = situation.actions_left_in_current_plan
        if len(current_plan) < self.actions_compared:
            return situation.new_plans[0], self.decide_every

        variance = situation.new_plans[:, :self.actions_compared].var(axis=0).sum(axis=-1).mean()
        return (situation.new_plans[0] if variance > self.threshold else current_plan), self.decide_every


@dataclass
class CriticChoosesPlan:
    """
    A critic predicts how many steps are left with each plan, and the robot follows the lowest. 
    The current plan competes with the new ones: with one new plan the question is "keep or 
    replace?", with several it is "which is best?".
    """
    critic_path: str
    new_plans: int = 8
    decide_every: int = 4

    def choose_plan(self, situation: Situation) -> tuple[np.ndarray, int]:
        critic = _load_critic(self.critic_path)
        candidates = list(situation.new_plans)
        
        # The critic judges a fixed number of actions, so a nearly finished plan can no longer be compared
        if len(situation.actions_left_in_current_plan) >= critic.actions_judged:
            candidates.insert(0, situation.actions_left_in_current_plan)

        steps_left = critic.predict_steps_left(situation.observations, candidates)
        return candidates[int(steps_left.argmin())], self.decide_every


# Rules are sent to worker processes, so they carry the critic's path and each process loads it once
@lru_cache(maxsize=4)
def _load_critic(path: str) -> Critic:
    return Critic.load(path)



# ------------------------------------------------------
# Rules by name, for the command line
# ------------------------------------------------------

RULES = {"timer": ReplanOnTimer, "variance": ReplanWhenUncertain, "critic": CriticChoosesPlan}


def parse_rule(text: str, critic_path: str | None = None) -> Rule:
    """'timer:replan_every=6' -> ReplanOnTimer(replan_every=6). Several settings are separated by commas."""
    name, _, settings_text = text.partition(":")
    if name not in RULES:
        raise ValueError(f"unknown rule '{name}'. Must be one of: {', '.join(RULES)}")
    settings = {}
    for setting in filter(None, settings_text.split(",")):
        key, _, value = setting.partition("=")
        settings[key] = float(value) if "." in value else int(value)

    allowed = {f.name for f in fields(RULES[name])}
    if name == "critic":
        if critic_path is None:
            raise ValueError("the critic rule needs a trained critic: pass --critic")
        settings["critic_path"] = str(critic_path)
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"rule '{name}' has no setting {sorted(unknown)}. It has: {sorted(allowed - {'critic_path'})}")
    return RULES[name](**settings)
