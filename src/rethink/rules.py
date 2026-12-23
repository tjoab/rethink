"""
Rules that decide, every few steps, which plan the robot follows.

A rule answers one question: given the plan the robot is following and some new ones, which plan do we run, and for how
many steps? Adding a rule takes one class with a `choose_plan` method and one entry in RULES.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import ClassVar, Protocol

import numpy as np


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
    """The usual way: always take the new plan. `replan_every` is the action horizon (Ta) of the Diffusion Policy paper."""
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



# ------------------------------------------------------
# Rules by name, for the command line
# ------------------------------------------------------

RULES = {"timer": ReplanOnTimer, "variance": ReplanWhenUncertain}


def parse_rule(text: str) -> Rule:
    """'timer:replan_every=6' -> ReplanOnTimer(replan_every=6). Several settings are separated by commas."""
    name, _, settings_text = text.partition(":")
    if name not in RULES:
        raise ValueError(f"unknown rule '{name}'. Must be one of: {', '.join(RULES)}")
    settings = {}
    for setting in filter(None, settings_text.split(",")):
        key, _, value = setting.partition("=")
        settings[key] = float(value) if "." in value else int(value)

    allowed = {f.name for f in fields(RULES[name])}
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"rule '{name}' has no setting {sorted(unknown)}. It has: {sorted(allowed)}")
    return RULES[name](**settings)
