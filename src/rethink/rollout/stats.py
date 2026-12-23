"""Summaries with confidence intervals, and paired comparisons between rules."""
from __future__ import annotations

import numpy as np

from rethink.rollout.trace import RolloutTrace


def bootstrap_over_layouts(values, layout_seeds, n_resamples: int = 10_000) -> tuple[float, float, float]:
    """
    Mean and 95% interval. Attempts at the same layout are averaged first and layouts are resampled, because repeated
    attempts at one layout are not independent evidence.
    """
    values, layout_seeds = np.asarray(values, dtype=float), np.asarray(layout_seeds)
    per_layout = np.array([values[layout_seeds == seed].mean() for seed in np.unique(layout_seeds)])
    draws = np.random.default_rng(0).integers(0, len(per_layout), (n_resamples, len(per_layout)))
    low, high = np.percentile(per_layout[draws].mean(axis=1), [2.5, 97.5])
    return float(per_layout.mean()), float(low), float(high)


def summarize(traces: list[RolloutTrace], step_limit: int) -> dict:
    """Each value is (mean, low, high)."""
    layouts = [t.layout_seed for t in traces]
    return {
        "step_limit": step_limit,
        "n_layouts": len(set(layouts)),
        "n_rollouts": len(traces),
        "solved": bootstrap_over_layouts([t.solved_within(step_limit) for t in traces], layouts),
        "steps_to_success": bootstrap_over_layouts([t.steps_to_success(step_limit) for t in traces], layouts),
        "best_score": bootstrap_over_layouts([t.best_score_within(step_limit) for t in traces], layouts),
        "decisions": bootstrap_over_layouts([(t.decision_steps < step_limit).sum() for t in traces], layouts),
    }


def compare(traces: list[RolloutTrace], reference: list[RolloutTrace], step_limit: int) -> dict:
    """Paired differences to `reference`: the same layouts and noise seeds, in the same order."""
    if [(t.layout_seed, t.noise_seed) for t in traces] != [(t.layout_seed, t.noise_seed) for t in reference]:
        raise ValueError("a paired comparison needs the same layouts and noise seeds in the same order")
    layouts = [t.layout_seed for t in traces]
    difference = lambda measure: bootstrap_over_layouts([float(measure(a)) - float(measure(b)) for a, b in zip(traces, reference)], layouts)
    return {
        "solved": difference(lambda t: t.solved_within(step_limit)),
        "steps_to_success": difference(lambda t: t.steps_to_success(step_limit)),
    }
