"""
Compares rules on the same layouts and the same noise.

    python -m rethink.evaluate --policy runs/<run>/last.pt --critic runs/<run>/critic.pt \\
        --rules timer:replan_every=6 variance:threshold=0.4 critic:new_plans=1 critic:new_plans=8
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict
from pathlib import Path

from rethink.rollout.simulate import MAX_ROLLOUT_STEPS, RolloutPool, RolloutSpec
from rethink.rollout.stats import compare, summarize
from rethink.rules import parse_rule
from rethink.runtime import configure_logging
from rethink.seeds import LAYOUT_SPLITS, get_layout_seeds

logger = logging.getLogger(__name__)
STEP_LIMITS = (200, 300, 600)
MAIN_STEP_LIMIT = 300


def format_interval(interval: tuple[float, float, float], as_percent: bool = False, signed: bool = False) -> str:
    scale, sign = (100 if as_percent else 1), ("+" if signed else "")
    mean, low, high = (f"{value * scale:{sign}.1f}" for value in interval)
    return f"{mean} [{low}, {high}]"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="Policy checkpoint.")
    p.add_argument("--critic", default=None, help="Critic checkpoint, for the critic rule.")
    p.add_argument("--rules", nargs="+", required=True, help="For example timer:replan_every=6. The first one is what the others are compared with.")
    p.add_argument("--split", choices=list(LAYOUT_SPLITS), default="dev", help="Which starting layouts to use.")
    p.add_argument("--first-layout", type=int, default=0, help="Where in the split to start.")
    p.add_argument("--n-layouts", type=int, default=100)
    p.add_argument("--attempts-per-layout", type=int, default=2, help="Each attempt has its own noise.")
    p.add_argument("--final", action="store_true", help="Required with --split test. Only for a frozen method.")
    p.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddim")
    p.add_argument("--sampler-steps", type=int, default=10)
    p.add_argument("--out", default=None, help="Results folder. Default: evaluations/ next to the policy checkpoint.")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    configure_logging()
    if args.split == "test" and not args.final:
        p.error("the test split is for the final evaluation only. Pass --final if the method is frozen.")

    rules = {text: parse_rule(text, args.critic) for text in args.rules}
    specs = [
        RolloutSpec(layout_seed, noise_seed)
        for layout_seed in get_layout_seeds(args.split, args.n_layouts, args.first_layout) for noise_seed in range(args.attempts_per_layout)
    ]
    # Everything that changes the numbers is part of the path, so different runs never overwrite each other
    layouts = f"{args.split}_{args.first_layout}-{args.first_layout + args.n_layouts - 1}_x{args.attempts_per_layout}"
    critic = f"_{Path(args.critic).stem}" if args.critic else ""
    base_dir = Path(args.out) if args.out else Path(args.policy).parent / "evaluations"
    out_dir = base_dir / f"{Path(args.policy).stem}{critic}_{args.sampler}{args.sampler_steps}_{layouts}"

    reference = None
    with RolloutPool(dict(path=args.policy, sampler=args.sampler, sampler_steps=args.sampler_steps), args.workers) as pool:
        for text, rule in rules.items():
            start_time = time.perf_counter()
            file_name = re.sub(r"[^\w.]+", "_", text)
            traces = pool.run(rule, specs, max_steps=MAX_ROLLOUT_STEPS, save_traces_to=out_dir / "traces" / file_name)

            summaries = [summarize(traces, limit) for limit in STEP_LIMITS]
            main_summary = summaries[STEP_LIMITS.index(MAIN_STEP_LIMIT)]
            logger.info(f"{text}  ({len(traces)} rollouts, {time.perf_counter() - start_time:.0f}s)")
            logger.info("    solved within " + ", ".join(f"{s['step_limit']} steps: {format_interval(s['solved'], as_percent=True)}%" for s in summaries))
            logger.info(f"    steps to success (cap {MAIN_STEP_LIMIT}): {format_interval(main_summary['steps_to_success'])}")

            difference = None
            if reference is None:
                reference = traces
            else:
                difference = compare(traces, reference, MAIN_STEP_LIMIT)
                logger.info(
                    f"    compared with {args.rules[0]}: {format_interval(difference['solved'], as_percent=True, signed=True)} points solved "
                    f"within {MAIN_STEP_LIMIT}, {format_interval(difference['steps_to_success'], signed=True)} steps"
                )
            (out_dir / f"{file_name}.json").write_text(json.dumps({
                "rule": {"name": text, **asdict(rule)}, "arguments": vars(args), "summaries": summaries,
                "difference_to_first_rule": difference,
                "rollouts": [{"layout_seed": t.layout_seed, "noise_seed": t.noise_seed, "success": t.success, "n_steps": t.n_steps} for t in traces],
            }, indent=1))
    logger.info(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
