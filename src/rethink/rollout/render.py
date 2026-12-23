"""
Replays recorded rollouts as a video. Several can be shown side by side.

    python -m rethink.rollout.render --traces <one>.npz <another>.npz --labels "one" "another" --out comparison.mp4
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from rethink.rollout.simulate import flatten_observation, make_env
from rethink.rollout.trace import RolloutTrace
from rethink.runtime import configure_logging

logger = logging.getLogger(__name__)
FRAME_SIZE = 512
WORLD_SIZE = 512.0
CAPTION_HEIGHT = 40
NEW_PLANS_COLOR = (42, 111, 187, 70)
CHOSEN_PLAN_COLOR = (217, 115, 26, 255)
LARGEST_REPLAY_ERROR = 0.01  # px. The simulator is deterministic, so more than this means the trace is wrong


def _draw_plan(draw: ImageDraw.ImageDraw, plan: np.ndarray, color: tuple, width: int) -> None:
    points = [tuple(point * FRAME_SIZE / WORLD_SIZE) for point in plan if np.isfinite(point).all()]
    if len(points) > 1:
        draw.line(points, fill=color, width=width)


def render_frames(trace: RolloutTrace, label: str = "") -> list[np.ndarray]:
    """One frame per env step: the scene, the plans that were on offer (blue) and the one being followed (orange)."""
    env = make_env(trace.max_steps, render_mode="rgb_array")
    env.reset(seed=trace.layout_seed)

    frames = []
    for step in range(trace.n_steps + 1):
        scene = Image.fromarray(env.render()).resize((FRAME_SIZE, FRAME_SIZE)).convert("RGBA")
        overlay = Image.new("RGBA", scene.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        decision = int(np.searchsorted(trace.decision_steps, step, side="right")) - 1
        if decision >= 0 and step < trace.n_steps:
            actions_since = step - int(trace.decision_steps[decision])
            for plan in trace.new_plans[decision]:
                _draw_plan(draw, plan[actions_since:], NEW_PLANS_COLOR, 2)
            _draw_plan(draw, trace.chosen_plans[decision][actions_since:], CHOSEN_PLAN_COLOR, 3)

        frame = Image.new("RGB", (FRAME_SIZE, FRAME_SIZE + CAPTION_HEIGHT), "white")
        frame.paste(Image.alpha_composite(scene, overlay).convert("RGB"), (0, CAPTION_HEIGHT))
        score = trace.scores[step - 1] if step else 0.0
        is_done = trace.success and step == trace.n_steps
        ImageDraw.Draw(frame).text((8, 6), f"{label}\nstep {step}   score {score:.2f}{'   SOLVED' if is_done else ''}", fill="black")
        frames.append(np.asarray(frame))

        if step < trace.n_steps:
            env_observation, *_ = env.step(trace.actions[step])
            error = np.abs(flatten_observation(env_observation) - trace.observations[step + 1]).max()
            if error > LARGEST_REPLAY_ERROR:
                raise RuntimeError(f"the replay left the recorded path at step {step + 1} (off by {error:.2f} px)")
    env.close()
    return frames


def write_video(columns: list[list[np.ndarray]], path: str | Path, fps: int, max_frames: int | None = None) -> int:
    """Rollouts that finish early hold their last frame."""
    n_frames = min(max(len(frames) for frames in columns), max_frames or 10**9)
    video = [np.hstack([frames[min(i, len(frames) - 1)] for frames in columns]) for i in range(n_frames)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, video, fps=fps, codec="libx264", out_pixel_format="yuv420p")
    return n_frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", nargs="+", required=True, help="One or more rollout_*.npz files.")
    p.add_argument("--labels", nargs="+", default=None, help="A caption for each trace.")
    p.add_argument("--out", required=True, help="Path of the .mp4 to write.")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()
    configure_logging()
    labels = args.labels or [""] * len(args.traces)
    if len(labels) != len(args.traces):
        p.error("give one label per trace")

    columns = [render_frames(RolloutTrace.load(path), label) for path, label in zip(args.traces, labels)]
    n_frames = write_video(columns, args.out, args.fps, args.max_frames)
    logger.info(f"{n_frames} frames written to {args.out}")


if __name__ == "__main__":
    main()
