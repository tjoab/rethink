"""
Turns recorded rollouts into pictures and videos.

A recording holds the exact position of the pusher and the T at every step, so we can draw the scene ourselves and make it
look the way we want. All colors are settings of a `Look`, and PRESETS holds the ready-made ones.

    python -m rethink.rollout.render --traces <one>.npz <another>.npz --labels "one" "another" --out comparison.mp4
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from rethink.rollout.trace import RolloutTrace
from rethink.runtime import configure_logging

logger = logging.getLogger(__name__)

PUSHER_RADIUS = 15
# The corners of the T around its own origin: 4 for the bar and 4 for the stem, in the same order as in an observation
CORNERS = np.array([(-60, 0), (60, 0), (60, 30), (-60, 30), (-15, 30), (15, 30), (15, 120), (-15, 120)])
TARGET = CORNERS @ np.array([[1, 1], [-1, 1]]) / np.sqrt(2) + 256  # centered, and turned by 45 degrees
WHOLE_BOARD = (0, 0, 512)  # left, top and size of the part to show
SMOOTHING = 3              # pictures are drawn this much larger and then scaled down, for smooth edges
CAPTION_HEIGHT = 56
TIMELINE_HEIGHT = 30
MARGIN = 14                # left and right of the captions and the timeline
TRAIL_STEPS = 15           # how much of the pusher's past a video shows



# ------------------------------------------------------
# How it looks
# ------------------------------------------------------

@dataclass(frozen=True)
class Look:
    background: str = "#ffffff"
    text: str = "#2f3e46"
    block: str = "#2f3e46"
    block_opacity: float = 0.92  # a little see-through, so that the target stays visible below
    target: str = "#f1ede6"
    target_outline: str = "#a59c8c"
    pusher: str = "#8a8f98"      # when it follows neither a kept nor a new plan
    keep_plan: str = "#f26430"
    new_plan: str = "#2f6fed"
    trail: str = "#c9cdd4"
    empty_timeline: str = "#eceef1"
    line_width: float = 3.6


PRESETS = {
    "clean": Look(),
    "dark": Look(
        background="#0e1420", text="#dfe7f3", block="#dfe7f3", target="#1b2a3f", target_outline="#5b7ba6",
        pusher="#8a94a6", keep_plan="#ff8a5c", new_plan="#5cc8ff", trail="#4a566b", empty_timeline="#1b2536",
    ),
}


@dataclass
class Line:
    """A path in the scene. A fading one starts out transparent, for where the pusher came from."""
    points: np.ndarray
    color: str
    fades: bool = False



# ------------------------------------------------------
# One picture
# ------------------------------------------------------

def _make_block(corners: np.ndarray, rounding: float = 5) -> Polygon:
    block = unary_union([Polygon(corners[:4]).buffer(0.3), Polygon(corners[4:]).buffer(0.3)])
    return block.buffer(-rounding).buffer(rounding)


@cache
def _make_target(dash: float = 7, gap: float = 5) -> tuple[Polygon, list[Polygon]]:
    """The target and the dashes around it."""
    target = _make_block(TARGET)
    n_dashes = int(target.exterior.length // (dash + gap))
    starts = np.arange(n_dashes) * target.exterior.length / n_dashes
    dashes = [LineString([target.exterior.interpolate(start + t) for t in np.linspace(0, dash, 7)]).buffer(0.9) for start in starts]
    return target, dashes


def draw_scene(
    observation: np.ndarray, look: Look = PRESETS["clean"], lines: list[Line] = (), pusher_color: str | None = None,
    view: tuple[float, float, float] = WHOLE_BOARD, size: int = 512,
) -> Image.Image:
    """`observation` is the pusher's position followed by the 8 corners of the T. `view` zooms in on a part of the board."""
    left, top, extent = view
    scale = size * SMOOTHING / extent
    scene = Image.new("RGB", (size * SMOOTHING, size * SMOOTHING), look.background)
    draw = ImageDraw.Draw(scene)

    def to_pixels(shape: Polygon) -> list[tuple[float, float]]:
        return [((x - left) * scale, (y - top) * scale) for x, y in shape.exterior.coords]

    def draw_transparent(shapes: list[Polygon], color: str, opacities: np.ndarray) -> None:
        mask = Image.new("L", scene.size, 0)
        for shape, opacity in zip(shapes, opacities):
            ImageDraw.Draw(mask).polygon(to_pixels(shape), fill=round(opacity * 255))
        scene.paste(Image.new("RGB", scene.size, color), mask=mask)

    target, dashes = _make_target()
    draw.polygon(to_pixels(target), fill=look.target)
    for dash in dashes:
        draw.polygon(to_pixels(dash), fill=look.target_outline)

    drawable = [line for line in lines if len(line.points) > 1 and np.ptp(line.points, axis=0).max() > 0.5]
    for line in drawable:
        if line.fades:
            path = LineString(line.points)
            cuts = np.linspace(0, 1, max(20, int(path.length // 2)) + 1)
            pieces = [LineString([path.interpolate(t, normalized=True) for t in cuts[i:i + 2]]).buffer(look.line_width / 2) for i in range(len(cuts) - 1)]
            draw_transparent(pieces, line.color, np.linspace(0.1, 1, len(pieces)))
    draw_transparent([_make_block(observation[2:].reshape(8, 2))], look.block, [look.block_opacity])
    for line in drawable:
        if not line.fades:
            draw.polygon(to_pixels(LineString(line.points).buffer(look.line_width / 2)), fill=line.color)

    pusher = Point(*observation[:2])
    draw.polygon(to_pixels(pusher.buffer(PUSHER_RADIUS)), fill=look.background)
    draw.polygon(to_pixels(pusher.buffer(PUSHER_RADIUS - 1.5)), fill=pusher_color or look.pusher)
    return scene.resize((size, size), Image.LANCZOS)



# ------------------------------------------------------
# Videos
# ------------------------------------------------------

def zoom_in(traces: list[RolloutTrace], margin: float = 12) -> tuple[float, float, float]:
    """The smallest square view in which everything that happens stays visible."""
    points = np.concatenate([TARGET, *(trace.observations.reshape(-1, 2) for trace in traces)])
    lowest, highest = points.min(axis=0) - PUSHER_RADIUS - margin, points.max(axis=0) + PUSHER_RADIUS + margin
    extent = min((highest - lowest).max(), WHOLE_BOARD[2])
    left, top = np.clip((lowest + highest - extent) / 2, 0, WHOLE_BOARD[2] - extent)
    return float(left), float(top), float(extent)


def _draw_timeline(draw: ImageDraw.ImageDraw, trace: RolloutTrace, step: int, last_step: int, look: Look, width: int, top: int) -> None:
    """A bar with one block for every decision so far, in the color of what the robot decided."""
    per_step = (width - 2 * MARGIN) / last_step
    draw.rounded_rectangle([MARGIN, top, width - MARGIN, top + 9], radius=4, fill=look.empty_timeline)
    ends = np.append(trace.decision_steps[1:], trace.n_steps)
    for start, end, kept in zip(trace.decision_steps, np.minimum(ends, step), trace.kept_current_plan):
        if end > start:
            left, right = MARGIN + start * per_step, MARGIN + end * per_step
            draw.rectangle([left, top, max(left, right - 1.5), top + 9], fill=look.keep_plan if kept else look.new_plan)


def draw_rollout(
    trace: RolloutTrace, label: str = "", look: Look = PRESETS["clean"], view: tuple[float, float, float] = WHOLE_BOARD,
    timeline_steps: int | None = None,
) -> list[Image.Image]:
    """
    One picture per step. The pusher and its plan have the color of the last decision: did the robot keep its plan or take a
    new one? The timeline below shows all decisions. Give rollouts the same `timeline_steps` to compare how long they took.
    """
    pictures = []
    for step in range(trace.n_steps + 1):
        lines, color = [Line(trace.observations[max(0, step - TRAIL_STEPS):step + 1, :2], look.trail, fades=True)], None
        decision = int(np.searchsorted(trace.decision_steps, step, side="right")) - 1
        if decision >= 0:
            color = look.keep_plan if trace.kept_current_plan[decision] else look.new_plan
            plan = trace.chosen_plans[decision][step - trace.decision_steps[decision]:]
            plan = plan[np.isfinite(plan).all(axis=1)]
            if step < trace.n_steps:
                lines.append(Line(np.vstack([trace.observations[step][:2], plan]), color))

        scene = draw_scene(trace.observations[step], look, lines, color, view)
        picture = Image.new("RGB", (scene.width, CAPTION_HEIGHT + scene.height + TIMELINE_HEIGHT), look.background)
        picture.paste(scene, (0, CAPTION_HEIGHT))
        draw = ImageDraw.Draw(picture)
        covered = trace.scores[step - 1] * 0.95 if step else 0
        progress = f"solved after {step} steps" if trace.success and step == trace.n_steps else f"step {step}, {covered:.0%} covered"
        draw.text((MARGIN, 8), label, fill=look.text, font=ImageFont.load_default(20))
        draw.text((MARGIN, 34), progress, fill=look.text, font=ImageFont.load_default(15))
        _draw_timeline(draw, trace, step, timeline_steps or trace.n_steps, look, picture.width, CAPTION_HEIGHT + scene.height + 6)
        pictures.append(picture)
    return pictures


def write_video(columns: list[list[Image.Image]], path: str | Path, fps: int = 20) -> int:
    """Puts rollouts side by side and saves them as .mp4 or .gif. Rollouts that finish early hold their last picture."""
    n_frames = max(len(pictures) for pictures in columns)
    frames = [np.hstack([np.asarray(pictures[min(i, len(pictures) - 1)]) for pictures in columns]) for i in range(n_frames)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if Path(path).suffix == ".gif":
        images = [Image.fromarray(frame).quantize(128) for frame in frames]
        images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)
    else:
        imageio.mimsave(path, frames, fps=fps, codec="libx264", out_pixel_format="yuv420p")
    return n_frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", nargs="+", required=True, help="One or more rollout_*.npz files.")
    p.add_argument("--labels", nargs="+", default=None, help="A caption for each trace.")
    p.add_argument("--out", required=True, help="Path of the .mp4 or .gif to write.")
    p.add_argument("--look", choices=list(PRESETS), default="clean")
    p.add_argument("--background", default=None, help="Replaces the background color of the look, for example '#faf7f2'.")
    p.add_argument("--zoom", action="store_true", help="Show only the part of the board where something happens.")
    p.add_argument("--fps", type=int, default=20, help="The robot takes 10 steps per second, so 20 is twice its real speed.")
    args = p.parse_args()
    configure_logging()
    labels = args.labels or [""] * len(args.traces)
    if len(labels) != len(args.traces):
        p.error("give one label per trace")

    look = PRESETS[args.look]
    if args.background:
        ImageColor.getrgb(args.background)  # stops here if the color is misspelled
        look = replace(look, background=args.background)
    traces = [RolloutTrace.load(path) for path in args.traces]
    view = zoom_in(traces) if args.zoom else WHOLE_BOARD
    longest = max(trace.n_steps for trace in traces)
    n_frames = write_video([draw_rollout(trace, label, look, view, longest) for trace, label in zip(traces, labels)], args.out, args.fps)
    logger.info(f"{n_frames} frames written to {args.out}")


if __name__ == "__main__":
    main()
