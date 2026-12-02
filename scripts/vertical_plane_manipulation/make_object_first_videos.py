"""Writes one MP4 per case of a run of plan_object_states_first.py, with the object graph's plan
(the object and the summed finger force F at its center, with τ as text) next to the best rounded
plan, drawn by the flat renderer of the experimental/contact-animation branch.

Run from the root of a checkout of experimental/contact-animation, so that its renderer is
imported:
    PYTHONPATH=. .venv/bin/python <this script> <run folder> <output folder>
"""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from planning_through_contact.visualize.vertical_plane_flat_animation import (
    FlatStyle,
    _darker,
    _draw_bodies,
    _draw_finger_paths,
    _draw_force,
    _draw_forces,
    _make_axes,
    _clear_moving_artists,
)
from planning_through_contact.visualize.vertical_plane_scene import (
    Force,
    Frame,
    Scene,
    make_scene_from_run_case,
)

KNOT_INTERVAL_DURATION = 0.5
FRAMES_PER_SECOND = 30
STYLE = FlatStyle(image_size_px=(960, 544))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("output_folder", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run_folder / "run.json").read_text())
    args.output_folder.mkdir(parents=True, exist_ok=True)
    for case in run["cases"]:
        path = args.output_folder / f"{case['name']}.mp4"
        _save_video(case, run["num_knot_points_per_segment"], path)
        print(f"Wrote {path}", flush=True)


def _save_video(case: dict, n: int, path: Path) -> None:
    """Saves the object graph's plan and the rounded plan side by side, frame by frame."""
    scene = make_scene_from_run_case(case, KNOT_INTERVAL_DURATION, FRAMES_PER_SECOND)
    coarse = _coarse_frames(np.array(case["object_graph"]["knot_points"]), n, scene)
    rounded_cost = case["results"]["object_first"]["rounding"]["cost"]
    coarse_fig, coarse_ax = _make_axes(scene, STYLE)
    full_fig, full_ax = _make_axes(scene, STYLE)
    _add_title(coarse_ax, f"object first (coarse), L = {case['object_graph']['L']:.4g}")
    _add_title(full_ax, f"full plan (rounded), U = {rounded_cost:.4g}")
    torque_text = coarse_ax.text(
        0.02, 0.86, "", transform=coarse_ax.transAxes, fontsize=13, color="0.2"
    )
    force_color = _darker(STYLE.finger_colors[0], STYLE)
    width, height = STYLE.image_size_px
    writer = imageio_ffmpeg.write_frames(str(path), (2 * width, height), fps=FRAMES_PER_SECOND)
    writer.send(None)
    for k, (frame, (coarse_frame, force, torque)) in enumerate(zip(scene.frames, coarse)):
        _clear_moving_artists(coarse_ax)
        _draw_bodies(coarse_ax, scene, coarse_frame, STYLE, alpha=1.0)
        _draw_force(coarse_ax, force, force_color, STYLE)
        torque_text.set_text(f"τ = {torque:+.3f} N·m")
        _clear_moving_artists(full_ax)
        _draw_finger_paths(full_ax, scene, STYLE, k)
        _draw_bodies(full_ax, scene, frame, STYLE, alpha=1.0)
        _draw_forces(full_ax, frame, STYLE)
        image = np.hstack([_pixels(coarse_fig), _pixels(full_fig)])
        writer.send(np.ascontiguousarray(image))
        if k == len(scene.frames) // 2:
            plt.imsave(path.with_suffix(".png"), image)
    writer.close()
    plt.close(coarse_fig)
    plt.close(full_fig)


def _coarse_frames(
    knot_points: npt.NDArray[np.float64], n: int, scene: Scene
) -> list[tuple[Frame, Force, float]]:
    """Returns, at each frame time of the scene, the object graph's object pose, its summed finger
    force in W at the object's center, and τ.

    knot_points has n rows (x, z, cos θ, sin θ, F, τ) per segment, with F in B. Consecutive
    segments share a knot point, so the last row of each segment but the last is left out. The
    pose is linear in (x, z, θ) between knot points, and F and τ hold the value of the interval's
    first knot point.
    """
    num_segments = len(knot_points) // n
    kept = [
        knot_points[s * n + k] for s in range(num_segments) for k in range(n - 1)
    ] + [knot_points[-1]]
    rows = np.array(kept)
    times = KNOT_INTERVAL_DURATION * np.arange(len(rows))
    theta = np.unwrap(np.arctan2(rows[:, 3], rows[:, 2]))
    frames = []
    for frame in scene.frames:
        t = min(frame.time, times[-1])
        x, z, th = (np.interp(t, times, values) for values in (rows[:, 0], rows[:, 1], theta))
        interval = min(int(t / KNOT_INTERVAL_DURATION), len(rows) - 1)
        F_B, torque = rows[interval, 4:6], rows[interval, 6]
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        zero = Force((x, z), (0.0, 0.0))
        coarse_frame = Frame(
            time=frame.time,
            object_pose=(x, z, th),
            finger_positions=[],
            finger_forces=[],
            table_forces=[],
            edge_force=zero,
            wall_forces=[],
        )
        frames.append((coarse_frame, Force((x, z), tuple(R @ F_B)), float(torque)))
    return frames


def _add_title(ax: plt.Axes, title: str) -> None:
    ax.text(0.02, 0.93, title, transform=ax.transAxes, fontsize=15, color="0.1")


def _pixels(fig: plt.Figure) -> npt.NDArray[np.uint8]:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3]


if __name__ == "__main__":
    main()
