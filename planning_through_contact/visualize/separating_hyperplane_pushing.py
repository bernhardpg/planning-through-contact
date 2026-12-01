"""Animations of planar pushing trajectories, one frame per knot point.

A trajectory is a list of knot point values z, ordered as KnotPointVariables.all():
(p, cos θ, sin θ, x, a, f, μ, β), with x the finger position and f the force in the object frame.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FuncAnimation, PillowWriter

from planning_through_contact.geometry.planar.planar_pose import PlanarPose

GIF_FRAMES_PER_SECOND = 4
# Length in metres of the force arrow for a scaled force of norm 1.
FORCE_ARROW_LENGTH_PER_UNIT = 0.05


def animate_trajectories(
    object_vertices: npt.NDArray[np.float64],
    finger_radius: float,
    target_pose: PlanarPose,
    trajectories: list[tuple[str, list[npt.NDArray[np.float64]]]],
    path: Path,
) -> None:
    """Saves a GIF with one panel per titled trajectory, in the world frame.

    Each panel shows the object in blue, the target pose dashed in red, the finger in orange
    (filled when μ > 0) with its earlier positions as a gray trail, and the force on the object as
    a red arrow at the finger. Values are drawn as they are, so an object with
    cos²θ + sin²θ < 1 is drawn distorted. All trajectories must have the same number of knot
    points.
    """
    num_frames = len(trajectories[0][1])
    if any(len(knot_points) != num_frames for _, knot_points in trajectories):
        raise ValueError("All trajectories must have the same number of knot points.")
    fig, axes = plt.subplots(1, len(trajectories), figsize=(5 * len(trajectories), 5))
    axes = np.atleast_1d(axes)
    outline = np.vstack([object_vertices, object_vertices[:1]])
    limits = _compute_axis_limits(outline, target_pose, [k for _, k in trajectories])

    def draw_frame(k: int) -> None:
        for ax, (title, knot_points) in zip(axes, trajectories):
            ax.clear()
            _draw_knot_point(ax, outline, finger_radius, target_pose, knot_points, k)
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
            ax.set_aspect("equal")
            ax.set_title(f"{title}, k = {k}")

    animation = FuncAnimation(fig, draw_frame, frames=num_frames)
    animation.save(path, writer=PillowWriter(fps=GIF_FRAMES_PER_SECOND))
    plt.close(fig)


def _draw_knot_point(
    ax: plt.Axes,
    outline: npt.NDArray[np.float64],
    finger_radius: float,
    target_pose: PlanarPose,
    knot_points: list[npt.NDArray[np.float64]],
    k: int,
) -> None:
    target_outline = np.array([target_pose.x, target_pose.y]) + outline @ _rotation(
        np.cos(target_pose.theta), np.sin(target_pose.theta)
    ).T
    ax.plot(target_outline[:, 0], target_outline[:, 1], "r--", lw=1)

    finger_trail = np.array([_finger_in_world(z) for z in knot_points[: k + 1]])
    ax.plot(finger_trail[:, 0], finger_trail[:, 1], color="gray", lw=1)

    z = knot_points[k]
    p, R, f, mu = z[0:2], _rotation(z[2], z[3]), z[8:10], z[10]
    outline_W = p + outline @ R.T
    ax.plot(outline_W[:, 0], outline_W[:, 1], color="tab:blue", lw=2)
    finger_W = _finger_in_world(z)
    ax.add_patch(
        plt.Circle(finger_W, finger_radius, color="tab:orange", fill=bool(mu > 1e-6), lw=2)
    )
    force_W = R @ f * FORCE_ARROW_LENGTH_PER_UNIT
    ax.arrow(finger_W[0], finger_W[1], force_W[0], force_W[1], color="tab:red", width=0.002)


def _compute_axis_limits(
    outline: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    trajectories: list[list[npt.NDArray[np.float64]]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Returns x and y limits that contain every object and finger position, with a margin."""
    reach = float(np.max(np.linalg.norm(outline, axis=1)))
    points = np.array(
        [z[0:2] for knots in trajectories for z in knots]
        + [_finger_in_world(z) for knots in trajectories for z in knots]
        + [[target_pose.x, target_pose.y]]
    )
    lower = points.min(axis=0) - reach
    upper = points.max(axis=0) + reach
    return (lower[0], upper[0]), (lower[1], upper[1])


def _rotation(cos_th: float, sin_th: float) -> npt.NDArray[np.float64]:
    return np.array([[cos_th, -sin_th], [sin_th, cos_th]])


def _finger_in_world(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns p + R x, the finger position in the world frame."""
    return z[0:2] + _rotation(z[2], z[3]) @ z[4:6]
