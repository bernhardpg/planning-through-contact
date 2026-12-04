"""Animations of planar pushing trajectories with several fingers, one frame per knot point.

A trajectory is a list of knot point values z, ordered as KnotPoint.full() of
multi_finger_pushing: (p, cos θ, sin θ, x₀, …, f₀, …), with xⱼ the position of finger j and fⱼ its
force on the object, both in the object frame.
"""

# TODO(bernhardpg): Merge with visualize/separating_hyperplane_pushing.py, which draws one finger.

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
FINGER_COLORS = ["tab:orange", "tab:green", "tab:purple"]


def animate_trajectories(
    object_vertices: npt.NDArray[np.float64],
    num_fingers: int,
    finger_radius: float,
    target_pose: PlanarPose,
    trajectories: list[tuple[str, list[npt.NDArray[np.float64]]]],
    path: Path,
    table_height: float | None = None,
) -> None:
    """Saves a GIF with one panel per titled trajectory, in the world frame.

    Each panel shows the object in blue, the target pose dashed in red, each finger in its own
    color (filled when its force is nonzero) with its earlier positions as a trail, and each
    finger's force on the object as a red arrow at the finger. Values are drawn as they are, so
    an object with cos²θ + sin²θ < 1 is drawn distorted. All trajectories must have the same
    number of knot points. If table_height is given, the table is drawn as a horizontal line at
    that height.
    """
    num_frames = len(trajectories[0][1])
    if any(len(knot_points) != num_frames for _, knot_points in trajectories):
        raise ValueError("All trajectories must have the same number of knot points.")
    fig, axes = plt.subplots(1, len(trajectories), figsize=(5 * len(trajectories), 5))
    axes = np.atleast_1d(axes)
    outline = np.vstack([object_vertices, object_vertices[:1]])
    limits = _compute_axis_limits(outline, num_fingers, target_pose, [k for _, k in trajectories])

    def draw_frame(k: int) -> None:
        for ax, (title, knot_points) in zip(axes, trajectories):
            ax.clear()
            _draw_knot_point(ax, outline, num_fingers, finger_radius, target_pose, knot_points, k)
            if table_height is not None:
                ax.axhline(table_height, color="black", lw=2)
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
    num_fingers: int,
    finger_radius: float,
    target_pose: PlanarPose,
    knot_points: list[npt.NDArray[np.float64]],
    k: int,
) -> None:
    target_outline = np.array([target_pose.x, target_pose.y]) + outline @ _rotation(
        np.cos(target_pose.theta), np.sin(target_pose.theta)
    ).T
    ax.plot(target_outline[:, 0], target_outline[:, 1], "r--", lw=1)

    z = knot_points[k]
    p, R = z[0:2], _rotation(z[2], z[3])
    outline_W = p + outline @ R.T
    ax.plot(outline_W[:, 0], outline_W[:, 1], color="tab:blue", lw=2)
    for j in range(num_fingers):
        color = FINGER_COLORS[j]
        trail = np.array([_finger_in_world(z_prev, j) for z_prev in knot_points[: k + 1]])
        ax.plot(trail[:, 0], trail[:, 1], color=color, lw=1, alpha=0.6)
        finger_W = _finger_in_world(z, j)
        f = _finger_force(z, num_fingers, j)
        is_pushing = bool(np.linalg.norm(f) > 1e-6)
        ax.add_patch(plt.Circle(finger_W, finger_radius, color=color, fill=is_pushing, lw=2))
        if is_pushing:
            force_W = R @ f * FORCE_ARROW_LENGTH_PER_UNIT
            ax.arrow(
                finger_W[0], finger_W[1], force_W[0], force_W[1], color="tab:red", width=0.002
            )


def _compute_axis_limits(
    outline: npt.NDArray[np.float64],
    num_fingers: int,
    target_pose: PlanarPose,
    trajectories: list[list[npt.NDArray[np.float64]]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Returns x and y limits that contain every object and finger position, with a margin."""
    reach = float(np.max(np.linalg.norm(outline, axis=1)))
    points = np.array(
        [z[0:2] for knots in trajectories for z in knots]
        + [_finger_in_world(z, j) for knots in trajectories for z in knots for j in range(num_fingers)]
        + [[target_pose.x, target_pose.y]]
    )
    lower = points.min(axis=0) - reach
    upper = points.max(axis=0) + reach
    return (lower[0], upper[0]), (lower[1], upper[1])


def _rotation(cos_th: float, sin_th: float) -> npt.NDArray[np.float64]:
    return np.array([[cos_th, -sin_th], [sin_th, cos_th]])


def _finger_in_world(z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
    """Returns p + R xⱼ, the position of finger j in the world frame."""
    return z[0:2] + _rotation(z[2], z[3]) @ z[4 + 2 * j : 6 + 2 * j]


def _finger_force(z: npt.NDArray[np.float64], num_fingers: int, j: int) -> npt.NDArray[np.float64]:
    start = 4 + 2 * num_fingers + 2 * j
    return z[start : start + 2]
