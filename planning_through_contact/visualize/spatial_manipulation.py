"""Animations of a box on a table in 3D, moved by fingers, one frame per knot point.

A trajectory is a list of knot point values, each ordered as (p, R, x₀, …, f₀, …, λ₀, …, λ₇),
with p and R the box's pose and R flattened row by row, x the finger positions and f the finger
forces in the object frame, and λ the forces at the box's corners in the world frame. With a table
edge, each knot point ends with, for each of an overhang's two crossing edges, the fraction along
the edge of the point where it crosses the table's edge, and the force at that point. The
animations do not draw these.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.spatial.spatial_manipulation import (
    CORNER_SIGNS,
    ObjectState,
    SpatialManipulationProblem,
)

GIF_FRAMES_PER_SECOND = 3
# Length in metres of a force arrow for a force of 1 N.
FORCE_ARROW_LENGTH_PER_NEWTON = 0.05
FINGER_COLOR = "tab:orange"
FORCE_COLOR = "black"
# A force of smaller norm, in N, is drawn as no force.
FORCE_DRAWING_TOLERANCE = 1e-6
# The x, y and z ranges of the axes, in metres. The table top is drawn over the x and y ranges.
AXIS_LIMITS = ((-0.1, 0.2), (-0.15, 0.15), (0.0, 0.3))
# Pairs of corners that differ in one coordinate's sign: the box's 12 edges.
BOX_EDGES = [
    (a, b)
    for a in range(len(CORNER_SIGNS))
    for b in range(a + 1, len(CORNER_SIGNS))
    if np.sum(CORNER_SIGNS[a] != CORNER_SIGNS[b]) == 1
]


def animate_trajectories(
    problem: SpatialManipulationProblem,
    target_pose: npt.NDArray[np.float64],
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    trajectories: list[tuple[str, list[npt.NDArray[np.float64]]]],
    path: Path,
) -> None:
    """Saves a GIF with one 3D panel per titled trajectory.

    Each trajectory has one knot point per instant, with the instants shared by two segments listed
    once, so frame i belongs to segment min(i // (n − 1), T − 1) for T segments of n knot points.
    Each panel shows the table top, the target pose dashed in red, the box in blue, the finger with
    its earlier positions as a trail, and each finger and table force as a black arrow at its contact
    point. A finger is filled when its force is nonzero. Values are drawn as they are, so a box
    whose R is not a rotation is drawn distorted.
    """
    num_frames = len(trajectories[0][1])
    fig = plt.figure(figsize=(6 * len(trajectories), 5.5))
    axes = [fig.add_subplot(1, len(trajectories), i + 1, projection="3d") for i in range(len(trajectories))]
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4, fontsize=8)

    def draw_frame(i: int) -> None:
        segment = _segment_of_frame(i, num_frames, len(object_states))
        for ax, (title, knot_points) in zip(axes, trajectories):
            ax.clear()
            _draw_knot_point(ax, problem, target_pose, finger_states[segment], knot_points, i)
            _format_axes(ax)
            ax.set_title(f"{title}\nk = {i}, {object_states[segment].name()}", fontsize=9)

    animation = FuncAnimation(fig, draw_frame, frames=num_frames)
    animation.save(path, writer=PillowWriter(fps=GIF_FRAMES_PER_SECOND))
    plt.close(fig)


def plot_knot_points(
    problem: SpatialManipulationProblem,
    target_pose: npt.NDArray[np.float64],
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    trajectories: list[tuple[str, list[npt.NDArray[np.float64]]]],
    knot_point_indices: list[int],
    path: Path,
) -> None:
    """Saves a figure with one row per titled trajectory and one column per knot point index, each
    panel drawn as a frame of animate_trajectories."""
    num_frames = len(trajectories[0][1])
    num_rows, num_columns = len(trajectories), len(knot_point_indices)
    fig = plt.figure(figsize=(3.2 * num_columns, 3.4 * num_rows))
    for row, (title, knot_points) in enumerate(trajectories):
        for column, i in enumerate(knot_point_indices):
            segment = _segment_of_frame(i, num_frames, len(object_states))
            ax = fig.add_subplot(num_rows, num_columns, row * num_columns + column + 1, projection="3d")
            _draw_knot_point(ax, problem, target_pose, finger_states[segment], knot_points, i)
            _format_axes(ax)
            ax.set_title(f"{title}\nk = {i}, {object_states[segment].name()}", fontsize=8)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4, fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _segment_of_frame(i: int, num_frames: int, num_segments: int) -> int:
    """Returns min(i // (n − 1), T − 1), the segment of frame i, for T segments of n knot points
    with the instants shared by two segments listed once."""
    knot_points_per_segment = (num_frames - 1) // num_segments + 1
    return min(i // (knot_points_per_segment - 1), num_segments - 1)


def _format_axes(ax: plt.Axes) -> None:
    ax.set_xlim(*AXIS_LIMITS[0])
    ax.set_ylim(*AXIS_LIMITS[1])
    ax.set_zlim(*AXIS_LIMITS[2])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-60)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def _draw_knot_point(
    ax: plt.Axes,
    problem: SpatialManipulationProblem,
    target_pose: npt.NDArray[np.float64],
    fingers: tuple[FingerState, ...],
    knot_points: list[npt.NDArray[np.float64]],
    i: int,
) -> None:
    """Draws the table, the target, the box, the fingers and the forces of knot point i."""
    (x_min, x_max), (y_min, y_max), _ = AXIS_LIMITS
    table = [[x_min, y_min, 0.0], [x_max, y_min, 0.0], [x_max, y_max, 0.0], [x_min, y_max, 0.0]]
    ax.add_collection3d(Poly3DCollection([table], color="lightgray", alpha=0.4))
    _draw_box(ax, problem, target_pose, color="tab:red", linestyle="--")
    z = knot_points[i]
    _draw_box(ax, problem, z, color="tab:blue", linestyle="-")
    p, R = z[:3], z[3:12].reshape(3, 3)
    num_fingers = problem.num_fingers
    positions = z[12 : 12 + 3 * num_fingers].reshape(num_fingers, 3)
    forces = z[12 + 3 * num_fingers : 12 + 6 * num_fingers].reshape(num_fingers, 3)
    num_corners = len(problem.corners)
    table_forces = z[12 + 6 * num_fingers : 12 + 6 * num_fingers + 3 * num_corners].reshape(num_corners, 3)
    for j, (x, f) in enumerate(zip(positions, forces)):
        trail = np.array([zz[:3] + zz[3:12].reshape(3, 3) @ zz[12 + 3 * j : 15 + 3 * j] for zz in knot_points[: i + 1]])
        ax.plot(*trail.T, color=FINGER_COLOR, alpha=0.4)
        finger_W = p + R @ x
        is_pressing = np.linalg.norm(f) > FORCE_DRAWING_TOLERANCE
        ax.scatter(
            *finger_W,
            s=120,
            color=FINGER_COLOR if is_pressing else "none",
            edgecolors=FINGER_COLOR,
            depthshade=False,
        )
        if is_pressing:
            normal, _, _ = problem.face(fingers[j].face_idx)
            _draw_force(ax, p + R @ (x - problem.finger_radius * normal), R @ f)
    for corner, force in zip(problem.corners, table_forces):
        if np.linalg.norm(force) > FORCE_DRAWING_TOLERANCE:
            _draw_force(ax, p + R @ corner, force)


def _draw_box(
    ax: plt.Axes,
    problem: SpatialManipulationProblem,
    pose: npt.NDArray[np.float64],
    color: str,
    linestyle: str,
) -> None:
    corners_W = pose[:3] + problem.corners @ pose[3:12].reshape(3, 3).T
    for a, b in BOX_EDGES:
        ax.plot(*corners_W[[a, b]].T, color=color, linestyle=linestyle, linewidth=1.2)


def _draw_force(ax: plt.Axes, point: npt.NDArray[np.float64], force: npt.NDArray[np.float64]) -> None:
    ax.quiver(*point, *(FORCE_ARROW_LENGTH_PER_NEWTON * force), color=FORCE_COLOR, linewidth=1.5)


def _legend_handles() -> list:
    return [
        Patch(color="lightgray", alpha=0.4, label="table top"),
        Line2D([], [], color="tab:blue", label="box"),
        Line2D([], [], color="tab:red", linestyle="--", label="target pose"),
        Line2D([], [], color=FINGER_COLOR, alpha=0.4, label="finger trail"),
        Line2D([], [], color=FINGER_COLOR, marker="o", linestyle="", label="finger, pressing"),
        Line2D(
            [], [], color=FINGER_COLOR, marker="o", markerfacecolor="none", linestyle="", label="finger, no force"
        ),
        Line2D([], [], color=FORCE_COLOR, linewidth=2, label=f"force ({FORCE_ARROW_LENGTH_PER_NEWTON} m per N)"),
    ]
