"""Animations of polygons stacked on a table in a vertical plane, moved by fingers, one frame per
knot point.

A trajectory is a list of knot point values. Each holds, in order, the object poses
(p, cos θ, sin θ), the finger positions and forces in the frame of each finger's object, and per
object the forces in the world frame at its corners from the table, at the table's edge point, and
at its corners from its support object.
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

from planning_through_contact.planning.planar.vertical_plane_stacking import (
    FingerSegmentState,
    KnotPointValues,
    ObjectSegmentState,
    StackingProblem,
    split_knot_point_values,
)

GIF_FRAMES_PER_SECOND = 3
# Length in metres of a force arrow for a force of 1 N.
FORCE_ARROW_LENGTH_PER_NEWTON = 0.05
# Length in metres of the edges of a drawn friction cone.
FRICTION_CONE_LENGTH = 0.04
OBJECT_COLORS = ["tab:gray", "tab:blue", "tab:cyan"]
FINGER_COLORS = ["tab:orange", "tab:green", "tab:purple"]
# A force is drawn when its norm in N exceeds this.
FORCE_DRAW_THRESHOLD = 1e-6


def animate_trajectories(
    problem: StackingProblem,
    target_poses: npt.NDArray[np.float64],
    object_states: list[list[ObjectSegmentState | None]],
    finger_states: list[list[FingerSegmentState]],
    trajectories: list[tuple[str, list[npt.NDArray[np.float64]]]],
    path: Path,
) -> None:
    """Saves a GIF with one panel per titled trajectory.

    Each trajectory has one knot point per instant, with the instants shared by two segments listed
    once, so frame i belongs to segment min(i // (n − 1), T − 1) for T segments of n knot points.
    Each panel shows the table, the target poses of the movable objects dashed in black, each object
    in its own color, and each finger in its own color with its earlier positions as a trail. For
    each finger contact and each corner contact it shows the friction cone shaded and the force as a
    red arrow. A finger is filled when its force is nonzero. Values are drawn as they are, so an object with cos²θ + sin²θ < 1 is drawn
    distorted.
    """
    num_frames = len(trajectories[0][1])
    num_segments = len(object_states)
    knot_points_per_segment = (num_frames - 1) // num_segments + 1
    fig, axes = plt.subplots(1, len(trajectories), figsize=(6 * len(trajectories), 5))
    axes = np.atleast_1d(axes)
    split = [[split_knot_point_values(problem, z) for z in knots] for _, knots in trajectories]
    finger_object_indices = [finger.object_index for finger in finger_states[0]]
    limits = _compute_axis_limits(problem, target_poses, finger_object_indices, split)

    def draw_frame(i: int) -> None:
        segment = min(i // (knot_points_per_segment - 1), num_segments - 1)
        for ax, (title, _), knot_points in zip(axes, trajectories, split):
            ax.clear()
            _draw_knot_point(
                ax, problem, target_poses, object_states[segment], finger_states[segment], knot_points, i, limits
            )
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
            ax.set_aspect("equal")
            states = ", ".join(
                f"object {o}: {state.name()}" for o, state in enumerate(object_states[segment]) if state
            )
            ax.set_title(f"{title}\nk = {i}, {states}", fontsize=8)
            _add_legend(ax, problem)

    animation = FuncAnimation(fig, draw_frame, frames=num_frames)
    animation.save(path, writer=PillowWriter(fps=GIF_FRAMES_PER_SECOND))
    plt.close(fig)


def _draw_knot_point(
    ax: plt.Axes,
    problem: StackingProblem,
    target_poses: npt.NDArray[np.float64],
    object_states: list[ObjectSegmentState | None],
    finger_states: list[FingerSegmentState],
    knot_points: list[KnotPointValues],
    i: int,
    limits: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    table_edge_x = min(problem.objects[0].table_edge_x, limits[0][1])
    ax.fill_between([limits[0][0], table_edge_x], [0, 0], [limits[1][0]] * 2, color="0.85")
    ax.plot([limits[0][0], table_edge_x], [0, 0], color="black", lw=2)
    z = knot_points[i]
    for o, obj in enumerate(problem.objects):
        outline = np.vstack([obj.object_vertices, obj.object_vertices[:1]])
        if not problem.is_fixed(o):
            target = target_poses[o]
            target_outline = target[:2] + outline @ _rotation(target).T
            ax.plot(target_outline[:, 0], target_outline[:, 1], "k--", lw=1)
        outline_W = z.poses[o][:2] + outline @ _rotation(z.poses[o]).T
        ax.plot(outline_W[:, 0], outline_W[:, 1], color=OBJECT_COLORS[o], lw=2)

    for j, finger in enumerate(finger_states):
        o = finger.object_index
        obj = problem.objects[o]
        color = FINGER_COLORS[j]
        trail = np.array([_finger_in_world(z_prev, o, j) for z_prev in knot_points[: i + 1]])
        ax.plot(trail[:, 0], trail[:, 1], color=color, lw=1, alpha=0.6)
        R = _rotation(z.poses[o])
        finger_W = _finger_in_world(z, o, j)
        f_W = R @ z.finger_forces[j]
        is_pushing = bool(np.linalg.norm(f_W) > FORCE_DRAW_THRESHOLD)
        ax.add_patch(plt.Circle(finger_W, problem.finger_radius, color=color, fill=is_pushing, lw=2))
        if finger.state.is_contact:
            _, _, normal = obj.face(finger.state.face_idx)
            tangent = np.array([-normal[1], normal[0]])
            contact_W = finger_W - problem.finger_radius * (R @ normal)
            _draw_friction_cone(ax, contact_W, R @ (-normal), R @ tangent, obj.finger_object_friction_coeff)
            _draw_force(ax, contact_W, f_W)

    up, right = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    for o, state in enumerate(object_states):
        if state is None:
            continue
        obj = problem.objects[o]
        R = _rotation(z.poses[o])
        for c in state.contact.corners_on_table(obj.num_faces):
            corner_W = z.poses[o][:2] + R @ obj.object_vertices[c]
            if state.support is None:
                _draw_friction_cone(ax, corner_W, up, right, obj.table_friction_coeff)
                _draw_force(ax, corner_W, z.table_forces[o, c])
                continue
            support = problem.objects[state.support.object_index]
            _, _, normal = support.face(state.support.face_index)
            R_k = _rotation(z.poses[state.support.object_index])
            tangent = np.array([-normal[1], normal[0]])
            _draw_friction_cone(ax, corner_W, R_k @ normal, R_k @ tangent, problem.object_friction_coeff)
            _draw_force(ax, corner_W, z.support_forces[o, c])


def _add_legend(ax: plt.Axes, problem: StackingProblem) -> None:
    handles = [
        Line2D([], [], color=OBJECT_COLORS[o], lw=2, label=f"object {o}{' (fixed)' if problem.is_fixed(o) else ''}")
        for o in range(problem.num_objects)
    ] + [
        Line2D([], [], color=FINGER_COLORS[j], marker="o", fillstyle="none", lw=1, label=f"finger {j} and its trail")
        for j in range(problem.num_fingers)
    ] + [
        Line2D([], [], color="0.4", marker="o", ls="", label="finger filled when it pushes"),
        Line2D([], [], color="k", ls="--", lw=1, label="target"),
        Patch(color="tab:red", alpha=0.15, label="friction cone"),
        Line2D([], [], color="tab:red", lw=2, label=f"force ({FORCE_ARROW_LENGTH_PER_NEWTON} m per N)"),
        Patch(color="0.85", label="table"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=6)


# TODO: Share _draw_friction_cone and _draw_force with the animation of one object on a table.
def _draw_friction_cone(
    ax: plt.Axes,
    point: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    tangent: npt.NDArray[np.float64],
    mu: float,
) -> None:
    """Shades the cone of forces normal ± μ tangent at point, with edges of length FRICTION_CONE_LENGTH."""
    edges = [d / np.linalg.norm(d) for d in (normal + mu * tangent, normal - mu * tangent)]
    corners = np.array([point, point + FRICTION_CONE_LENGTH * edges[0], point + FRICTION_CONE_LENGTH * edges[1]])
    ax.fill(corners[:, 0], corners[:, 1], color="tab:red", alpha=0.15, lw=0)


def _draw_force(ax: plt.Axes, point: npt.NDArray[np.float64], force: npt.NDArray[np.float64]) -> None:
    if np.linalg.norm(force) > FORCE_DRAW_THRESHOLD:
        arrow = force * FORCE_ARROW_LENGTH_PER_NEWTON
        ax.arrow(point[0], point[1], arrow[0], arrow[1], color="tab:red", width=0.002, length_includes_head=True)


def _finger_in_world(z: KnotPointValues, o: int, j: int) -> npt.NDArray[np.float64]:
    """Returns p + R xⱼ, with p and R the pose of finger j's object o."""
    return z.poses[o][:2] + _rotation(z.poses[o]) @ z.finger_positions[j]


def _compute_axis_limits(
    problem: StackingProblem,
    target_poses: npt.NDArray[np.float64],
    finger_object_indices: list[int],
    trajectories: list[list[KnotPointValues]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Returns x and z limits that contain every object and finger position, with a margin.

    finger_object_indices[j] is the object of finger j."""
    reach = max(float(np.max(np.linalg.norm(obj.object_vertices, axis=1))) for obj in problem.objects)
    knot_points = [z for knots in trajectories for z in knots]
    points = np.array(
        [z.poses[o][:2] for z in knot_points for o in range(problem.num_objects)]
        + [_finger_in_world(z, o, j) for z in knot_points for j, o in enumerate(finger_object_indices)]
        + list(target_poses[:, :2])
    )
    lower = points.min(axis=0) - reach - 0.03
    upper = points.max(axis=0) + reach + 0.03
    lower[1] = min(lower[1], -0.05)
    return (lower[0], upper[0]), (lower[1], upper[1])


# TODO: Share with _rotation of the animation of one object on a table, which takes cos θ and sin θ.
def _rotation(pose: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns R of a pose (p, cos θ, sin θ)."""
    return np.array([[pose[2], -pose[3]], [pose[3], pose[2]]])
