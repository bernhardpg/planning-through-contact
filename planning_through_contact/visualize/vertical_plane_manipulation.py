"""Animations of an object on a table in a vertical plane, moved by fingers, one frame per knot point.

A trajectory is a list of knot point values, ordered as knot_point_values of
vertical_plane_manipulation: (p, cos θ, sin θ, x₀, …, f₀, …, λ₀, …, λ_e, λ_w,0, …), with x the
finger positions and f the finger forces in the object frame, λ the forces at the object's corners,
λ_e the force at the table's edge point and λ_w the forces of the wall at the object's corners, all
in the world frame. Then come the parallel-jaw gripper's configuration, (p_h, w) with a fixed jaw
axis and (p_h, w, cos θ_h, sin θ_h) with a rotating one, with the midpoint p_h of the jaw tips in the world frame,
opening w and jaw axis angle θ_h, the hand's pose (h, cos ψ, sin ψ) and, for each finger's arm,
(c₁, s₁, c₂, s₂, cos q₁, sin q₁, cos q₂, sin q₂). Here (c₁, s₁) and (c₂, s₂) are the cosine and sine
of the angles of link 1 and link 2 from the world frame's x axis, q₁ is the angle of link 1 from the
x axis of the hand's frame, or of the world frame without a hand, and q₂ is the angle from link 1
to link 2.

The wall forces are there only when the problem has a wall, the gripper's configuration only when
it has a parallel-jaw gripper, the hand's pose only when it has a hand, and the entries of the arms
only when it has arms.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FuncAnimation, PillowWriter

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    JAW_SIGNS,
    NUM_ARM_ANGLE_VALUES,
    Hand,
    ObjectState,
    ParallelJawGripper,
    TableContact,
    TwoLinkArm,
    VerticalPlaneProblem,
    jaw_axis,
    jaw_tip_in_world,
)

GIF_FRAMES_PER_SECOND = 3
# Length in metres of a force arrow for a force of 1 N.
FORCE_ARROW_LENGTH_PER_NEWTON = 0.05
# Length in metres of the edges of a drawn friction cone.
FRICTION_CONE_LENGTH = 0.04
FINGER_COLORS = ["tab:orange", "tab:green", "tab:purple"]


def animate_trajectories(
    problem: VerticalPlaneProblem,
    target_pose: PlanarPose,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    trajectories: list[tuple[str, list[npt.NDArray[np.float64]] | None]],
    path: Path,
) -> None:
    """Saves a GIF with one panel per titled trajectory.

    A trajectory given as None has no knot points, and its panel shows only the table and the
    target pose under its title.

    Each trajectory has one knot point per instant, with the instants shared by two segments listed
    once, so frame i belongs to segment min(i // (n − 1), T − 1) for T segments of n knot points.
    Each panel shows:

    - the table with its edge, and the wall if there is one
    - the target pose dashed in red, and the object in blue
    - each finger in its own color, with its earlier positions as a trail, filled when its force is
      nonzero
    - if the problem has arms, each finger's arm as two black links, with a legend entry
    - if the problem has a hand, the hand as a gray rectangle, with a legend entry
    - if the problem has a parallel-jaw gripper, its jaws and palm as black bars and the midpoint
      of its jaw tips as a black dot, each with a legend entry. The palm is a bar of width w̄ along
      the jaw axis a, centered at p_h + ℓ a⊥, where p_h is the midpoint, ℓ the jaw length and a⊥
      the jaw axis turned by +90°. Jaw j goes from its tip t_j to t_j + ℓ a⊥.
    - for each contact, its friction cone shaded and its force as a red arrow

    Values are drawn as they are, so an object with cos²θ + sin²θ < 1 is drawn distorted.
    """
    given = [knot_points for _, knot_points in trajectories if knot_points is not None]
    if not given:
        raise ValueError("Every trajectory is None. Pass at least one trajectory with knot points.")
    num_frames = len(given[0])
    num_segments = len(object_states)
    knot_points_per_segment = (num_frames - 1) // num_segments + 1
    fig, axes = plt.subplots(1, len(trajectories), figsize=(6 * len(trajectories), 5))
    axes = np.atleast_1d(axes)
    limits = _compute_axis_limits(problem, target_pose, given)

    def draw_frame(i: int) -> None:
        segment = min(i // (knot_points_per_segment - 1), num_segments - 1)
        for ax, (title, knot_points) in zip(axes, trajectories):
            ax.clear()
            _draw_table_and_target(ax, problem, target_pose, limits)
            if knot_points is not None:
                _draw_knot_point(
                    ax,
                    problem,
                    object_states[segment],
                    finger_states[segment],
                    knot_points,
                    i,
                )
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
            ax.set_aspect("equal")
            ax.set_title(f"{title}\nk = {i}, {object_states[segment].name()}", fontsize=9)

    animation = FuncAnimation(fig, draw_frame, frames=num_frames)
    animation.save(path, writer=PillowWriter(fps=GIF_FRAMES_PER_SECOND))
    plt.close(fig)


def _draw_table_and_target(
    ax: plt.Axes,
    problem: VerticalPlaneProblem,
    target_pose: PlanarPose,
    limits: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    edge_x = min(problem.table_edge_x, limits[0][1])
    ax.fill_between([limits[0][0], edge_x], [0, 0], [limits[1][0]] * 2, color="0.85")
    ax.plot([limits[0][0], edge_x], [0, 0], color="black", lw=2)
    if problem.wall is not None:
        ax.fill_betweenx(
            [limits[1][0], limits[1][1]], [problem.wall.x] * 2, [limits[0][1]] * 2, color="0.85"
        )
        ax.plot([problem.wall.x] * 2, [limits[1][0], limits[1][1]], color="black", lw=2)
    outline = np.vstack([problem.object_vertices, problem.object_vertices[:1]])
    target_R = _rotation(np.cos(target_pose.theta), np.sin(target_pose.theta))
    target_outline = np.array([target_pose.x, target_pose.y]) + outline @ target_R.T
    ax.plot(target_outline[:, 0], target_outline[:, 1], "r--", lw=1)


def _draw_knot_point(
    ax: plt.Axes,
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    finger_states: tuple[FingerState, ...],
    knot_points: list[npt.NDArray[np.float64]],
    i: int,
) -> None:
    outline = np.vstack([problem.object_vertices, problem.object_vertices[:1]])
    z = knot_points[i]
    layout = _Layout(problem)
    p, R = z[0:2], _rotation(z[2], z[3])
    outline_W = p + outline @ R.T
    ax.plot(outline_W[:, 0], outline_W[:, 1], color="tab:blue", lw=2)

    if problem.arms is not None:
        for j, arm in enumerate(problem.arms):
            joints = layout.arm_joints_in_world(z, arm, j)
            ax.plot(
                joints[:, 0],
                joints[:, 1],
                color="black",
                lw=3,
                marker="o",
                ms=4,
                label=f"arm of finger {j}",
            )
    if problem.hand is not None:
        hand_corners_W = layout.hand_corners_in_world(z, problem.hand)
        ax.fill(hand_corners_W[:, 0], hand_corners_W[:, 1], color="0.6", label="hand")
    if problem.parallel_jaw_gripper is not None:
        configuration = layout.gripper_configuration(z)
        _draw_parallel_jaw_gripper(ax, problem.parallel_jaw_gripper, configuration)
    if problem.arms is not None or problem.parallel_jaw_gripper is not None:
        ax.legend(loc="upper left", fontsize=7)

    for j, state in enumerate(finger_states):
        color = FINGER_COLORS[j]
        trail = np.array([layout.finger_in_world(z_prev, j) for z_prev in knot_points[: i + 1]])
        ax.plot(trail[:, 0], trail[:, 1], color=color, lw=1, alpha=0.6)
        finger_W = layout.finger_in_world(z, j)
        f_W = R @ layout.finger_force(z, j)
        is_pushing = bool(np.linalg.norm(f_W) > 1e-6)
        ax.add_patch(plt.Circle(finger_W, problem.finger_radius, color=color, fill=is_pushing, lw=2))
        if state.is_contact:
            _, _, normal = problem.face(state.face_idx)
            tangent = np.array([-normal[1], normal[0]])
            contact_W = finger_W - problem.finger_radius * (R @ normal)
            mu = problem.finger_object_friction_coeff
            _draw_friction_cone(ax, contact_W, R @ (-normal), R @ tangent, mu)
            _draw_force(ax, contact_W, f_W)

    up, right = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    for c in object_state.corners_on_table(problem.num_faces):
        corner_W = p + R @ problem.object_vertices[c]
        _draw_friction_cone(ax, corner_W, up, right, problem.table_friction_coeff)
        _draw_force(ax, corner_W, layout.table_force(z, c))
    if object_state.contact == TableContact.OVERHANG:
        edge_W = np.array([problem.table_edge_x, 0.0])
        _draw_friction_cone(ax, edge_W, up, right, problem.table_friction_coeff)
        _draw_force(ax, edge_W, layout.edge_force(z))
    for c in object_state.corners_against_wall(problem.num_faces):
        assert problem.wall is not None
        corner_W = p + R @ problem.object_vertices[c]
        _draw_friction_cone(ax, corner_W, -right, up, problem.wall.friction_coeff)
        _draw_force(ax, corner_W, layout.wall_force(z, c))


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
    if np.linalg.norm(force) > 1e-6:
        arrow = force * FORCE_ARROW_LENGTH_PER_NEWTON
        ax.arrow(point[0], point[1], arrow[0], arrow[1], color="tab:red", width=0.002, length_includes_head=True)



def _draw_parallel_jaw_gripper(
    ax: plt.Axes, gripper: ParallelJawGripper, configuration: npt.NDArray[np.float64]
) -> None:
    """Draws the jaws and the palm of the gripper as black bars, and the midpoint p_h of its jaw
    tips as a black dot, for its configuration (p_h, w) or (p_h, w, cos θ_h, sin θ_h)."""
    axis = jaw_axis(configuration)
    # a⊥, the jaw axis turned by +90°.
    normal = np.array([-axis[1], axis[0]])
    palm_center = configuration[:2] + gripper.jaw_length * normal
    palm = np.array([palm_center - gripper.palm_width / 2 * axis, palm_center + gripper.palm_width / 2 * axis])
    ax.plot(palm[:, 0], palm[:, 1], color="black", lw=3, label="palm")
    for j in range(len(JAW_SIGNS)):
        tip = jaw_tip_in_world(configuration, j)
        jaw = np.array([tip, tip + gripper.jaw_length * normal])
        ax.plot(jaw[:, 0], jaw[:, 1], color="black", lw=1.5, label="jaws" if j == 0 else None)
    ax.plot(*configuration[:2], "o", color="black", ms=4, label="midpoint of the jaw tips")

class _Layout:
    """Reads the entries of a knot point value vector, ordered as knot_point_values."""

    def __init__(self, problem: VerticalPlaneProblem) -> None:
        self.num_fingers = problem.num_fingers
        self.num_corners = problem.num_faces
        self.has_wall = problem.wall is not None
        self.has_hand = problem.hand is not None
        self.num_gripper_entries = (
            0
            if problem.parallel_jaw_gripper is None
            else problem.parallel_jaw_gripper.num_configuration_entries
        )

    def finger_in_world(self, z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
        """Returns p + R xⱼ."""
        return z[0:2] + _rotation(z[2], z[3]) @ z[4 + 2 * j : 6 + 2 * j]

    def finger_force(self, z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
        start = 4 + 2 * self.num_fingers + 2 * j
        return z[start : start + 2]

    def table_force(self, z: npt.NDArray[np.float64], c: int) -> npt.NDArray[np.float64]:
        start = 4 + 4 * self.num_fingers + 2 * c
        return z[start : start + 2]

    def edge_force(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        start = 4 + 4 * self.num_fingers + 2 * self.num_corners
        return z[start : start + 2]

    def wall_force(self, z: npt.NDArray[np.float64], c: int) -> npt.NDArray[np.float64]:
        start = 6 + 4 * self.num_fingers + 2 * self.num_corners + 2 * c
        return z[start : start + 2]

    def gripper_configuration(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Returns the gripper's configuration, the entries after the wall forces."""
        start = 6 + 4 * self.num_fingers + 2 * self.num_corners + self._num_wall_force_entries()
        return z[start : start + self.num_gripper_entries]

    def hand_pose(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Returns the hand's pose (h, cos ψ, sin ψ), the 4 entries after the gripper's
        configuration."""
        start = (
            6
            + 4 * self.num_fingers
            + 2 * self.num_corners
            + self._num_wall_force_entries()
            + self.num_gripper_entries
        )
        return z[start : start + 4]

    def hand_corners_in_world(
        self, z: npt.NDArray[np.float64], hand: Hand
    ) -> npt.NDArray[np.float64]:
        """Returns the rows h + R(ψ) q for the hand's corners q, where (h, cos ψ, sin ψ) is the
        hand's pose."""
        hand_pose = self.hand_pose(z)
        return hand_pose[:2] + hand.corners() @ _rotation(*hand_pose[2:]).T

    def arm_joints_in_world(
        self, z: npt.NDArray[np.float64], arm: TwoLinkArm, j: int
    ) -> npt.NDArray[np.float64]:
        """Returns the rows b, b + l₁ (c₁, s₁) and b + l₁ (c₁, s₁) + l₂ (c₂, s₂): the base, elbow
        and tip of finger j's arm, where (l₁, l₂) are the link lengths and (c₁, s₁, c₂, s₂) the
        cosine and sine of the angles of link 1 and link 2 from W's x axis. Without a hand, b is
        the arm's base. With a hand of pose (h, cos ψ, sin ψ), b = h + R(ψ) β, where β is the arm's
        base in the hand's frame and R(ψ) the rotation by ψ. The last
        NUM_ARM_ANGLE_VALUES · num_fingers entries of z hold the entries of each finger's arm in
        turn, of which (c₁, s₁, c₂, s₂) come first.

        Raises ValueError if z does not have these entries."""
        num_hand_entries = 4 if self.has_hand else 0
        # Each finger has 2 entries of x, 2 of f and NUM_ARM_ANGLE_VALUES of its arm.
        num_entries = (
            6
            + (4 + NUM_ARM_ANGLE_VALUES) * self.num_fingers
            + 2 * self.num_corners
            + self._num_wall_force_entries()
            + num_hand_entries
        )
        if len(z) != num_entries:
            raise ValueError(
                f"The knot point has {len(z)} entries. A knot point with arms has {num_entries}. "
                "Pass knot points with the entries of the arms."
            )
        start = len(z) - NUM_ARM_ANGLE_VALUES * (self.num_fingers - j)
        c_1, s_1, c_2, s_2 = z[start : start + 4]
        l_1, l_2 = arm.link_lengths
        base = np.array(arm.base)
        if self.has_hand:
            hand_pose = self.hand_pose(z)
            base = hand_pose[:2] + _rotation(*hand_pose[2:]) @ base
        elbow = base + l_1 * np.array([c_1, s_1])
        return np.array([base, elbow, elbow + l_2 * np.array([c_2, s_2])])

    def _num_wall_force_entries(self) -> int:
        return 2 * self.num_corners if self.has_wall else 0


def _compute_axis_limits(
    problem: VerticalPlaneProblem,
    target_pose: PlanarPose,
    trajectories: list[list[npt.NDArray[np.float64]]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Returns x and y limits that contain every object and finger position, every arm's
    joints and the hand's corners, with a margin."""
    reach = float(np.max(np.linalg.norm(problem.object_vertices, axis=1)))
    layout = _Layout(problem)
    points = np.array(
        [z[0:2] for knots in trajectories for z in knots]
        + [
            layout.finger_in_world(z, j)
            for knots in trajectories
            for z in knots
            for j in range(problem.num_fingers)
        ]
        + [
            joint
            for knots in trajectories
            for z in knots
            for j, arm in enumerate(problem.arms or ())
            for joint in layout.arm_joints_in_world(z, arm, j)
        ]
        + [
            corner
            for knots in trajectories
            for z in knots
            if problem.hand is not None
            for corner in layout.hand_corners_in_world(z, problem.hand)
        ]
        + [[target_pose.x, target_pose.y]]
    )
    lower = points.min(axis=0) - reach - 0.02
    upper = points.max(axis=0) + reach + 0.02
    lower[1] = min(lower[1], -0.05)
    if problem.wall is not None:
        upper[0] = max(upper[0], problem.wall.x + 0.05)
    return (lower[0], upper[0]), (lower[1], upper[1])


def _rotation(cos_th: float, sin_th: float) -> npt.NDArray[np.float64]:
    return np.array([[cos_th, -sin_th], [sin_th, cos_th]])
