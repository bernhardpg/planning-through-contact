"""A convex polygon on a table in a vertical plane, moved by fingers, with quasi-static force balance.

The world frame W has x horizontal and z up. The table top is at z = 0 and ends at the edge point
e = (x_e, 0), so it covers x ≤ x_e (x_e may be infinite). The object frame B has its origin at the
object's center of mass. The object has vertices c₀, …, c_{F−1} in B, counterclockwise, and face i
goes from cᵢ to cᵢ₊₁. Its pose is (p, cos θ, sin θ) with rotation R, so corner c is at p + R c,
which is linear in (p, cos θ, sin θ).

Optionally, a vertical wall at x = x_w bounds the space on the right, so every corner has x ≤ x_w.

Object states. The object touches the table in one of four ways:
- flat on face i: the corners cᵢ and cᵢ₊₁ are on the table
- pivoting on corner i: the corner cᵢ is on the table
- overhanging on face i: face i lies on the table's edge, with cᵢ on the table and cᵢ₊₁ past the
  edge, both at height 0, so the table touches the face at e
- not touching the table
and the contacts stick (the contact points keep their x) or slide in the direction ±x. A corner on
the table is at height 0 with x ≤ x_e. Every corner stays at or above height 0.

With a wall, the object also touches the wall in one of these ways:
- a face i against the wall: the corners cᵢ and cᵢ₊₁ are at x = x_w
- a corner i against the wall: the corner cᵢ is at x = x_w
- not touching the wall
and the wall contacts stick (the contact points keep their height) or slide in the direction ±z.

Table forces. Each contact gets a force λ = (λ_t, λ_n) in W with λ_n ≥ 0. Sticking,
|λ_t| ≤ μ_T λ_n. Sliding in the direction d = ±1, λ_t = −d μ_T λ_n, where μ_T is the friction
coefficient of the table. A corner against the wall gets a force λ = (λ_x, λ_z) in W with
λ_x ≤ 0. Sticking, |λ_z| ≤ −μ_w λ_x. Sliding in the direction d = ±1 along z, λ_z = d μ_w λ_x,
where μ_w is the friction coefficient of the wall.

Force balance. With F and τ the summed force and torque of the fingers on the object, in B,

    F + Rᵀ(Σ_c λ_c + Σ_c λ_w,c + λ_e + m g) = 0
    τ + Σ_c c × (Rᵀ λ_c) + Σ_c c × (Rᵀ λ_w,c) + (e − p) × λ_e = 0

where λ_c are the forces at the corners on the table, λ_w,c the forces at the corners against the
wall, λ_e the force at the edge point, and
m g = (0, −m g₀) the weight, which acts at the origin of B. The torques use that a cross product in
the plane does not change under rotation. Every product is of two of the object's variables, and F
and τ enter linearly.

Fingers. Each finger is in contact with a face or free beyond it, in B, as in multi_finger_pushing,
and only sticks. A finger at w = p + R x in W stays above the table top, w_z ≥ r, or, when its state
says it is past the edge, beyond it, w_x ≥ x_e + r. With a wall, it also stays out of the wall,
w_x ≤ x_w − r. All are bilinear in the object's pose and the
finger's position. If finger_displacement_in_world_frame, the finger's position in W is a variable w
at every knot point, with w = p + R x, and the cost penalizes the finger's displacement in W instead
of in B.

Arms. Optionally, each finger is the tip of a two-link arm, as TwoLinkArm describes. At every knot
point the arm's tip is at the finger's position in W, its elbow is at or above the table top, and
its joint angles are in their ranges. The cosines and sines of the link angles and joint angles of
consecutive segments are separate variables, so the arm's configuration can change between the
last knot point of a segment and the first knot point of the next.

Hand. Optionally, the arms' bases are fixed to a hand, a rectangle whose pose (h, cos ψ, sin ψ),
with center h in W and angle ψ, is a decision variable at every knot point. Let R(ψ) be the rotation by
ψ. The base of finger j's arm, at βⱼ in the hand's frame, is then at h + R(ψ) βⱼ in W, which is
linear in the hand's pose. Consecutive segments share the hand's pose at their shared instant. The
hand's corners stay at or above the table top, and the hand's pose at the plan's first instant is
Hand.initial_pose. The cost penalizes the change of the hand's pose between consecutive knot
points and the hand's distance from its initial pose at every later knot point. If
Hand.is_pose_fixed, the hand's pose is Hand.initial_pose at every knot point.

Parallel-jaw gripper. Optionally, the two fingers are the tips of the jaws of a parallel-jaw
gripper, with the midpoint p_h of the jaw tips in W, opening w ∈ [0, w̄] for the palm width w̄, and jaw axis a.
Jaw j's tip is at p_h + sⱼ (w/2) a, with s₀ = −1 and s₁ = 1. With a fixed jaw axis, a = e_x, the
configuration at every knot point is (p_h, w), and the tips are linear in it. With a rotating jaw
axis, a = (cos θ_h, sin θ_h) for any θ_h, the configuration is (p_h, w, cos θ_h, sin θ_h), and
the tips are quadratic in it. A jaw in contact with a face touches it with its inner side, the
half of the tip that faces the other jaw. The cost penalizes the change of p_h, of w and, with
a rotating jaw axis, of a between consecutive knot points.

A trajectory has segments of n knot points, and consecutive segments share their boundary instant.
In every segment but the last, forces act at the first n − 1 knot points, so the forces at a shared
instant are those of the later segment. In the last segment, forces act at all n knot points, so
the force balance holds at every knot point of the trajectory.
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    # Drake's type stubs leave out Binding, which Drake has at run time.
    Binding,  # pyright: ignore[reportAttributeAccessIssue]
    ClpSolver,
    IpoptSolver,
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    LinearEqualityConstraint,
    MathematicalProgramResult,
    MosekSolver,
    SemidefiniteRelaxationOptions,
    SnoptSolver,
    SolutionResult,
    SolverOptions,
)
from pydrake.symbolic import Expression, Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
)
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    add_contact_force_constraints,
    add_contact_position_constraints,
    add_free_constraints,
    polygon_face,
)

# Bound on each component of a table force, so that every vertex set is bounded.
TABLE_FORCE_COMPONENT_BOUND = 20.0
# The number of entries (c₁, s₁, c₂, s₂, cos q₁, sin q₁, cos q₂, sin q₂) that add_arm_constraints
# returns per arm and knot point.
NUM_ARM_ANGLE_VALUES = 8
_MOTION_NAMES = {0: "stick", 1: "slide+", -1: "slide-"}
# Relative tolerance of remove_dependent_linear_equalities, on ‖residual in a‖ / ‖a‖ and on
# |residual in b| / max(1, |b|).
LINEAR_DEPENDENCE_TOLERANCE = 1e-9
# Largest constraint violation of a point at which a solver may stop with success. It is SNOPT's
# default major feasibility tolerance.
FEASIBILITY_TOLERANCE = 1e-6
# Largest deviation of cos² θ + sin² θ from 1 of a fixed pose (p, cos θ, sin θ) on the unit circle.
UNIT_CIRCLE_TOLERANCE = 1e-9


class Wall(NamedTuple):
    """A vertical wall at the world x-coordinate x, and its friction coefficient with the object.
    The object and the fingers stay on the side of smaller x."""

    x: float
    friction_coeff: float


@dataclass(frozen=True)
class TwoLinkArm:
    """A two-link arm in W whose tip is the center of a finger.

    Link 1 goes from the base to the elbow and link 2 from the elbow to the tip. Let b be the base
    in W, and (c₁, s₁) and (c₂, s₂) the cosine and sine of the angles of link 1 and link 2 from W's
    x axis. Then the elbow is at b + l₁ (c₁, s₁) and the tip at b + l₁ (c₁, s₁) + l₂ (c₂, s₂). The
    joint angles are q₁, the angle of link 1 from the x axis of the hand's frame, or of W without a
    hand, and q₂, the angle from link 1 to link 2. The fields are:

    - base: the base in W, or in the hand's frame when the arm is fixed to a hand
    - link_lengths: (l₁, l₂)
    - elbow_sign: κ = ±1, the side the elbow bends to. With the base left of the tip, κ = −1 bends
      the elbow up.
    - elbow_angle_margin: ε, in radians. The arm meets κ q₂ ∈ [ε, π − ε].
    - shoulder_angle_range: (q₁⁻, q₁⁺), in radians, if given. The arm meets q₁ ∈ [q₁⁻, q₁⁺].
    """

    base: tuple[float, float]
    link_lengths: tuple[float, float]
    elbow_sign: int
    elbow_angle_margin: float = 0.0
    shoulder_angle_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.elbow_sign not in (-1, 1):
            raise ValueError(f"elbow_sign is {self.elbow_sign}. Give -1 or 1.")
        if not 0 <= self.elbow_angle_margin < np.pi / 2:
            raise ValueError(
                f"elbow_angle_margin is {self.elbow_angle_margin}. Give a value in [0, pi / 2)."
            )
        if self.shoulder_angle_range is not None and not (
            0 <= self.shoulder_angle_range[1] - self.shoulder_angle_range[0] < 2 * np.pi
        ):
            raise ValueError(
                f"shoulder_angle_range is {self.shoulder_angle_range}. Give (lower, upper) with "
                "0 <= upper - lower < 2 pi."
            )

    def elbow_angle_range(self) -> tuple[float, float]:
        """Returns the range of q₂, [ε, π − ε] for elbow_sign = 1 and [−π + ε, −ε] for −1, where
        ε is elbow_angle_margin."""
        margin = self.elbow_angle_margin
        return (margin, np.pi - margin) if self.elbow_sign == 1 else (margin - np.pi, -margin)


@dataclass(frozen=True)
class Hand:
    """A rectangle of width × height that the arms' bases are fixed to.

    The hand's pose is (h, cos ψ, sin ψ), with center h in W and angle ψ. The rectangle's corners
    are (±width/2, ±height/2) in the hand's frame. initial_pose is the hand's pose (h_x, h_z, ψ) at
    the first knot point, with PlanarPose.y as h_z. displacement_weight multiplies the squared
    change of the hand's pose between consecutive knot points. initial_pose_weight multiplies the
    squared distance of the hand's pose from initial_pose at every knot point of a segment but the
    first. If is_pose_fixed, the hand's pose is initial_pose at every knot point.
    """

    width: float
    height: float
    initial_pose: PlanarPose
    displacement_weight: float
    initial_pose_weight: float
    is_pose_fixed: bool = False

    def corners(self) -> npt.NDArray[np.float64]:
        """Returns the rectangle's corners in the hand's frame, one per row."""
        half_width, half_height = self.width / 2, self.height / 2
        return np.array(
            [
                [half_width, -half_height],
                [half_width, half_height],
                [-half_width, half_height],
                [-half_width, -half_height],
            ]
        )


@dataclass(frozen=True)
class ParallelJawGripper:
    """A parallel-jaw gripper whose two jaw tips are the problem's two fingers.

    The gripper has the midpoint p_h of its jaw tips in W, opening w and jaw axis a, a unit vector
    in W. Jaw j's tip is at p_h + sⱼ (w/2) a, with s₀ = −1 and s₁ = 1. The palm is a bar of width w̄ along a,
    centered at p_h + ℓ a⊥, where a⊥ is a turned by +90°, and jaw j goes from p_h + sⱼ (w/2) a + ℓ a⊥
    on the palm to its tip. The fields are:

    - palm_width: w̄, so that 0 ≤ w ≤ w̄
    - jaw_length: ℓ, used only to draw the jaws and the palm. No constraint keeps them out of the
      object or the table.
    - palm_displacement_weight: ρ_p, which multiplies ‖p_h′ − p_h‖² for every two consecutive
      knot points, where p_h′ is the midpoint at the later one
    - opening_change_weight: ρ_w, which multiplies (w′ − w)² for the same knot points
    - rotates: whether the jaw axis is a decision variable. If not, a = e_x and the configuration
      is (p_h, w). If so, a = (cos θ_h, sin θ_h) for any θ_h, and the configuration is
      (p_h, w, cos θ_h, sin θ_h).
    - rotation_change_weight: ρ_a, which multiplies ‖a′ − a‖² for the same knot points when
      rotates, where a′ is the jaw axis at the later one

    NOTE: The angle θ_h + π gives the same jaw tips as θ_h with the jaws swapped, and puts the palm
    on the other side of the tips. Finger j is the tip of jaw j for the whole plan and has its own
    states, so the two angles give different plans.
    """

    palm_width: float
    jaw_length: float
    palm_displacement_weight: float
    opening_change_weight: float
    rotates: bool
    rotation_change_weight: float = 0.0

    @property
    def num_configuration_entries(self) -> int:
        """Returns the number of entries of the configuration: 5 if rotates and 3 otherwise."""
        return 5 if self.rotates else 3


# The sign sⱼ of jaw j's tip p_h + sⱼ (w/2) a.
JAW_SIGNS = (-1, 1)


@dataclass(frozen=True)
class VerticalPlaneProblem:
    """A convex polygon on a table in a vertical plane, with fingers and quasi-static balance.

    Forces are in newtons, so force_scale is 1. Positions are bounded by workspace_half_width in
    each coordinate. The table ends at x = table_edge_x, which may be infinite. The cost weights
    multiply the squared terms of the cost between consecutive knot points: the object's
    displacement and change in (cos θ, sin θ), each finger's displacement, and the finger and
    table forces. A finger's displacement is in B, or, if finger_displacement_in_world_frame, in W.
    The wall, if given, bounds the space on the right.

    A finger's contact point stays at least contact_margin_from_face_ends from both ends of its
    face. Set to finger_radius, it keeps the whole finger between the two ends of the face. Unless
    allow_fingers_on_same_face, no two fingers are in contact with the same face in one segment.

    arms, if given, holds one arm per finger. Each arm's tip is its finger's center at every knot
    point. hand, if given, holds the arms' bases, which are then in the hand's frame, and needs
    arms. parallel_jaw_gripper, if given, has finger j at the tip of jaw j, and needs two fingers
    and no arms.
    """

    object_vertices: npt.NDArray[np.float64]
    mass: float
    gravity: float
    table_friction_coeff: float
    table_edge_x: float
    num_fingers: int
    finger_radius: float
    contact_margin_from_face_ends: float
    finger_object_friction_coeff: float
    workspace_half_width: float
    object_displacement_weight: float
    rotation_change_weight: float
    finger_displacement_weight: float
    force_weight: float
    table_force_weight: float
    force_scale: float = 1.0
    allow_fingers_on_same_face: bool = False
    wall: Wall | None = None
    arms: tuple[TwoLinkArm, ...] | None = None
    hand: Hand | None = None
    finger_displacement_in_world_frame: bool = False
    parallel_jaw_gripper: ParallelJawGripper | None = None

    def __post_init__(self) -> None:
        if self.arms is not None and len(self.arms) != self.num_fingers:
            raise ValueError(
                f"arms has {len(self.arms)} arms, and the problem has {self.num_fingers} "
                "fingers. Give one arm per finger."
            )
        if self.hand is not None and self.arms is None:
            raise ValueError("A problem with a hand needs arms. Give one arm per finger.")
        if self.parallel_jaw_gripper is not None and (
            self.num_fingers != len(JAW_SIGNS) or self.arms is not None
        ):
            raise ValueError(
                f"A problem with a parallel-jaw gripper has {len(JAW_SIGNS)} fingers, which are "
                f"its jaw tips, and no arms. This one has {self.num_fingers} fingers and "
                f"{'arms' if self.arms is not None else 'no arms'}. Give {len(JAW_SIGNS)} fingers "
                "and no arms."
            )

    @property
    def num_faces(self) -> int:
        return len(self.object_vertices)

    def face(
        self, i: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Returns (cᵢ, cᵢ₊₁, nᵢ), the ends and the outward unit normal of face i."""
        return polygon_face(self.object_vertices, i)

    def allows_contact_faces(self, contact_faces: Iterable[int | None]) -> bool:
        """Returns whether the fingers may be in contact with contact_faces at the same time, where
        None means a free finger: unless allow_fingers_on_same_face, no two fingers are in contact
        with the same face."""
        faces = [face for face in contact_faces if face is not None]
        return self.allow_fingers_on_same_face or len(faces) == len(set(faces))


class TableContact(Enum):
    FLAT = "flat"
    PIVOT = "pivot"
    OVERHANG = "overhang"
    NONE = "none"


class WallContact(Enum):
    FACE = "face"
    CORNER = "corner"
    NONE = "none"


class ObjectState(NamedTuple):
    """How the object touches the table: flat on face index, pivoting on corner index, overhanging
    on face index, or not at all (index unused), with the contacts sticking (sliding = 0) or sliding
    in the direction sliding = ±1 along x. It also says how the object touches the wall: with face
    wall_index, with corner wall_index, or not at all, with the contacts sticking (wall_sliding = 0)
    or sliding in the direction wall_sliding = ±1 along z."""

    contact: TableContact
    index: int
    sliding: int
    wall_contact: WallContact = WallContact.NONE
    wall_index: int = 0
    wall_sliding: int = 0

    def corners_on_table(self, num_corners: int) -> list[int]:
        """Returns the corners that rest on the table and carry a table force."""
        if self.contact == TableContact.FLAT:
            return [self.index, (self.index + 1) % num_corners]
        if self.contact in (TableContact.PIVOT, TableContact.OVERHANG):
            return [self.index]
        return []

    def corners_at_zero_height(self, num_corners: int) -> list[int]:
        """Returns the corners at height 0: those on the table, and the far corner when overhanging."""
        if self.contact == TableContact.OVERHANG:
            return [self.index, (self.index + 1) % num_corners]
        return self.corners_on_table(num_corners)

    def corners_against_wall(self, num_corners: int) -> list[int]:
        """Returns the corners at x = x_w, which carry a wall force."""
        if self.wall_contact == WallContact.FACE:
            return [self.wall_index, (self.wall_index + 1) % num_corners]
        if self.wall_contact == WallContact.CORNER:
            return [self.wall_index]
        return []

    def name(self) -> str:
        if self.contact == TableContact.NONE:
            name = "no_table_contact"
        else:
            name = f"{self.contact.value}_{self.index}_{_MOTION_NAMES[self.sliding]}"
        if self.wall_contact == WallContact.NONE:
            return name
        return (
            f"{name}_wall_{self.wall_contact.value}_{self.wall_index}_"
            f"{_MOTION_NAMES[self.wall_sliding]}"
        )


class ObjectSegmentVariables(NamedTuple):
    """The variables of the object, and of the hand or the parallel-jaw gripper when the problem has
    one, at the n knot points of a segment.

    - poses has rows (p, cos θ, sin θ).
    - table_forces[k, c] is the force of the table on corner c at knot point k. It is a decision
      variable when forces act at k and corner c rests on the table at k, and 0 otherwise.
    - edge_forces[k] is the force at the table's edge point. It is 0 when the object does not
      overhang the table's edge or no forces act at k.
    - wall_forces[k, c] is the force of the wall on corner c. It is 0 when the corner is not against
      the wall or no forces act at k, and has no entries without a wall.
    - finger_forces and finger_torques hold F and τ, or 0 when no forces act at k.
    - hand_poses[k] is the hand's pose (h, cos ψ, sin ψ), with center h in W and angle ψ.
      hand_poses has no columns without a hand.
    - gripper_configurations[k] is the parallel-jaw gripper's configuration, (p_h, w) with a fixed
      jaw axis and (p_h, w, cos θ_h, sin θ_h) with a rotating one, where p_h is the midpoint of the
      jaw tips in W, w the opening and θ_h the angle of the jaw axis. gripper_configurations has no columns
      without a gripper.

    A force that does not act is the number 0, and a force that acts holds decision variables. The
    methods below read which forces act from this.
    """

    poses: npt.NDArray[np.object_]
    table_forces: npt.NDArray[np.object_]
    edge_forces: npt.NDArray[np.object_]
    wall_forces: npt.NDArray[np.object_]
    finger_forces: npt.NDArray[np.object_]
    finger_torques: npt.NDArray[np.object_]
    hand_poses: npt.NDArray[np.object_]
    gripper_configurations: npt.NDArray[np.object_]

    def hand_pose(self, k: int) -> npt.NDArray[np.object_] | None:
        """Returns the hand's pose at knot point k, or None without a hand."""
        return self.hand_poses[k] if self.hand_poses.shape[1] else None

    def gripper_configuration(self, k: int) -> npt.NDArray[np.object_] | None:
        """Returns the gripper's configuration at knot point k, or None without a gripper."""
        return self.gripper_configurations[k] if self.gripper_configurations.shape[1] else None

    # TODO: share knot_points_with_forces and corners_with_table_forces with the
    # ObjectSegmentVariables of spatial_manipulation.
    @property
    def knot_points_with_forces(self) -> range:
        """Returns the knot points at which forces act: all n if F at the last knot point is a
        decision variable, and the first n − 1 otherwise."""
        n = len(self.poses)
        return range(n if isinstance(self.finger_forces[-1][0], Variable) else n - 1)

    def corners_with_table_forces(self, k: int) -> list[int]:
        """Returns the corners with a table force at knot point k."""
        return [c for c, force in enumerate(self.table_forces[k]) if isinstance(force[0], Variable)]


def all_object_states(problem: VerticalPlaneProblem, allow_sliding: bool) -> list[ObjectState]:
    """Returns flat on every face, pivoting on every corner, not touching the table, and, when the
    table has a finite edge, overhanging it on every face.

    Pivoting sticks. Flat and overhanging stick, and also slide both ways if allow_sliding.

    With a wall, each of these table states also comes with each face and each corner against the
    wall, with these slidings:

    - Not touching the table, the wall contact sticks and, if allow_sliding, slides both ways.
    - Pivoting on corner i with corner w against the wall, both contacts stick. If allow_sliding
      and w ≠ i, both also slide with the same sign, so corner i moves right on the table exactly
      when corner w moves up the wall.
    - Flat or overhanging, or pivoting with a face against the wall, both contacts stick.

    Pivoting on corner i with corner w against the wall is left out when no angle of the object
    makes corner i a lowest corner and corner w a rightmost corner, since then no pose has both
    contacts.

    Flat or overhanging, or pivoting with a face against the wall, the pose is fixed: the face on the table or against the wall
    fixes θ, and then the two contacts fix p. So the contacts cannot move, and a sliding variant
    would only have smaller friction cones than the sticking one. Pivoting with a corner against
    the wall, when one contact sticks, the other corner turns on a circle about it, which meets the
    table top or the wall at isolated points. So again the contacts cannot move.

    Pivoting on corner i with corner w against the wall, the contacts cannot slide in opposite
    directions:

    - When w = i, the corner is at x = x_w and at height 0 at every knot point, so it does not
      move.
    - When w ≠ i, let d be the vector from corner i to corner w in the world frame, with length
      L > 0. Then d_x ≥ 0, because no corner is beyond the wall, and d_z ≥ 0, because no corner is
      below the table. So d = L (cos φ, sin φ) for some φ ∈ [0, π/2]. Corner i is at
      x = x_w − L cos φ and corner w at height L sin φ. Both increase strictly with φ, so corner i
      moves right on the table exactly when corner w moves up the wall.

    So with opposite slidings the contact points stay in place at every knot point. The contact
    forces then lie on the edges of the friction cones, inside the sticking cones, and the state
    with both contacts sticking holds the same poses and forces.
    """
    sliding_contacts = [TableContact.FLAT]
    if np.isfinite(problem.table_edge_x):
        sliding_contacts.append(TableContact.OVERHANG)
    table_states = (
        [
            ObjectState(contact, index, sliding)
            for contact in sliding_contacts
            for index in range(problem.num_faces)
            for sliding in _sliding_directions(allow_sliding)
        ]
        + [ObjectState(TableContact.PIVOT, index, 0) for index in range(problem.num_faces)]
        + [ObjectState(TableContact.NONE, 0, 0)]
    )
    if problem.wall is None:
        return table_states
    wall_contacts = [
        (contact, index)
        for contact in (WallContact.FACE, WallContact.CORNER)
        for index in range(problem.num_faces)
    ]
    not_touching_table = [
        ObjectState(TableContact.NONE, 0, 0, contact, index, wall_sliding)
        for contact, index in wall_contacts
        for wall_sliding in _sliding_directions(allow_sliding)
    ]
    sticking = [
        ObjectState(contact, index, 0, wall_contact, wall_index)
        for contact in [*sliding_contacts, TableContact.PIVOT]
        for index in range(problem.num_faces)
        for wall_contact, wall_index in wall_contacts
        if contact != TableContact.PIVOT
        or wall_contact != WallContact.CORNER
        or _has_pose_with_corner_on_table_and_corner_against_wall(problem, index, wall_index)
    ]
    pivoting_and_sliding = [
        ObjectState(TableContact.PIVOT, index, sliding, WallContact.CORNER, wall_index, sliding)
        for index in range(problem.num_faces)
        for wall_index in range(problem.num_faces)
        for sliding in _sliding_directions(allow_sliding)
        if sliding != 0
        and wall_index != index
        and _has_pose_with_corner_on_table_and_corner_against_wall(problem, index, wall_index)
    ]
    return table_states + not_touching_table + sticking + pivoting_and_sliding


def _has_pose_with_corner_on_table_and_corner_against_wall(
    problem: VerticalPlaneProblem, i: int, w: int
) -> bool:
    """Returns whether some angle θ of the object makes corner i a lowest corner and corner w a
    rightmost corner.

    Such a θ exists when a pose has corner i at height 0 and corner w at x = x_w, where x_w is the
    x of the wall, with the other corners at height ≥ 0 and x ≤ x_w. Conversely, given such a θ,
    one position p puts corner i at height 0 and corner w at x = x_w. That pose may still break
    the workspace bound on p or the table's edge, which this function does not check.

    Corner i is lowest when the direction down, in the object's frame B, is in the normal cone of
    corner i. Corner w is rightmost when the direction right is in the normal cone of corner w.
    The direction right is the direction down turned by +90°. So such a θ exists exactly when the
    normal cone of corner i meets the normal cone of corner w turned by −90°.
    """
    start_i, length_i = _compute_normal_cone(problem, i)
    start_w, length_w = _compute_normal_cone(problem, w)
    start_w -= np.pi / 2
    # Absorbs the rounding of arctan2 when the two cones share only an edge.
    tolerance = 1e-9
    return bool(
        np.mod(start_w - start_i, 2 * np.pi) <= length_i + tolerance
        or np.mod(start_i - start_w, 2 * np.pi) <= length_w + tolerance
    )


def _compute_normal_cone(problem: VerticalPlaneProblem, corner: int) -> tuple[float, float]:
    """Returns (start, length): start is the angle in B, from B's x axis, of the outward normal of face
    corner − 1, and length ∈ [0, 2π) the angle counterclockwise from that normal to the outward normal
    of face corner. The normal cone of the corner holds the directions at angles in [start, start + length]."""
    _, _, normal_before = problem.face((corner - 1) % problem.num_faces)
    _, _, normal_after = problem.face(corner)
    start = np.arctan2(normal_before[1], normal_before[0])
    end = np.arctan2(normal_after[1], normal_after[0])
    return float(start), float(np.mod(end - start, 2 * np.pi))


def _sliding_directions(allow_sliding: bool) -> tuple[int, ...]:
    return (0, 1, -1) if allow_sliding else (0,)


def object_next_states(
    problem: VerticalPlaneProblem, state: ObjectState, allow_sliding: bool
) -> list[ObjectState]:
    """Returns the states of all_object_states that can follow state.

    - Flat on face i goes to flat on face i, pivoting on either corner of face i, not touching the
      table, and overhanging on face i.
    - Pivoting on corner i goes to pivoting on corner i and flat on either face of corner i.
    - Not touching the table goes to itself and to flat on any face.
    - Overhanging on face i goes to overhanging on face i, flat on face i, and not touching the
      table.

    With a wall, either the table contact changes in this way and the wall contact stays, or the
    wall contact changes in this way and the table contact stays:

    - A face i against the wall goes to face i, either corner of face i, and no wall contact.
    - A corner i against the wall goes to corner i, either face of corner i, and no wall contact.
    - No wall contact goes to itself and to any face or corner against the wall.

    Each next state comes with every sliding that all_object_states holds for it.
    """
    num_corners = problem.num_faces
    i = state.index
    if state.contact == TableContact.FLAT:
        contacts = [
            (TableContact.FLAT, i),
            (TableContact.PIVOT, i),
            (TableContact.PIVOT, (i + 1) % num_corners),
            (TableContact.NONE, 0),
            (TableContact.OVERHANG, i),
        ]
    elif state.contact == TableContact.PIVOT:
        contacts = [
            (TableContact.PIVOT, i),
            (TableContact.FLAT, i),
            (TableContact.FLAT, (i - 1) % num_corners),
        ]
    elif state.contact == TableContact.NONE:
        contacts = [(TableContact.NONE, 0)] + [
            (TableContact.FLAT, face) for face in range(problem.num_faces)
        ]
    else:
        contacts = [
            (TableContact.OVERHANG, i),
            (TableContact.FLAT, i),
            (TableContact.NONE, 0),
        ]
    w = state.wall_index
    if state.wall_contact == WallContact.FACE:
        wall_contacts = [
            (WallContact.FACE, w),
            (WallContact.CORNER, w),
            (WallContact.CORNER, (w + 1) % num_corners),
            (WallContact.NONE, 0),
        ]
    elif state.wall_contact == WallContact.CORNER:
        wall_contacts = [
            (WallContact.CORNER, w),
            (WallContact.FACE, w),
            (WallContact.FACE, (w - 1) % num_corners),
            (WallContact.NONE, 0),
        ]
    else:
        wall_contacts = [(WallContact.NONE, 0)] + [
            (contact, index)
            for contact in (WallContact.FACE, WallContact.CORNER)
            for index in range(num_corners)
        ]
    contact_pairs = [(table, (state.wall_contact, w)) for table in contacts] + [
        ((state.contact, i), wall) for wall in wall_contacts
    ]
    states = set(all_object_states(problem, allow_sliding))
    return [
        next_state
        # dict.fromkeys drops the repeated pairs and keeps the order of the rest.
        for (contact, index), (wall_contact, wall_index) in dict.fromkeys(contact_pairs)
        for sliding in (0, 1, -1)
        for wall_sliding in (0, 1, -1)
        if (
            next_state := ObjectState(
                contact, index, sliding, wall_contact, wall_index, wall_sliding
            )
        )
        in states
    ]


def add_object_segment_variables(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    corners_on_table_at_last_knot_point: list[int] | None,
) -> ObjectSegmentVariables:
    """Returns new variables for the object over a segment of n knot points, with F and τ, the
    hand's poses when the problem has a hand, and the parallel-jaw gripper's configurations when it
    has a gripper.

    Forces act at the first n − 1 knot points, with table forces at the state's corners_on_table.
    If corners_on_table_at_last_knot_point is given, forces also act at the last knot point, with
    table forces at those corners.
    """
    with_forces_at_last_knot_point = corners_on_table_at_last_knot_point is not None
    num_knot_points_with_forces = n if with_forces_at_last_knot_point else n - 1
    table_forces = np.zeros((n, problem.num_faces, 2), dtype=object)
    edge_forces = np.zeros((n, 2), dtype=object)
    num_wall_corners = 0 if problem.wall is None else problem.num_faces
    wall_forces = np.zeros((n, num_wall_corners, 2), dtype=object)
    for k in range(num_knot_points_with_forces):
        on_table = (
            corners_on_table_at_last_knot_point
            if k == n - 1 and corners_on_table_at_last_knot_point is not None
            else state.corners_on_table(problem.num_faces)
        )
        for c in on_table:
            table_forces[k, c] = prog.NewContinuousVariables(2, f"lambda_{k}_{c}")
        if state.contact == TableContact.OVERHANG:
            edge_forces[k] = prog.NewContinuousVariables(2, f"lambda_edge_{k}")
        for c in state.corners_against_wall(problem.num_faces):
            wall_forces[k, c] = prog.NewContinuousVariables(2, f"lambda_wall_{k}_{c}")
    return ObjectSegmentVariables(
        poses=prog.NewContinuousVariables(n, 4, "pose"),
        table_forces=table_forces,
        edge_forces=edge_forces,
        wall_forces=wall_forces,
        finger_forces=np.vstack(
            [
                prog.NewContinuousVariables(num_knot_points_with_forces, 2, "F"),
                np.zeros((n - num_knot_points_with_forces, 2)),
            ]
        ),
        finger_torques=np.concatenate(
            [
                prog.NewContinuousVariables(num_knot_points_with_forces, "tau"),
                np.zeros(n - num_knot_points_with_forces),
            ]
        ),
        hand_poses=(
            np.zeros((n, 0), dtype=object)
            if problem.hand is None
            else np.asarray(prog.NewContinuousVariables(n, 4, "hand"), dtype=object)
        ),
        gripper_configurations=(
            np.zeros((n, 0), dtype=object)
            if problem.parallel_jaw_gripper is None
            else np.asarray(
                prog.NewContinuousVariables(
                    n, problem.parallel_jaw_gripper.num_configuration_entries, "gripper"
                ),
                dtype=object,
            )
        ),
    )


def add_object_segment_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: ObjectState,
    variables: ObjectSegmentVariables,
    omit_redundant_equalities: bool = False,
) -> None:
    """Adds the object's constraints and cost of the state, with F and τ as given in variables.
    Unless omit_redundant_equalities, every pose has cos² θ + sin² θ = 1 and, with a hand, every
    hand pose has cos² ψ + sin² ψ = 1.

    - The force balance holds at each knot point k of variables.knot_points_with_forces, with table
      forces at the corners that variables.corners_with_table_forces(k) returns.
    - A corner with a table force that is not in the state's corners_on_table has the friction
      cone of a sticking contact.
    - With a hand, it also adds the hand's constraints and costs at every knot point, as
      _add_hand_constraints_and_cost states them.
    - With a parallel-jaw gripper, it also adds the gripper's constraints and costs, as
      _add_gripper_constraints_and_cost states them.
    """
    num_corners = problem.num_faces
    on_table = state.corners_on_table(num_corners)
    against_wall = state.corners_against_wall(num_corners)
    has_edge_contact = state.contact == TableContact.OVERHANG
    bound = problem.workspace_half_width
    mu = problem.table_friction_coeff
    edge = np.array([problem.table_edge_x, 0.0])
    weight = np.array([0.0, -problem.mass * problem.gravity])
    for k, pose in enumerate(variables.poses):
        p, cos_th, sin_th = pose[:2], pose[2], pose[3]
        if not omit_redundant_equalities:
            prog.AddConstraint(cos_th**2 + sin_th**2 == 1)
        prog.AddBoundingBoxConstraint(-1, 1, pose[2:])
        prog.AddBoundingBoxConstraint(-bound, bound, p)
        add_object_pose_constraints(prog, problem, state, pose)
        if k not in variables.knot_points_with_forces:
            continue
        R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
        with_table_force = variables.corners_with_table_forces(k)
        total_table_force = (
            sum(variables.table_forces[k, c] for c in with_table_force) + variables.edge_forces[k]
        )
        total_wall_force = sum(variables.wall_forces[k, c] for c in against_wall)
        balance = variables.finger_forces[k] + R.T @ (total_table_force + total_wall_force + weight)
        for row in balance:
            prog.AddConstraint(row == 0)
        table_torque = 0
        corner_forces = [variables.table_forces[k, c] for c in with_table_force] + [
            variables.wall_forces[k, c] for c in against_wall
        ]
        for c, force in zip(with_table_force + against_wall, corner_forces):
            force_B = R.T @ force
            corner = problem.object_vertices[c]
            table_torque = table_torque + corner[0] * force_B[1] - corner[1] * force_B[0]
        if has_edge_contact:
            lever = edge - p
            edge_force = variables.edge_forces[k]
            table_torque = table_torque + lever[0] * edge_force[1] - lever[1] * edge_force[0]
            _add_table_force_constraints(prog, mu, state.sliding, edge_force)
        prog.AddConstraint(variables.finger_torques[k] + table_torque == 0)
        for c in with_table_force:
            sliding = state.sliding if c in on_table else 0
            _add_table_force_constraints(prog, mu, sliding, variables.table_forces[k, c])
        for c in against_wall:
            assert problem.wall is not None
            _add_wall_force_constraints(
                prog, problem.wall.friction_coeff, state.wall_sliding, variables.wall_forces[k, c]
            )

    for pose, next_pose in zip(variables.poses[:-1], variables.poses[1:]):
        for c in on_table:
            corner = problem.object_vertices[c]
            change = point_in_world(next_pose, corner)[0] - point_in_world(pose, corner)[0]
            if state.sliding == 0:
                prog.AddLinearEqualityConstraint(change == 0)
            else:
                prog.AddLinearConstraint(state.sliding * change >= 0)
        for c in against_wall:
            corner = problem.object_vertices[c]
            change = point_in_world(next_pose, corner)[1] - point_in_world(pose, corner)[1]
            if state.wall_sliding == 0:
                prog.AddLinearEqualityConstraint(change == 0)
            else:
                prog.AddLinearConstraint(state.wall_sliding * change >= 0)
        displacement = next_pose[:2] - pose[:2]
        rotation_change = next_pose[2:] - pose[2:]
        prog.AddQuadraticCost(
            problem.object_displacement_weight * (displacement @ displacement)
            + problem.rotation_change_weight * (rotation_change @ rotation_change),
            is_convex=True,
        )
    table_forces = [
        f
        for k in variables.knot_points_with_forces
        for force in [
            *(variables.table_forces[k, c] for c in variables.corners_with_table_forces(k)),
            variables.edge_forces[k],
            *(variables.wall_forces[k, c] for c in against_wall),
        ]
        for f in force
        if isinstance(f, Variable)
    ]
    if table_forces:
        table_forces = np.array(table_forces)
        prog.AddQuadraticCost(
            problem.table_force_weight * (table_forces @ table_forces), is_convex=True
        )
    if problem.hand is not None:
        _add_hand_constraints_and_cost(
            prog, problem, problem.hand, variables.hand_poses,
            with_unit_circle_constraints=not omit_redundant_equalities,
        )
    if problem.parallel_jaw_gripper is not None:
        _add_gripper_constraints_and_cost(
            prog,
            problem,
            problem.parallel_jaw_gripper,
            variables.gripper_configurations,
            with_unit_circle_constraints=not omit_redundant_equalities,
        )


def _add_hand_constraints_and_cost(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    hand: Hand,
    hand_poses: npt.NDArray[np.object_],
    with_unit_circle_constraints: bool,
) -> None:
    """Adds the hand's constraints and costs for a segment with the hand's poses (h, cos ψ, sin ψ)
    at the knot points k = 0, …, n − 1. Here h is the hand's center in W, ψ its angle, R(ψ) the
    rotation by ψ, b_W the workspace's half width and (h₀, cos ψ₀, sin ψ₀) the hand's
    initial_pose.

    At every knot point it adds

        cos² ψ + sin² ψ = 1                         if with_unit_circle_constraints
        (h + R(ψ) c)_z ≥ 0                          for every corner c of the hand
        −b_W ≤ h ≤ b_W,  −1 ≤ cos ψ, sin ψ ≤ 1
        (h, cos ψ, sin ψ) = (h₀, cos ψ₀, sin ψ₀)    if hand.is_pose_fixed

    The costs are:

    - ρ_h (‖h′ − h‖² + ‖(cos ψ′, sin ψ′) − (cos ψ, sin ψ)‖²) for every two consecutive knot
      points, where (h′, cos ψ′, sin ψ′) is the pose at the later knot point and ρ_h is the hand's
      displacement_weight.
    - σ_h (‖h − h₀‖² + ‖(cos ψ, sin ψ) − (cos ψ₀, sin ψ₀)‖²) for every knot point k = 1, …, n − 1,
      where σ_h is the hand's initial_pose_weight.

    With hand.is_pose_fixed, both costs are 0.
    """
    bound = problem.workspace_half_width
    initial_pose = pose_values(hand.initial_pose)
    for hand_pose in hand_poses:
        if with_unit_circle_constraints:
            prog.AddConstraint(hand_pose[2] ** 2 + hand_pose[3] ** 2 == 1)
        prog.AddBoundingBoxConstraint(-1, 1, hand_pose[2:])
        prog.AddBoundingBoxConstraint(-bound, bound, hand_pose[:2])
        for corner in hand.corners():
            prog.AddLinearConstraint(point_in_world(hand_pose, corner)[1] >= 0)
        if hand.is_pose_fixed:
            for entry, value in zip(hand_pose, initial_pose):
                prog.AddLinearEqualityConstraint(entry == value)
    for hand_pose, next_hand_pose in zip(hand_poses[:-1], hand_poses[1:]):
        change = next_hand_pose - hand_pose
        prog.AddQuadraticCost(hand.displacement_weight * (change @ change), is_convex=True)
    for hand_pose in hand_poses[1:]:
        offset = hand_pose - initial_pose
        prog.AddQuadraticCost(hand.initial_pose_weight * (offset @ offset), is_convex=True)


def _add_gripper_constraints_and_cost(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    gripper: ParallelJawGripper,
    configurations: npt.NDArray[np.object_],
    with_unit_circle_constraints: bool,
) -> None:
    """Adds the parallel-jaw gripper's constraints and costs for a segment with the configurations
    at the knot points k = 0, …, n − 1, (p_h, w) with a fixed jaw axis and (p_h, w, cos θ_h,
    sin θ_h) with a rotating one. Here p_h is the midpoint of the jaw tips in W, w the opening and θ_h the
    angle of the jaw axis a = (cos θ_h, sin θ_h). At every knot point it adds

        0 ≤ w ≤ w̄
        −b_W ≤ p_h ≤ b_W

    and, with a rotating jaw axis,

        cos² θ_h + sin² θ_h = 1             if with_unit_circle_constraints
        −1 ≤ cos θ_h ≤ 1,  −1 ≤ sin θ_h ≤ 1

    where w̄ is the gripper's palm_width and b_W the workspace's half width. The cost is
    ρ_p ‖p_h′ − p_h‖² + ρ_w (w′ − w)² for every two consecutive knot points, plus ρ_a ‖a′ − a‖² with
    a rotating jaw axis, where (p_h′, w′) and a′ are at the later knot point, ρ_p is the
    palm_displacement_weight, ρ_w the opening_change_weight and ρ_a the rotation_change_weight.
    """
    bound = problem.workspace_half_width
    for configuration in configurations:
        prog.AddBoundingBoxConstraint(-bound, bound, configuration[:2])
        prog.AddBoundingBoxConstraint(0.0, gripper.palm_width, configuration[2])
        if gripper.rotates:
            if with_unit_circle_constraints:
                prog.AddConstraint(configuration[3] ** 2 + configuration[4] ** 2 == 1)
            prog.AddBoundingBoxConstraint(-1.0, 1.0, configuration[3:5])
    for configuration, next_configuration in zip(configurations[:-1], configurations[1:]):
        palm_step = next_configuration[:2] - configuration[:2]
        opening_step = next_configuration[2] - configuration[2]
        cost = (
            gripper.palm_displacement_weight * (palm_step @ palm_step)
            + gripper.opening_change_weight * opening_step**2
        )
        if gripper.rotates:
            axis_step = next_configuration[3:] - configuration[3:]
            cost = cost + gripper.rotation_change_weight * (axis_step @ axis_step)
        prog.AddQuadraticCost(cost, is_convex=True)


def jaw_axis(configuration: npt.NDArray) -> npt.NDArray:
    """Returns the jaw axis a of the parallel-jaw gripper's configuration: e_x for (p_h, w), with a
    fixed jaw axis, and (cos θ_h, sin θ_h) for (p_h, w, cos θ_h, sin θ_h), with a rotating one."""
    return np.array([1.0, 0.0]) if len(configuration) == 3 else configuration[3:5]


def jaw_tip_in_world(configuration: npt.NDArray, j: int) -> npt.NDArray:
    """Returns p_h + sⱼ (w/2) a, the tip of jaw j for the parallel-jaw gripper's configuration,
    where p_h is the midpoint of the jaw tips, w the opening, a the jaw axis of jaw_axis and
    sⱼ = JAW_SIGNS[j]."""
    if len(configuration) == 3:
        return configuration[:2] + np.array([JAW_SIGNS[j] * configuration[2] / 2, 0.0])
    return configuration[:2] + (JAW_SIGNS[j] * configuration[2] / 2) * jaw_axis(configuration)


def add_jaw_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    j: int,
    finger_state: FingerState,
    pose: npt.NDArray[np.object_],
    finger_W: npt.NDArray[np.object_],
    configuration: npt.NDArray[np.object_],
) -> None:
    """Adds the constraints that put finger j at the tip of jaw j of the parallel-jaw gripper at
    one knot point, and, when the finger is in contact with face i, that the face touches the jaw's
    inner side.

    Let p_h be the midpoint of the gripper's jaw tips in W, w its opening and a its jaw axis, e_x for the
    configuration (p_h, w) and (cos θ_h, sin θ_h) for (p_h, w, cos θ_h, sin θ_h). Let
    (p, cos θ, sin θ) be the object's pose with rotation R, and let finger_W be the finger's
    position in W, p + R x for its position x in the object's frame. The constraints are

        finger_W = p_h + sⱼ (w/2) a
        sⱼ aᵀ R nᵢ ≥ 0                      when the finger is in contact with face i

    where sⱼ = JAW_SIGNS[j] and nᵢ is face i's outward normal in the object's frame. With a = e_x,
    the first is linear in (p_h, w), and the second, sⱼ (R nᵢ)_x ≥ 0, is linear in (cos θ, sin θ).
    With a rotating jaw axis, the first has the products w cos θ_h and w sin θ_h, and the second
    is bilinear in (cos θ_h, sin θ_h) and (cos θ, sin θ). With finger_W = p + R x, the first is
    also bilinear in the pose and x. The contact point is finger_W − r R nᵢ, for the finger's
    radius r, so the second says that the contact point lies on the half of the tip that faces the
    other jaw.
    """
    tip = jaw_tip_in_world(configuration, j)
    for row in range(2):
        prog.AddConstraint(finger_W[row] - tip[row] == 0)
    if not finger_state.is_contact:
        return
    _, _, normal = problem.face(finger_state.face_idx)
    if len(configuration) == 3:
        normal_x_W = pose[2] * normal[0] - pose[3] * normal[1]
        prog.AddLinearConstraint(JAW_SIGNS[j] * normal_x_W >= 0)
        return
    normal_W = np.array(
        [
            pose[2] * normal[0] - pose[3] * normal[1],
            pose[3] * normal[0] + pose[2] * normal[1],
        ]
    )
    prog.AddConstraint(JAW_SIGNS[j] * (jaw_axis(configuration) @ normal_W) >= 0)


# Distance in metres within which corners_on_table_at_pose counts a corner as on the table.
CORNER_ON_TABLE_TOLERANCE = 1e-9


def corners_on_table_at_pose(
    problem: VerticalPlaneProblem, pose_values: npt.NDArray[np.float64]
) -> list[int]:
    """Returns the corners within CORNER_ON_TABLE_TOLERANCE of height 0 and at
    x ≤ x_e + CORNER_ON_TABLE_TOLERANCE, at the pose pose_values = (p, cos θ, sin θ), where p is the
    object's position, θ its angle and x_e the x of the table's edge."""
    corners_W = [point_in_world(pose_values, corner) for corner in problem.object_vertices]
    return [
        c
        for c, corner_W in enumerate(corners_W)
        if abs(corner_W[1]) <= CORNER_ON_TABLE_TOLERANCE
        and corner_W[0] <= problem.table_edge_x + CORNER_ON_TABLE_TOLERANCE
    ]


def add_object_pose_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: ObjectState,
    pose: npt.NDArray[np.object_],
) -> None:
    """Adds the state's linear constraints on one pose:

    - the corners of corners_at_zero_height at height 0, and the other corners at height ≥ 0
    - the corners of corners_on_table at x ≤ x_e, where x_e is the x of the table's edge
    - when overhanging on face i, corner i + 1 at x ≥ x_e
    - with a wall at x = x_w, the corners of corners_against_wall at x = x_w, and the other corners
      at x ≤ x_w
    """
    num_corners = problem.num_faces
    on_table = state.corners_on_table(num_corners)
    at_zero_height = state.corners_at_zero_height(num_corners)
    against_wall = state.corners_against_wall(num_corners)
    for c, corner in enumerate(problem.object_vertices):
        corner_W = point_in_world(pose, corner)
        if c in at_zero_height:
            prog.AddLinearEqualityConstraint(corner_W[1] == 0)
        else:
            prog.AddLinearConstraint(corner_W[1] >= 0)
        if c in on_table and np.isfinite(problem.table_edge_x):
            prog.AddLinearConstraint(corner_W[0] <= problem.table_edge_x)
        if c in against_wall:
            assert problem.wall is not None
            prog.AddLinearEqualityConstraint(corner_W[0] == problem.wall.x)
        elif problem.wall is not None:
            prog.AddLinearConstraint(corner_W[0] <= problem.wall.x)
    if state.contact == TableContact.OVERHANG:
        far_corner = point_in_world(pose, problem.object_vertices[(state.index + 1) % num_corners])
        prog.AddLinearConstraint(far_corner[0] >= problem.table_edge_x)


def add_orientation_of_face_on_table(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    face: int,
    poses: Iterable[npt.NDArray[np.object_]],
) -> None:
    """Adds cos θ = −n_z and sin θ = −n_x for each pose (x, z, cos θ, sin θ) in poses, where θ is
    the object's angle and n = (n_x, n_z) the outward normal of the face in the object's frame B.

    With these values, R(θ) is the one rotation from B to the world frame W with R n = (0, −1).
    Every pose of a convex object with both corners of the face at height 0 and the other corners
    at or above height 0 has this rotation. The two corners fix the face's direction in W up to its
    sign. The object lies on the inner side of the face, so the face's inner side points up. That
    fixes the sign.

    NOTE: The semidefinite relaxation of the constraints that both corners are at height 0 and
    cos² θ + sin² θ = 1 does not imply this constraint. The height constraints put (cos θ, sin θ) on
    the ray from the origin through (−n_z, −n_x). The relaxation imposes cos² θ + sin² θ = 1 only on
    the second moments. So the first moments, the relaxation's values of cos θ and sin θ, can lie
    inside the unit disk.
    """
    _, _, normal = problem.face(face)
    for pose in poses:
        prog.AddLinearEqualityConstraint(np.eye(2), -np.array([normal[1], normal[0]]), pose[2:])


def add_orientation_of_face_against_wall(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    face: int,
    poses: Iterable[npt.NDArray[np.object_]],
) -> None:
    """Adds cos θ = n_x and sin θ = −n_z for each pose (x, z, cos θ, sin θ) in poses, where θ is
    the object's angle and n = (n_x, n_z) the outward normal of the face in the object's frame B.

    With these values, R(θ) is the one rotation from B to the world frame W with R n = (1, 0).
    Every pose of a convex object with both corners of the face at x = x_w and the other corners at
    x ≤ x_w has this rotation, by the argument of add_orientation_of_face_on_table with the wall in
    place of the table.
    """
    _, _, normal = problem.face(face)
    for pose in poses:
        prog.AddLinearEqualityConstraint(np.eye(2), np.array([normal[0], -normal[1]]), pose[2:])


def add_orientation_of_faces_in_contact(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: ObjectState,
    poses: Iterable[npt.NDArray[np.object_]],
) -> None:
    """Adds, for each pose in poses, add_orientation_of_face_on_table for face i when the state is
    flat or overhanging on face i, and add_orientation_of_face_against_wall for face i when face i
    is against the wall."""
    poses = list(poses)
    if state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        add_orientation_of_face_on_table(prog, problem, state.index, poses)
    if state.wall_contact == WallContact.FACE:
        add_orientation_of_face_against_wall(prog, problem, state.wall_index, poses)


class SolverRun(NamedTuple):
    """One solver's name, verdict, cost and wall time on a program."""

    solver: str
    success: bool
    cost: float
    wall_time: float


class RoundingSolution(NamedTuple):
    """The rounded plan's verdict, the summed wall time of the solves of the rounding, and the knot
    points ordered as in knot_point_values.

    - cost: the problem's cost of the plan, without the costs that RoundingOptions add
    - rounding_options_cost: the value of the costs that RoundingOptions add, so that the solver's
      objective is cost + rounding_options_cost
    - solver: the name of the solver whose solution is the plan
    - solver_runs: the run of every solver that solved the rounding program, the plan's among them
    """

    cost: float
    success: bool
    wall_time: float
    knot_points: list[npt.NDArray[np.float64]]
    rounding_options_cost: float = 0.0
    solver: str = "SNOPT"
    solver_runs: tuple[SolverRun, ...] = ()


def solve_with_snopt_and_ipopt(
    prog: MathematicalProgram, guess: npt.NDArray[np.float64], with_ipopt: bool
) -> tuple[MathematicalProgramResult, tuple[SolverRun, ...]]:
    """Solves prog with SNOPT from guess and, if with_ipopt and _has_feasible_linear_constraints,
    with Ipopt from the same guess. Returns the result of lowest cost among the solves that report
    success, or SNOPT's when none does, and the run of every solve.

    Ipopt stops with success only at a point that violates no constraint by more than
    FEASIBILITY_TOLERANCE, as SNOPT does with its default options.
    """
    solvers: list[SnoptSolver | IpoptSolver] = [SnoptSolver()]
    if with_ipopt and _has_feasible_linear_constraints(prog):
        solvers.append(IpoptSolver())
    options = SolverOptions()
    options.SetOption(IpoptSolver.id(), "constr_viol_tol", FEASIBILITY_TOLERANCE)
    options.SetOption(IpoptSolver.id(), "acceptable_constr_viol_tol", FEASIBILITY_TOLERANCE)
    results, runs = [], []
    for solver in solvers:
        start = time.time()
        result = solver.Solve(prog, guess, options)  # pyright: ignore[reportArgumentType]
        runs.append(
            SolverRun(
                solver.solver_id().name(),
                result.is_success(),
                result.get_optimal_cost(),
                time.time() - start,
            )
        )
        results.append(result)
    successful = [i for i, run in enumerate(runs) if run.success]
    best = min(successful, key=lambda i: runs[i].cost) if successful else 0
    return results[best], tuple(runs)


def _has_feasible_linear_constraints(prog: MathematicalProgram) -> bool:
    """Returns False if CLP finds that no point meets every linear constraint, linear equality
    constraint and bound of prog, and True otherwise, also when CLP stops without deciding."""
    linear_program = MathematicalProgram()
    linear_program.AddDecisionVariables(prog.decision_variables())
    for binding in (
        prog.linear_constraints()
        + prog.linear_equality_constraints()
        + prog.bounding_box_constraints()
    ):
        # Drake's type stubs reject bindings of subclasses of Constraint, which Drake accepts at
        # run time.
        linear_program.AddConstraint(binding)  # pyright: ignore[reportCallIssue, reportArgumentType]
    result = ClpSolver().Solve(linear_program)
    return result.get_solution_result() != SolutionResult.kInfeasibleConstraints


def remove_dependent_linear_equalities(
    prog: MathematicalProgram, bindings: list[Binding[LinearEqualityConstraint]]
) -> None:
    """Removes from prog every row aᵀz = b of the linear equality constraints bindings, with z the
    program's variables, for which the rows kept before it, in the order of bindings, have
    coefficients cⱼ with

        a = Σⱼ cⱼ aⱼ,   b = Σⱼ cⱼ bⱼ

    so the kept rows define the same affine set as all the rows. A row whose a is such a
    combination and whose b is not is kept, since the rows then have no solution.

    Gram–Schmidt on the kept rows a, with the same steps applied to b, removes a row when its
    residual in a is at most LINEAR_DEPENDENCE_TOLERANCE · ‖a‖ and its residual in b is at most
    LINEAR_DEPENDENCE_TOLERANCE · max(1, |b|).
    """
    num_vars = prog.num_vars()
    # Q holds orthonormal rows qₖ that span the kept rows aⱼ, and beta the same combinations of
    # their bⱼ.
    Q = np.zeros((0, num_vars))
    beta = np.zeros(0)
    for binding in bindings:
        evaluator = binding.evaluator()
        indices = prog.FindDecisionVariableIndices(binding.variables())
        A, b = evaluator.GetDenseA(), evaluator.lower_bound()
        kept_rows = []
        for r in range(len(b)):
            a = np.zeros(num_vars)
            np.add.at(a, indices, A[r])
            residual_a, residual_b = a.copy(), b[r]
            for _ in range(2):
                coefficients = Q @ residual_a
                residual_a -= Q.T @ coefficients
                residual_b -= coefficients @ beta
            norm = np.linalg.norm(residual_a)
            if norm > LINEAR_DEPENDENCE_TOLERANCE * np.linalg.norm(a):
                Q = np.vstack([Q, residual_a / norm])
                beta = np.append(beta, residual_b / norm)
                kept_rows.append(r)
            elif abs(residual_b) > LINEAR_DEPENDENCE_TOLERANCE * max(1.0, abs(b[r])):
                kept_rows.append(r)
        if len(kept_rows) < len(b):
            prog.RemoveConstraint(binding)
            if kept_rows:
                prog.AddLinearEqualityConstraint(A[kept_rows], b[kept_rows], binding.variables())


@dataclass(frozen=True)
class RoundingOptions:
    """Options that change the arms' entries of SNOPT's initial guess and add costs and
    constraints on the arms' joint angles. Every option needs a problem with arms. With the
    defaults, the guess and the program are those without options. The fields are:

    - arm_guess_from_inverse_kinematics: replace the guess of every arm's entries a by the
      configurations of arm_angle_values_from_inverse_kinematics at the guessed tip positions and
      hand poses
    - joint_angle_change_weight: ρ_q, which adds the cost ρ_q ‖r′ − r‖² for every joint of every
      arm and every two consecutive knot points, where r = (cos q, sin q) is the joint's angle at
      the earlier knot point and r′ at the later one
    - max_joint_angle_change: Δq in radians, if given, which adds rᵀr′ ≥ cos Δq for the same r and
      r′, so that every joint turns by at most Δq

    The consecutive knot points include the last knot point of a segment and the first of the next,
    which are the same instant.
    """

    arm_guess_from_inverse_kinematics: bool = False
    joint_angle_change_weight: float = 0.0
    max_joint_angle_change: float | None = None


def knot_points_equal_to_first(
    knot_points: list[tuple[int, int]], is_equal_to_previous: list[list[bool]]
) -> set[tuple[int, int]]:
    """Returns the longest prefix of knot_points, a list of knot points (s, k) of segment s and knot
    point k in time order or in reverse time order, in which each knot point and the one before it
    in the list are equal. A knot point (s, k) equals the knot point before it in time

    - when k = 0 and s ≥ 1, by the joint of segments s − 1 and s
    - when is_equal_to_previous[s][k]
    """
    equal = {knot_points[0]}
    for previous, knot_point in zip(knot_points[:-1], knot_points[1:]):
        s, k = max(previous, knot_point)
        if previous not in equal or not (k == 0 or is_equal_to_previous[s][k]):
            break
        equal.add(knot_point)
    return equal


def knot_point_values(
    pose: npt.NDArray[np.float64],
    finger_positions: npt.NDArray[np.float64],
    finger_forces: npt.NDArray[np.float64],
    table_forces: npt.NDArray[np.float64],
    edge_force: npt.NDArray[np.float64],
    wall_forces: npt.NDArray[np.float64],
    gripper_configuration: npt.NDArray,
    hand_pose: npt.NDArray,
    arm_cos_sin: npt.NDArray,
) -> npt.NDArray[np.float64]:
    """Returns (p, cos θ, sin θ, x₀, …, f₀, …, λ₀, …, λ_e, λ_w,0, …, g, h, cos ψ, sin ψ, a₀, …),
    where

    - λ₀, … has one λ per corner, 0 when the corner is not in contact
    - λ_e is the force at the table's edge point
    - λ_w,0, … has one λ_w per corner with a wall, and no entries without one
    - g is the parallel-jaw gripper's configuration, (p_h, w) with a fixed jaw axis and
      (p_h, w, cos θ_h, sin θ_h) with a rotating one, where p_h is the midpoint of the jaw tips in
      W, w the opening and θ_h the angle of the jaw axis. It has no entries without a gripper.
    - (h, cos ψ, sin ψ) is the hand's pose, with no entries without a hand
    - aⱼ = (c₁, s₁, c₂, s₂, cos q₁, sin q₁, cos q₂, sin q₂) with arms, where (c₁, s₁) and (c₂, s₂)
      are the cosine and sine of the angles of link 1 and link 2 of finger j's arm from W's x axis,
      q₁ the angle of link 1 from the x axis of the hand's frame, or of W without a hand, and q₂
      the angle from link 1 to link 2, with no entries without arms
    """
    return np.concatenate(
        [
            pose,
            finger_positions.flatten(),
            finger_forces.flatten(),
            table_forces.flatten(),
            edge_force,
            wall_forces.flatten(),
            gripper_configuration,
            hand_pose,
            arm_cos_sin.flatten(),
        ]
    )


class RelaxationMethod(Enum):
    """How the convex restriction relaxes the program of a state sequence.

    ALL_PRODUCTS and NO_PRODUCTS are Drake's relaxation with and without the products of every pair
    of linear constraints within a moment matrix. EQUALITY_COORDINATES is the relaxation of
    equality_coordinate_moment_relaxation: moment matrices in the coordinates of the affine set of
    the linear equalities, over the variables of the quadratic terms of the constraints and,
    repeatedly, the variables that share a quadratic cost term with a variable already included,
    with the products of selected pairs of linear inequalities.
    """

    ALL_PRODUCTS = "all products"
    NO_PRODUCTS = "no products"
    EQUALITY_COORDINATES = "equality coordinates"


class RestrictionSolution(NamedTuple):
    """Mosek's verdict, cost and reported solve time for the convex restriction, the wall times of
    building the relaxation and of solving it, and its first moments ordered as in
    knot_point_values."""

    cost: float
    success: bool
    mosek_time: float
    build_wall_time: float
    solve_wall_time: float
    knot_points: list[npt.NDArray[np.float64]]


def contact_faces(finger_states: tuple[FingerState, ...]) -> tuple[int | None, ...]:
    """Returns, per finger, the face it is in contact with, or None when it is free."""
    return tuple(state.face_idx if state.is_contact else None for state in finger_states)


class _SegmentVariables(NamedTuple):
    """The variables of one segment of the nonconvex program, indexed [finger, knot point]:

    - object_variables: the object's variables
    - xs: the fingers' positions x in the object's frame
    - fs: the fingers' forces
    - arm_cos_sin: the entries a of add_arm_constraints, with no entries without arms
    - finger_positions_W: the fingers' positions w in W of add_finger_positions_in_world, with no
      entries without finger_displacement_in_world_frame
    """

    object_variables: ObjectSegmentVariables
    xs: npt.NDArray[np.object_]
    fs: npt.NDArray[np.object_]
    arm_cos_sin: npt.NDArray[np.object_]
    finger_positions_W: npt.NDArray[np.object_]


def solve_state_sequence_restriction(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    relaxation_method: RelaxationMethod,
    num_mosek_threads: int,
) -> RestrictionSolution:
    """Solves the semidefinite relaxation of the program of solve_state_sequence_with_snopt.

    The relaxation has one moment matrix per segment and pair of consecutive knot points.
    relaxation_method decides which variables of those knot points each matrix holds and which
    products of linear constraints it adds, as RelaxationMethod describes.
    """
    build_start = time.time()
    prog, segments, entries = _build_state_sequence_program(
        problem, object_states, finger_states, n, initial_pose, initial_finger_positions, target_pose
    )

    def knot_point_variables(segment: _SegmentVariables, k: int) -> list[Variable]:
        obj = segment.object_variables
        knot_entries = np.concatenate(
            [
                _knot_point_entries(segment, k),
                obj.finger_forces[k],
                [obj.finger_torques[k]],
                segment.finger_positions_W[:, k].flatten(),
            ]
        )
        return [e for e in knot_entries if isinstance(e, Variable)]

    variable_groups = [
        Variables(knot_point_variables(segment, k) + knot_point_variables(segment, k + 1))
        for segment in segments
        for k in range(n - 1)
    ]
    if relaxation_method == RelaxationMethod.EQUALITY_COORDINATES:
        relaxation = make_equality_coordinate_relaxation(prog, variable_groups, "pivot")
    else:
        relaxation_options = SemidefiniteRelaxationOptions()
        if relaxation_method == RelaxationMethod.NO_PRODUCTS:
            relaxation_options.set_to_weakest()
        relaxation = MakeSemidefiniteRelaxation(prog, variable_groups, relaxation_options)
    build_wall_time = time.time() - build_start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve can return a solution that it reports optimal but that violates linear
    # constraints by about 1e-2.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_USE", 0)
    solve_start = time.time()
    result = MosekSolver().Solve(relaxation, solver_options=options)
    solve_wall_time = time.time() - solve_start
    return RestrictionSolution(
        result.get_optimal_cost(),
        result.is_success(),
        result.get_solver_details().optimizer_time,
        build_wall_time,
        solve_wall_time,
        [_evaluate(result, knot) for knot in entries],
    )


def solve_state_sequence_with_snopt(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    initial_guess: list[npt.NDArray[np.float64]],
    rounding_options: RoundingOptions = RoundingOptions(),
    omit_redundant_equalities: bool = True,
    with_ipopt: bool = True,
) -> RoundingSolution:
    """Solves the nonconvex program of one object state and one state per finger per segment.

    Consecutive segments share at their shared instant

    - the object pose and the finger positions
    - the hand's pose, with a hand
    - the gripper's configuration, with a parallel-jaw gripper

    At the first instant, the object has initial_pose, the fingers have
    initial_finger_positions and the hand has problem.hand.initial_pose. At the last instant, the
    object has target_pose.
    initial_guess has one entry per segment and knot point, ordered as knot_point_values. With
    finger_displacement_in_world_frame, the guess of each finger's position w in W is p + R x of the
    guessed pose (p, R) and finger position x. rounding_options changes the guess and adds costs
    and constraints as RoundingOptions says.

    With omit_redundant_equalities, the program leaves out the equality constraints that its other
    constraints imply. With with_ipopt, Ipopt also solves it from the same guess, and the plan is
    the solution of lowest cost among the solvers that succeed, or SNOPT's when none does.

    Raises ValueError if rounding_options is not RoundingOptions() and the problem has no arms.
    """
    if problem.arms is None and rounding_options != RoundingOptions():
        raise ValueError(
            "RoundingOptions act on the arms' joint angles and need a problem with arms. Pass "
            "RoundingOptions()."
        )
    prog, segments, entries = _build_state_sequence_program(
        problem,
        object_states,
        finger_states,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        omit_redundant_equalities=omit_redundant_equalities,
    )
    joint_angle_change_costs = _add_joint_angle_change_costs_and_constraints(
        prog, segments, rounding_options
    )
    if rounding_options.arm_guess_from_inverse_kinematics:
        initial_guess = _with_arm_guess_from_inverse_kinematics(problem, initial_guess)
    guess = np.zeros(prog.num_vars())
    for knot_entries, values in zip(entries, initial_guess):
        for entry, value in zip(knot_entries, values):
            if isinstance(entry, Variable):
                guess[prog.FindDecisionVariableIndex(entry)] = value
    num_fingers = problem.num_fingers
    for s, segment in enumerate(segments):
        for k in range(n):
            # The guess of knot point k starts with the pose (4 entries) and then x for each finger.
            values = initial_guess[s * n + k]
            finger_positions = values[4 : 4 + 2 * num_fingers].reshape(num_fingers, 2)
            for w, x in zip(segment.finger_positions_W[:, k], finger_positions):
                for entry, value in zip(w, point_in_world(values[:4], x)):
                    guess[prog.FindDecisionVariableIndex(entry)] = value
    result, runs = solve_with_snopt_and_ipopt(prog, guess, with_ipopt)
    knot_points = [_evaluate(result, knot) for knot in entries]
    rounding_options_cost = sum(
        result.GetSolution(cost).Evaluate() for cost in joint_angle_change_costs
    )
    return RoundingSolution(
        result.get_optimal_cost() - rounding_options_cost,
        result.is_success(),
        sum(run.wall_time for run in runs),
        knot_points,
        rounding_options_cost,
        result.get_solver_id().name(),
        runs,
    )


def _add_joint_angle_change_costs_and_constraints(
    prog: MathematicalProgram, segments: list[_SegmentVariables], options: RoundingOptions
) -> list[Expression]:
    """Returns the costs ρ_q ‖r′ − r‖² that options adds to prog, after adding them and the
    constraints rᵀr′ ≥ cos Δq, as RoundingOptions defines them."""
    # Each arm's entries a end with (cos q₁, sin q₁, cos q₂, sin q₂).
    joints = [
        segment.arm_cos_sin[:, k, 4:].reshape(-1, 2)
        for segment in segments
        for k in range(segment.arm_cos_sin.shape[1])
    ]
    costs = []
    for r, next_r in zip(joints[:-1], joints[1:]):
        for joint, next_joint in zip(r, next_r):
            if options.joint_angle_change_weight > 0:
                change = next_joint - joint
                cost = options.joint_angle_change_weight * (change @ change)
                prog.AddQuadraticCost(cost, is_convex=True)
                costs.append(cost)
            if options.max_joint_angle_change is not None:
                prog.AddConstraint(joint @ next_joint >= np.cos(options.max_joint_angle_change))
    return costs


def _with_arm_guess_from_inverse_kinematics(
    problem: VerticalPlaneProblem, initial_guess: list[npt.NDArray[np.float64]]
) -> list[npt.NDArray[np.float64]]:
    """Returns initial_guess with every arm's entries a replaced by the configurations of
    arm_configurations_at_knot_points."""
    num_arm_values = NUM_ARM_ANGLE_VALUES * problem.num_fingers
    guess = [values.copy() for values in initial_guess]
    for j, configurations in enumerate(arm_configurations_at_knot_points(problem, guess)):
        start = len(guess[0]) - num_arm_values + NUM_ARM_ANGLE_VALUES * j
        for values, a in zip(guess, configurations.values):
            values[start : start + NUM_ARM_ANGLE_VALUES] = a
    return guess


def _build_state_sequence_program(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    omit_redundant_equalities: bool = False,
) -> tuple[MathematicalProgram, list[_SegmentVariables], list[npt.NDArray[np.object_]]]:
    """Returns the nonconvex program of a state sequence, its segments, and its knot point entries
    ordered as knot_point_values, one per segment and knot point. In the last segment, forces act
    at every knot point. At its last knot point, table forces act at the corners that
    corners_on_table_at_pose gives for target_pose.

    With omit_redundant_equalities, the program has the same feasible set without the equality
    constraints that its other constraints imply. The unit circle constraints of the object's and
    the hand's poses and of a rotating jaw axis are those of
    _add_unit_circle_constraints_without_redundant_equalities, and
    remove_dependent_linear_equalities removes the linear equality rows that the rows before them
    imply, taking first the rows that join consecutive segments and fix the first and last
    instants, then those of the segments in the order they are added. With a parallel-jaw gripper,
    the program also leaves out x′ = x for the finger's positions x in the object's frame at the
    last knot point of a segment and x′ at the first of the next. The joint of the segments makes
    the object's pose (p, R) and the gripper's configuration the same at both knot points, and
    add_jaw_constraints puts the finger at the same jaw tip t at both, so p + R x = t = p + R x′,
    which gives x′ = x since R is a rotation. With finger_displacement_in_world_frame, the finger's
    position in W is w = p + R x at both knot points, by add_finger_positions_in_world, and
    add_jaw_constraints puts w at t, so the same holds.

    Raises ValueError if the problem does not allow the contact faces of the fingers in a segment,
    as VerticalPlaneProblem.allows_contact_faces says.
    """
    for segment, fingers in enumerate(finger_states):
        if not problem.allows_contact_faces(contact_faces(fingers)):
            raise ValueError(
                f"Two fingers are in contact with the same face in segment {segment}: "
                f"{[state.name() for state in fingers]}. Set allow_fingers_on_same_face=True "
                "in the problem to allow it."
            )
    prog = MathematicalProgram()
    segments = [
        _add_segment(
            prog,
            problem,
            object_state,
            fingers,
            n,
            corners_on_table_at_last_knot_point=(
                corners_on_table_at_pose(problem, target_pose)
                if segment == len(object_states) - 1
                else None
            ),
            omit_redundant_equalities=omit_redundant_equalities,
        )
        for segment, (object_state, fingers) in enumerate(zip(object_states, finger_states))
    ]
    if omit_redundant_equalities:
        _add_unit_circle_constraints_without_redundant_equalities(
            prog, problem, segments, object_states, initial_pose, target_pose
        )
    num_segment_linear_equalities = len(prog.linear_equality_constraints())
    for segment, next_segment in zip(segments[:-1], segments[1:]):
        obj, next_obj = segment.object_variables, next_segment.object_variables
        prog.AddLinearEqualityConstraint(next_obj.poses[0] - obj.poses[-1], np.zeros(4))
        if problem.hand is not None:
            for entry, next_entry in zip(obj.hand_poses[-1], next_obj.hand_poses[0]):
                prog.AddLinearEqualityConstraint(next_entry - entry == 0)
        for entry, next_entry in zip(
            obj.gripper_configurations[-1], next_obj.gripper_configurations[0]
        ):
            prog.AddLinearEqualityConstraint(next_entry - entry == 0)
        if not (omit_redundant_equalities and problem.parallel_jaw_gripper is not None):
            for x, next_x in zip(segment.xs, next_segment.xs):
                prog.AddLinearEqualityConstraint(next_x[0] - x[-1], np.zeros(2))
    first_obj = segments[0].object_variables
    prog.AddLinearEqualityConstraint(first_obj.poses[0], initial_pose)
    for x, initial_x in zip(segments[0].xs, initial_finger_positions):
        prog.AddLinearEqualityConstraint(x[0], initial_x)
    if problem.hand is not None:
        for entry, value in zip(first_obj.hand_poses[0], pose_values(problem.hand.initial_pose)):
            prog.AddLinearEqualityConstraint(entry == value)
    prog.AddLinearEqualityConstraint(segments[-1].object_variables.poses[-1], target_pose)
    if omit_redundant_equalities:
        linear = list(prog.linear_equality_constraints())
        remove_dependent_linear_equalities(
            prog, linear[num_segment_linear_equalities:] + linear[:num_segment_linear_equalities]
        )
    entries = [_knot_point_entries(segment, k) for segment in segments for k in range(n)]
    return prog, segments, entries


def _add_unit_circle_constraints_without_redundant_equalities(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segments: list[_SegmentVariables],
    object_states: list[ObjectState],
    initial_pose: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
) -> None:
    """Adds cos² θ + sin² θ = 1 on the object's poses (p, cos θ, sin θ), cos² ψ + sin² ψ = 1 on the
    hand's poses (h, cos ψ, sin ψ) with a hand, and cos² θ_h + sin² θ_h = 1 on the jaw axis
    (cos θ_h, sin θ_h) of the parallel-jaw gripper's configurations with a rotating jaw axis, at the
    knot points where the program's other constraints do not imply them. Let (s, k) be knot point k
    of segment s, of n knot points. A pose or a jaw axis gets no such constraint

    - when k = 0 and s ≥ 1, since the joint of the segments makes it the one at (s − 1, n − 1)
    - for the hand, at (0, 0) when the hand's initial_pose is on the unit circle, and at every
      knot point when also the hand's is_pose_fixed, since the hand's pose is then initial_pose
    - for the object, when the joints and the states that keep the object's pose constant make it
      equal to initial_pose or target_pose, and that pose is on the unit circle
    - for the object, when k ≥ 1 and the state of segment s has a constant pose
    - for the object, when add_orientation_of_faces_in_contact fixes (cos θ, sin θ) to a unit
      vector for the state of segment s or, at k = n − 1, of segment s + 1
    """
    n = len(segments[0].object_variables.poses)
    # has_previous_pose[s][k] says whether the object's pose at (s, k) equals that at (s, k − 1).
    has_previous_pose = [[k >= 1 and _has_constant_pose(problem, state) for k in range(n)] for state in object_states]
    knot_points = [(s, k) for s in range(len(segments)) for k in range(n)]
    fixed = set()
    if _is_on_unit_circle(initial_pose):
        fixed |= knot_points_equal_to_first(knot_points, has_previous_pose)
    if _is_on_unit_circle(target_pose):
        fixed |= knot_points_equal_to_first(knot_points[::-1], has_previous_pose)
    gripper = problem.parallel_jaw_gripper
    hand = problem.hand
    is_hand_initial_pose_on_unit_circle = hand is not None and _is_on_unit_circle(
        pose_values(hand.initial_pose)
    )
    for s, (segment, state) in enumerate(zip(segments, object_states)):
        obj = segment.object_variables
        for k, pose in enumerate(obj.poses):
            if k == 0 and s >= 1:
                continue
            states_at_pose = [state] + ([object_states[s + 1]] if k == n - 1 and s + 1 < len(segments) else [])
            has_fixed_orientation = any(_has_fixed_orientation(state_at_pose) for state_at_pose in states_at_pose)
            if not ((s, k) in fixed or has_previous_pose[s][k] or has_fixed_orientation):
                prog.AddConstraint(pose[2] ** 2 + pose[3] ** 2 == 1)
            if gripper is not None and gripper.rotates:
                configuration = obj.gripper_configurations[k]
                prog.AddConstraint(configuration[3] ** 2 + configuration[4] ** 2 == 1)
            if hand is None:
                continue
            is_hand_pose_initial_pose = hand.is_pose_fixed or (s, k) == (0, 0)
            if not (is_hand_pose_initial_pose and is_hand_initial_pose_on_unit_circle):
                hand_pose = obj.hand_poses[k]
                prog.AddConstraint(hand_pose[2] ** 2 + hand_pose[3] ** 2 == 1)


def _has_fixed_orientation(state: ObjectState) -> bool:
    """Returns whether add_orientation_of_faces_in_contact fixes the orientation of every pose of
    the state."""
    return state.contact in (TableContact.FLAT, TableContact.OVERHANG) or state.wall_contact == WallContact.FACE


def _has_constant_pose(problem: VerticalPlaneProblem, state: ObjectState) -> bool:
    """Returns True exactly when the contacts with the table and the wall stick and two corners, or
    one corner and the orientation, are fixed. The object's constraints of the state then keep its
    pose the same at every knot point of a segment. A sticking corner on the table keeps its x and
    its height 0, and a sticking corner against the wall keeps its height and its x = x_w, the
    wall's x.
    The positions of two corners in W fix the pose linearly, since p + R c is linear in
    (p, cos θ, sin θ)."""
    if state.sliding != 0 or state.wall_sliding != 0:
        return False
    num_corners = problem.num_faces
    fixed_corners = set(state.corners_on_table(num_corners)) | set(state.corners_against_wall(num_corners))
    return len(fixed_corners) >= 2 or (len(fixed_corners) == 1 and _has_fixed_orientation(state))


def _is_on_unit_circle(pose: npt.NDArray[np.float64]) -> bool:
    """Returns whether the pose (p, cos θ, sin θ) has cos² θ + sin² θ = 1 to within
    UNIT_CIRCLE_TOLERANCE."""
    return bool(abs(pose[2] ** 2 + pose[3] ** 2 - 1) <= UNIT_CIRCLE_TOLERANCE)


def _knot_point_entries(segment: _SegmentVariables, k: int) -> npt.NDArray[np.object_]:
    """Returns the segment's entries at knot point k, ordered as knot_point_values."""
    obj = segment.object_variables
    return knot_point_values(
        obj.poses[k],
        segment.xs[:, k],
        segment.fs[:, k],
        obj.table_forces[k],
        obj.edge_forces[k],
        obj.wall_forces[k],
        obj.gripper_configurations[k],
        obj.hand_poses[k],
        segment.arm_cos_sin[:, k],
    )


def _evaluate(result, entries: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    return np.array([result.GetSolution(e) if isinstance(e, Variable) else float(e) for e in entries])


def _add_segment(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    finger_states: tuple[FingerState, ...],
    n: int,
    corners_on_table_at_last_knot_point: list[int] | None,
    omit_redundant_equalities: bool,
) -> _SegmentVariables:
    """Adds one segment of the nonconvex program and returns its variables. Forces act at the
    first n − 1 knot points, and also at the last if corners_on_table_at_last_knot_point is
    given, with table forces at those corners.

    - With arms, every finger's arm meets add_arm_constraints at every knot point.
    - With a parallel-jaw gripper, finger j meets add_jaw_constraints for jaw j at every knot point.

    A finger's displacement cost is on its positions w in W of add_finger_positions_in_world with
    finger_displacement_in_world_frame, and on its positions x in the object's frame without it.

    Every pose also meets the constraints of add_orientation_of_faces_in_contact. Every pose that
    meets the object state's constraints meets these too.
    """
    obj = add_object_segment_variables(
        prog, problem, object_state, n, corners_on_table_at_last_knot_point
    )
    xs = np.zeros((problem.num_fingers, n, 2), dtype=object)
    fs = np.zeros((problem.num_fingers, n, 2), dtype=object)
    arm_cos_sin = np.zeros(
        (problem.num_fingers, n, 0 if problem.arms is None else NUM_ARM_ANGLE_VALUES), dtype=object
    )
    in_world_frame = problem.finger_displacement_in_world_frame
    finger_positions_W = np.zeros(
        (problem.num_fingers, n, 2 if in_world_frame else 0), dtype=object
    )
    torque = [0] * n
    for j, state in enumerate(finger_states):
        if state.is_contact:
            x = prog.NewContinuousVariables(2, f"x{j}")
            add_contact_position_constraints(
                prog,
                problem,
                x,
                state.face_idx,
                contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
            )
            _, _, normal = problem.face(state.face_idx)
            for k in range(n):
                xs[j, k] = x
            for k in obj.knot_points_with_forces:
                f = prog.NewContinuousVariables(2, f"f{j}_{k}")
                add_contact_force_constraints(prog, problem, f, state.face_idx)
                fs[j, k] = f
                contact_point = x - problem.finger_radius * normal
                torque[k] = torque[k] + contact_point[0] * f[1] - contact_point[1] * f[0]
        else:
            for k in range(n):
                xs[j, k] = prog.NewContinuousVariables(2, f"x{j}_{k}")
                add_free_constraints(prog, problem, xs[j, k], state.face_idx)
        if in_world_frame:
            finger_positions_W[j] = add_finger_positions_in_world(prog, problem, obj.poses, xs[j])
        for k in range(n):
            add_finger_table_constraint(prog, problem, obj.poses[k], xs[j, k], state.beyond_table_edge)
            if problem.wall is not None:
                add_finger_wall_constraint(
                    prog, problem.wall, problem.finger_radius, obj.poses[k], xs[j, k]
                )
            if problem.arms is not None:
                finger_W = (
                    finger_positions_W[j, k]
                    if in_world_frame
                    else point_in_world(obj.poses[k], xs[j, k])
                )
                arm_cos_sin[j, k] = add_arm_constraints(
                    prog,
                    problem.arms[j],
                    finger_W,
                    obj.hand_pose(k),
                    omit_redundant_equalities=omit_redundant_equalities,
                )
            configuration = obj.gripper_configuration(k)
            if configuration is not None:
                add_jaw_constraints(
                    prog,
                    problem,
                    j,
                    state,
                    obj.poses[k],
                    (
                        finger_positions_W[j, k]
                        if in_world_frame
                        else point_in_world(obj.poses[k], xs[j, k])
                    ),
                    configuration,
                )
        add_displacement_cost(
            prog,
            problem.finger_displacement_weight,
            finger_positions_W[j] if in_world_frame else xs[j],
        )
        for k in range(n - 1):
            prog.AddQuadraticCost(problem.force_weight * (fs[j, k] @ fs[j, k]), is_convex=True)
        if n - 1 in obj.knot_points_with_forces and state.is_contact:
            prog.AddQuadraticCost(problem.force_weight * (fs[j, -1] @ fs[j, -1]), is_convex=True)
    for k in obj.knot_points_with_forces:
        total = sum(fs[j, k] for j in range(problem.num_fingers))
        for row in range(2):
            prog.AddConstraint(obj.finger_forces[k][row] - total[row] == 0)
        prog.AddConstraint(obj.finger_torques[k] - torque[k] == 0)
    add_object_segment_constraints(
        prog, problem, object_state, obj, omit_redundant_equalities=omit_redundant_equalities
    )
    add_orientation_of_faces_in_contact(prog, problem, object_state, obj.poses)
    return _SegmentVariables(obj, xs, fs, arm_cos_sin, finger_positions_W)


def add_finger_table_constraint(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    pose: npt.NDArray[np.object_],
    x: npt.NDArray[np.object_],
    beyond_table_edge: bool,
) -> None:
    """Adds w_z ≥ r, or w_x ≥ x_e + r when beyond_table_edge, for the finger at w = p + R x."""
    finger_W = point_in_world(pose, x)
    if beyond_table_edge:
        prog.AddConstraint(finger_W[0] >= problem.table_edge_x + problem.finger_radius)
    else:
        prog.AddConstraint(finger_W[1] >= problem.finger_radius)


def add_finger_positions_in_world(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    poses: npt.NDArray[np.object_],
    xs: npt.NDArray[np.object_],
) -> npt.NDArray[np.object_]:
    """Returns new variables w, the finger's positions in W, one row per knot point, with the
    constraints

        wₖ = pₖ + Rₖ xₖ
        −b_W ≤ wₖ ≤ b_W

    where (pₖ, Rₖ) is the object's pose and xₖ the finger's position in the object's frame at knot
    point k, and b_W the workspace's half width. The equality is bilinear in the pose and xₖ.
    """
    finger_positions_W = np.asarray(prog.NewContinuousVariables(len(poses), 2, "w"), dtype=object)
    bound = problem.workspace_half_width
    for w, pose, x in zip(finger_positions_W, poses, xs):
        prog.AddBoundingBoxConstraint(-bound, bound, w)
        for row, value in enumerate(point_in_world(pose, x)):
            prog.AddConstraint(w[row] - value == 0)
    return finger_positions_W


def add_displacement_cost(
    prog: MathematicalProgram, weight: float, positions: npt.NDArray[np.object_]
) -> None:
    """Adds the cost Σₖ ρ ‖yₖ₊₁ − yₖ‖² over consecutive rows yₖ of positions, where ρ = weight."""
    for position, next_position in zip(positions[:-1], positions[1:]):
        step = next_position - position
        prog.AddQuadraticCost(weight * (step @ step), is_convex=True)


def add_arm_constraints(
    prog: MathematicalProgram,
    arm: TwoLinkArm,
    finger_W: npt.NDArray[np.object_],
    hand_pose: npt.NDArray[np.object_] | None = None,
    omit_redundant_equalities: bool = False,
) -> npt.NDArray[np.object_]:
    """Adds the constraints that put the arm's tip at the finger's center, keep its elbow at or
    above the table top, and keep its joint angles in their ranges, at one knot point. Returns
    a = (c₁, s₁, c₂, s₂, cos q₁, sin q₁, cos q₂, sin q₂), the new variables.

    Here (c₁, s₁) and (c₂, s₂) are the cosine and sine of the angles of link 1 and link 2 from W's
    x axis, q₁ is the angle of link 1 from the x axis of the hand's frame, or of W without a hand,
    and q₂ the angle from link 1 to link 2. Let b = (b_x, b_z) be the arm's base in W, (l₁, l₂) its
    link lengths, and w = finger_W the finger's position in W. Without hand_pose, b is arm.base
    and (cos ψ, sin ψ) = (1, 0). With hand_pose = (h, cos ψ, sin ψ), the hand's pose,
    b = h + R(ψ) β, where β = arm.base is in the hand's frame and R(ψ) is the rotation by ψ. The
    constraints are

        c₁² + s₁² = 1,  c₂² + s₂² = 1,  cos² q₁ + sin² q₁ = 1,  cos² q₂ + sin² q₂ = 1
        b + l₁ (c₁, s₁) + l₂ (c₂, s₂) = w
        b_z + l₁ s₁ ≥ 0

    and

    - the constraints of _add_rotation_constraints that make q₁ the angle from (cos ψ, sin ψ) to
      (c₁, s₁) and q₂ the angle from (c₁, s₁) to (c₂, s₂)
    - the constraints of _add_joint_angle_range for q₂ in arm.elbow_angle_range()
    - if arm.shoulder_angle_range is given, those for q₁ in it
    - each entry of a in [−1, 1]

    They are quadratic in a and bilinear in a and the hand's pose. With finger_W = p + R x, the tip
    equality is also bilinear in the object's pose (p, R) and x.

    With omit_redundant_equalities, it leaves out cos² qᵢ + sin² qᵢ = 1 for i = 1, 2, and of the
    constraints that make qᵢ the angle from a unit vector u to a unit vector v it keeps only
    v = R(qᵢ) u. With ‖u‖ = ‖v‖ = 1 this equation gives cos² qᵢ + sin² qᵢ = 1, cos qᵢ = uᵀv and
    sin qᵢ = u_x v_z − u_z v_x. The vectors u and v are among (cos ψ, sin ψ), (c₁, s₁) and
    (c₂, s₂), which have unit norm.

    NOTE: The unit circle equalities imply the bounds on a. A semidefinite relaxation imposes
    these equalities only on the second moments, and the bounds then also bound the first moments
    of a.
    """
    angle_cos_sin = np.asarray(
        prog.NewContinuousVariables(NUM_ARM_ANGLE_VALUES, "arm"), dtype=object
    )
    link_1, link_2, joint_1, joint_2 = angle_cos_sin.reshape(4, 2)
    l_1, l_2 = arm.link_lengths
    b_x, b_z = arm.base if hand_pose is None else point_in_world(hand_pose, np.array(arm.base))
    hand_cos_sin = np.array([1.0, 0.0]) if hand_pose is None else hand_pose[2:]
    elbow = np.array([b_x, b_z]) + l_1 * link_1
    tip = elbow + l_2 * link_2
    unit_vectors = (link_1, link_2) if omit_redundant_equalities else (link_1, link_2, joint_1, joint_2)
    for cos_sin in unit_vectors:
        prog.AddConstraint(cos_sin[0] ** 2 + cos_sin[1] ** 2 == 1)
    prog.AddBoundingBoxConstraint(-1, 1, angle_cos_sin)
    for row in range(2):
        prog.AddConstraint(tip[row] - finger_W[row] == 0)
    prog.AddLinearConstraint(elbow[1] >= 0)
    _add_rotation_constraints(
        prog, hand_cos_sin, link_1, joint_1, with_second_equation=not omit_redundant_equalities
    )
    _add_rotation_constraints(
        prog, link_1, link_2, joint_2, with_second_equation=not omit_redundant_equalities
    )
    _add_joint_angle_range(prog, joint_2, arm.elbow_angle_range())
    if arm.shoulder_angle_range is not None:
        _add_joint_angle_range(prog, joint_1, arm.shoulder_angle_range)
    return angle_cos_sin


def _add_rotation_constraints(
    prog: MathematicalProgram,
    u: npt.NDArray[np.object_] | npt.NDArray[np.float64],
    v: npt.NDArray[np.object_],
    r: npt.NDArray[np.object_],
    with_second_equation: bool,
) -> None:
    """Adds the constraints that make r = (cos φ, sin φ) the rotation from the unit vector u to the
    unit vector v:

        v = R(φ) u
        r = (uᵀv, u₁v₂ − u₂v₁)

    where R(φ) is the rotation by φ. For unit vectors u, v and r, each equation implies the other.
    When u is a constant, the second equation is linear and equivalent to the first, so only the
    first is added. The second is added only if with_second_equation.
    """
    prog.AddConstraint(v[0] - (u[0] * r[0] - u[1] * r[1]) == 0)
    prog.AddConstraint(v[1] - (u[1] * r[0] + u[0] * r[1]) == 0)
    if isinstance(u[0], float) or not with_second_equation:
        return
    prog.AddConstraint(r[0] - (u[0] * v[0] + u[1] * v[1]) == 0)
    prog.AddConstraint(r[1] - (u[0] * v[1] - u[1] * v[0]) == 0)


def _add_joint_angle_range(
    prog: MathematicalProgram,
    joint_cos_sin: npt.NDArray[np.object_],
    angle_range: tuple[float, float],
) -> None:
    """Adds the constraints that keep the angle q of joint_cos_sin = (cos q, sin q) in
    angle_range = [q⁻, q⁺], with q⁺ − q⁻ < 2π.

    Let m = (q⁻ + q⁺) / 2, δ = (q⁺ − q⁻) / 2, γ = cos(q − m) and η = sin(q − m), both linear in
    (cos q, sin q). For (cos q, sin q) on the unit circle, q ∈ [q⁻, q⁺] if and only if γ ≥ cos δ.
    The constraints are

        γ − cos δ ≥ 0
        (γ − cos δ)(1 − γ) ≥ 0
        (γ − cos δ)(1 + η) ≥ 0
        (γ − cos δ)(1 − η) ≥ 0

    The last three are products of the first with 1 − γ ≥ 0 and 1 ± η ≥ 0, which hold on the unit
    circle, so every q in the range meets them.
    """
    lower, upper = angle_range
    middle, half_width = (lower + upper) / 2, (upper - lower) / 2
    cos_q, sin_q = joint_cos_sin
    cos_offset = np.cos(middle) * cos_q + np.sin(middle) * sin_q
    sin_offset = np.cos(middle) * sin_q - np.sin(middle) * cos_q
    in_range = cos_offset - np.cos(half_width)
    prog.AddLinearConstraint(in_range >= 0)
    for factor in (1 - cos_offset, 1 + sin_offset, 1 - sin_offset):
        prog.AddConstraint(in_range * factor >= 0)


class ArmInverseKinematics(NamedTuple):
    """Configurations of an arm, one per row.

    - values: one row a = (c₁, s₁, c₂, s₂, cos q₁, sin q₁, cos q₂, sin q₂) per configuration, where
      (c₁, s₁) and (c₂, s₂) are the cosine and sine of the angles φ₁ and φ₂ of link 1 and link 2
      from W's x axis, q₁ is the angle of link 1 from the x axis of the hand's frame, or of W
      without a hand, and q₂ the angle from link 1 to link 2
    - is_out_of_reach: per row, whether the row's tip was out of the arm's reach, so that the arm
      was stretched or folded towards it instead
    """

    values: npt.NDArray[np.float64]
    is_out_of_reach: npt.NDArray[np.bool_]


def arm_inverse_kinematics(
    arm: TwoLinkArm,
    tip_W: npt.NDArray[np.float64],
    hand_pose: npt.NDArray[np.float64] | None,
) -> ArmInverseKinematics:
    """Returns the arm's two configurations with its tip at tip_W, as the rows of values, the first
    with q₂ ≥ 0 and the second with q₂ ≤ 0. The two are mirror images about the line from the base
    to the tip.

    hand_pose = (h, cos ψ, sin ψ) is the hand's pose, with h its position in W, or None without a
    hand, in which case ψ = 0. (cos ψ, sin ψ) is normalized first. Let b be the arm's base in W,
    which is arm.base without a hand and h + R(ψ) arm.base with one, where R(ψ) is the rotation by
    ψ. Let d = tip_W − b and (l₁, l₂) be the link lengths. The configurations are

        cos q₂ = (‖d‖² − l₁² − l₂²) / (2 l₁ l₂)
        sin q₂ = ±(1 − cos² q₂)^{1/2}
        φ₁ = atan2(d) − atan2(l₂ sin q₂, l₁ + l₂ cos q₂)
        φ₂ = φ₁ + q₂,  q₁ = φ₁ − ψ

    When tip_W is out of reach, |cos q₂| > 1, cos q₂ is clipped to [−1, 1], and the tip lies on the
    ray from b through tip_W instead.
    """
    if hand_pose is None:
        base, psi = np.array(arm.base), 0.0
    else:
        psi = np.arctan2(hand_pose[3], hand_pose[2])
        hand_pose_normalized = np.array([*hand_pose[:2], np.cos(psi), np.sin(psi)])
        base = point_in_world(hand_pose_normalized, np.array(arm.base))
    l_1, l_2 = arm.link_lengths
    d = tip_W - base
    cos_q2 = (d @ d - l_1**2 - l_2**2) / (2 * l_1 * l_2)
    is_out_of_reach = abs(cos_q2) > 1
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)
    configurations = []
    for sign in (1, -1):
        q_2 = sign * np.arccos(cos_q2)
        phi_1 = np.arctan2(d[1], d[0]) - np.arctan2(l_2 * np.sin(q_2), l_1 + l_2 * np.cos(q_2))
        angles = [phi_1, phi_1 + q_2, phi_1 - psi, q_2]
        configurations.append(
            [value for angle in angles for value in (np.cos(angle), np.sin(angle))]
        )
    return ArmInverseKinematics(np.array(configurations), np.array([is_out_of_reach] * 2))


def arm_angle_values_from_inverse_kinematics(
    arm: TwoLinkArm,
    tips_W: npt.NDArray[np.float64],
    hand_poses: npt.NDArray[np.float64] | None,
) -> ArmInverseKinematics:
    """Returns one configuration of arm_inverse_kinematics per row of tips_W, chosen knot point by
    knot point.

    hand_poses holds the hand's pose at each knot point, or is None without a hand. At each knot
    point, the configuration chosen is the one of the two whose sum over its joints of the angle
    outside the joint's range is the smallest. A joint at angle q with range [q⁻, q⁺] is outside it
    by max(0, |q − m| − δ), where m = (q⁻ + q⁺) / 2, δ = (q⁺ − q⁻) / 2 and q − m is taken in
    (−π, π]. The ranges are arm.elbow_angle_range() for q₂ and, if given, arm.shoulder_angle_range
    for q₁. If both sums are equal, the configuration chosen is the one whose
    (cos q₁, sin q₁, cos q₂, sin q₂) is closest in Euclidean norm to that of the configuration
    chosen at the previous knot point. At the first knot point, ties go to q₂ ≥ 0.
    """
    chosen = []
    is_out_of_reach = []
    for k, tip_W in enumerate(tips_W):
        configurations = arm_inverse_kinematics(
            arm, tip_W, None if hand_poses is None else hand_poses[k]
        )

        def distance_to_previous(a: npt.NDArray[np.float64]) -> float:
            return 0.0 if not chosen else float(np.linalg.norm(a[4:] - chosen[-1][4:]))

        best = min(
            configurations.values,
            key=lambda a: (_joint_range_violation(arm, a), distance_to_previous(a)),
        )
        chosen.append(best)
        is_out_of_reach.append(configurations.is_out_of_reach[0])
    return ArmInverseKinematics(np.array(chosen), np.array(is_out_of_reach))


def arm_configurations_at_knot_points(
    problem: VerticalPlaneProblem, knot_points: list[npt.NDArray[np.float64]]
) -> list[ArmInverseKinematics]:
    """Returns, for each arm of the problem, the configurations of
    arm_angle_values_from_inverse_kinematics at the knot points, one row per knot point.

    The knot points are ordered as in knot_point_values. Finger j's tip is at p + R x, where
    (p, R) is the object's pose and x finger j's position in the object's frame at the knot point.

    Raises ValueError if the problem has no arms.
    """
    if problem.arms is None:
        raise ValueError("The problem has no arms. Give a problem with arms.")
    num_arm_values = NUM_ARM_ANGLE_VALUES * problem.num_fingers
    hand_poses = (
        None
        if problem.hand is None
        # The hand's pose is the 4 entries before the arms' entries.
        else np.array([z[-num_arm_values - 4 : -num_arm_values] for z in knot_points])
    )
    return [
        arm_angle_values_from_inverse_kinematics(
            arm,
            np.array([point_in_world(z[:4], z[4 + 2 * j : 6 + 2 * j]) for z in knot_points]),
            hand_poses,
        )
        for j, arm in enumerate(problem.arms)
    ]


def _joint_range_violation(arm: TwoLinkArm, a: npt.NDArray[np.float64]) -> float:
    """Returns the sum over the arm's joints of the angle in radians by which the joint is outside
    its range, for the arm's entries a. The ranges are arm.elbow_angle_range() for q₂ and, if
    given, arm.shoulder_angle_range for q₁. A joint at angle q with range [q⁻, q⁺] is outside it by
    max(0, |q − m| − δ), where m = (q⁻ + q⁺) / 2, δ = (q⁺ − q⁻) / 2 and q − m is taken in
    (−π, π]."""
    joint_ranges = [(a[6:8], arm.elbow_angle_range())]
    if arm.shoulder_angle_range is not None:
        joint_ranges.append((a[4:6], arm.shoulder_angle_range))
    violation = 0.0
    for (cos_q, sin_q), (lower, upper) in joint_ranges:
        middle, half_width = (lower + upper) / 2, (upper - lower) / 2
        offset = np.angle(np.exp(1j * (np.arctan2(sin_q, cos_q) - middle)))
        violation += max(0.0, abs(offset) - half_width)
    return violation


def add_finger_wall_constraint(
    prog: MathematicalProgram,
    wall: Wall,
    finger_radius: float,
    pose: npt.NDArray[np.object_],
    x: npt.NDArray[np.object_],
) -> None:
    """Adds w_x ≤ x_w − r for the finger at w = p + R x, where x_w is the wall's x and r the
    finger's radius."""
    finger_W = point_in_world(pose, x)
    prog.AddConstraint(finger_W[0] <= wall.x - finger_radius)


def _add_table_force_constraints(
    prog: MathematicalProgram, mu: float, sliding: int, force: npt.NDArray[np.object_]
) -> None:
    """Adds λ_n ≥ 0 and |λ_t| ≤ μ λ_n when sticking, or λ_t = −d μ λ_n when sliding in direction d."""
    tangential, normal = force
    prog.AddLinearConstraint(normal >= 0)
    prog.AddBoundingBoxConstraint(
        -TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, np.array([tangential, normal])
    )
    if sliding == 0:
        prog.AddLinearConstraint(tangential <= mu * normal)
        prog.AddLinearConstraint(-mu * normal <= tangential)
    else:
        prog.AddLinearEqualityConstraint(tangential + sliding * mu * normal == 0)


def _add_wall_force_constraints(
    prog: MathematicalProgram, mu: float, sliding: int, force: npt.NDArray[np.object_]
) -> None:
    """Adds λ_x ≤ 0 and |λ_z| ≤ −μ λ_x when sticking, or λ_z = d μ λ_x when sliding in direction d
    along z, for the force λ = (λ_x, λ_z) of the wall on a corner."""
    normal_component, tangential = force
    prog.AddLinearConstraint(normal_component <= 0)
    prog.AddBoundingBoxConstraint(-TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, force)
    if sliding == 0:
        prog.AddLinearConstraint(tangential <= -mu * normal_component)
        prog.AddLinearConstraint(mu * normal_component <= tangential)
    else:
        prog.AddLinearEqualityConstraint(tangential - sliding * mu * normal_component == 0)


def pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


def point_in_world(pose: npt.NDArray, point: npt.NDArray) -> npt.NDArray:
    """Returns p + R c, for a pose (p, cos θ, sin θ) with rotation R and a point c in the pose's
    frame."""
    p, cos_th, sin_th = pose[:2], pose[2], pose[3]
    return p + np.array([cos_th * point[0] - sin_th * point[1], sin_th * point[0] + cos_th * point[1]])
