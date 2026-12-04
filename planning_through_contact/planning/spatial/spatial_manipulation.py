"""A box on a table in 3D, moved by point fingers, with quasi-static force balance.

The world frame W has x and y horizontal and z up, and the table top is the plane z = 0. The object
frame B has its origin at the box's center of mass and its axes along the box's edges. The box has
half extents h = (h₀, h₁, h₂) and corners c = (±h₀, ±h₁, ±h₂) in B. Face 2a has the outward normal
+e_a and face 2a + 1 the outward normal −e_a, for a = 0, 1, 2. The pose is (p, R) with p ∈ R³ and
R ∈ R³ˣ³ as 9 variables, so corner c is at p + R c, which is linear in (p, R).

Rotations. R is in SO(3), with the quadratic equalities

    RᵀR = I,  RRᵀ = I,  rᵢ × rⱼ = r_k

where r₀, r₁, r₂ are the rows of R and (i, j, k) runs over the cyclic permutations of (0, 1, 2).
The row cross products imply det R = 1, and RRᵀ = I follows from RᵀR = I.

NOTE: RRᵀ = I is redundant in the nonconvex program but tightens the semidefinite relaxation.

Object states. The corners on the table are the corners that lie on every face of a set of faces:
one face when the box is flat on it, two adjacent faces when it pivots on their shared edge, and
three pairwise adjacent faces when it rests on their shared corner. A corner on the table is at
height 0, and every corner stays at or above height 0. The contacts stick, or, flat on a face, slide
in translation or slide while the box turns about z. When they stick, a corner on the table keeps
its x and y. When they slide in a direction d in W, one of ±e_x and ±e_y, each corner on the table
moves by a nonnegative multiple of d between consecutive knot points, so that

    dᵀ(cₖ₊₁ − cₖ) ≥ 0,   eᵀ(cₖ₊₁ − cₖ) = 0

where cₖ is the corner's position in W at knot point k and e is the horizontal unit vector
orthogonal to d. These hold at the four corners at height 0, also at the two beyond the edge of an
overhang, which move with the box. Flat on a face, R = R_z(θ) R₀ for a fixed R₀, and
eᵀ(cₖ₊₁ − cₖ) = 0 at the four corners fixes θ, so the box does not turn while it slides in d. When
the box slides while it turns, each corner on the table moves in its own horizontal direction, and its x and y are
free.

Table edge. Optionally, the table ends at a straight edge and covers x ≤ x_e. A corner on the table
then has x ≤ x_e. The box can also be flat on face i and overhang the edge: the four corners of face
i are at height 0, the two corners of the edge of faces i and j, for an adjacent face j, are beyond
the edge, x ≥ x_e, and the other two are on the table. The table then touches face i where x ≤ x_e,
a rectangle or trapezoid whose corners are the two corners on the table and the two points where
the edge line x = x_e crosses the face's edges from a corner on the table to a corner beyond. Each
crossing point is u(s) = c_near + s (c_far − c_near) in B, with s ∈ [0, 1] and (p + R u(s))_x = x_e,
which is bilinear in R and s. Finally, the box can be lifted, with no table contact. Lifted, every
corner stays at or above height 0, also beyond the edge.

NOTE: These states leave out real plans. A box flat on a face with one or three corners beyond the
edge has no state, so the box goes from flat on the table to an overhang only at a pose where the
two corners that go beyond the edge are both on it. A lifted corner beyond the edge cannot go below
the table top.

Table forces. Each corner on the table, and each crossing point of an overhang, gets a force
λ = (λ_x, λ_y, λ_z) in W. A force at a crossing point acts at u(s), so it enters the balance through
γ = Rᵀλ, a force in B with its own variables, and its torque u(s) × γ is bilinear in s and γ. Any
pressure over the part of face i on the table has the wrench of forces at the four corners of that
part, since a force f at a point y = Σ wₘ yₘ, a convex combination of the corners yₘ, has the
wrench of the forces wₘ f at them. When the contacts stick, λ is in the friction pyramid

    λ_z ≥ 0,   |λ_x| ≤ μ_T λ_z,   |λ_y| ≤ μ_T λ_z

where μ_T is the friction coefficient of the table. When they slide in d, every corner moves along
d, and Coulomb friction is opposite to the motion, on the boundary of the friction cone:

    λ_z ≥ 0,   (λ_x, λ_y) = −μ_T λ_z (d_x, d_y)

When the box slides while it turns, the friction at each corner is opposite to that corner's own
motion vₖ = cₖ₊₁ − cₖ, restricted to x and y, with magnitude μ_T λ_z:

    λ_x² + λ_y² = μ_T² λ_z²,   λ_x v_y − λ_y v_x = 0,   λ_x v_x + λ_y v_y ≤ 0

The first is quadratic in λ, and the other two are bilinear in λ and the poses at knot points k
and k + 1. With vₖ ≠ 0 they say
(λ_x, λ_y) = −μ_T λ_z vₖ / ‖vₖ‖, which is Coulomb friction at a point contact moving along vₖ.

NOTE: Point contacts at the corners on the table, each with Coulomb friction, approximate Coulomb
friction over the pressure distribution of the face. The friction opposes the corner's displacement vₖ to the next
knot point, not its velocity at knot point k. While the box turns, the two differ in direction by
about half the angle it turns between the knot points, so a motion with Coulomb friction against
the velocity at each knot point does not meet these constraints. A corner at rest, vₖ = 0, would by
Coulomb friction allow ‖(λ_x, λ_y)‖ < μ_T λ_z, which these constraints exclude.

Each component of λ is bounded by TABLE_FORCE_COMPONENT_BOUND in absolute value.

Force balance. With F and τ the summed force and torque of the fingers on the box, in B,

    F + Rᵀ(Σ_c λ_c + m g) + Σ_m γ_m = 0
    τ + Σ_c c × (Rᵀ λ_c) + Σ_m u(s_m) × γ_m = 0

where λ_c are the forces at the corners on the table, γ_m those at the crossing points m of an
overhang, and m g = (0, 0, −m g₀) the weight, which acts at the origin of B. Every product is of two
of the box's variables, and F and τ enter linearly.

Fingers. A finger is a sphere of radius r with center x in B. It is in contact with face i, or free
beyond face i, where nᵢ is the face's outward normal and the face lies in the plane nᵢᵀy = dᵢ. In
contact, the finger sticks: x is fixed over the segment, with nᵢᵀx = dᵢ + r and x within the face
along the face's two tangents t. Its force f in B lies in the friction pyramid of the face,

    −nᵢᵀf ≥ 0,   |tᵀf| ≤ μ_F (−nᵢᵀf)   for both tangents t

and it adds (x − r nᵢ) × f to τ. Free, nᵢᵀx ≥ dᵢ + r. A finger at w = p + R x in W stays above the
table top, w_z ≥ r, or, when its state says it is beyond the table's edge, w_x ≥ x_e + r. Both are
bilinear in R and x.

The box's position p and the position x of a free finger are bounded by the workspace half
width in each coordinate.

A trajectory has segments of n knot points, and consecutive segments share their boundary instant.
In every segment but the last, forces act at the first n − 1 knot points, so the forces at a shared
instant are those of the later segment. In the last segment, forces act at all n knot points, so the force balance holds at every knot
point of the trajectory, with one exception given below. The box is at rest at the last knot
point, so the table forces there are in the friction pyramid of a sticking contact, also when the
last segment's state slides. Table forces act there at the corners of the target pose that are at
height 0 and on the table, and, in an overhang, at the crossing points. The exception is a target
pose with a corner at height 0 beyond the table's edge and a last segment's state that does not
overhang. Then no forces act at the last knot point, as the state has no forces at the points
where the table's edge crosses the face.
"""

import itertools
import re
import time
from dataclasses import dataclass
from typing import Iterable, NamedTuple, Self

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SemidefiniteRelaxationOptions,
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
)
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    TABLE_FORCE_COMPONENT_BOUND,
    RelaxationMethod,
    RestrictionSolution,
    RoundingSolution,
    knot_points_equal_to_first,
    remove_dependent_linear_equalities,
    solve_with_snopt_and_ipopt,
)

# The corners (±1, ±1, ±1), to be scaled by the half extents.
CORNER_SIGNS = np.array(list(itertools.product([1.0, -1.0], repeat=3)))
STICKING = (0, 0, 0)
# The directions d in W in which the corners on the table can slide.
TABLE_SLIDING_DIRECTIONS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
# The value of ObjectState.sliding for a box that slides while it turns about z, with each corner
# on the table moving in its own horizontal direction.
SLIDING_WHILE_TURNING = (1, 1, 1)


@dataclass(frozen=True)
class DistanceToObjectCost:
    """The distance and the weight of a cost on a free finger's distance to the plane of a face.

    The cost is distance_to_object_weight with the finger's surface on the plane, and half of it
    with the finger's surface at distance distance_to_object from the plane. Both are positive, and
    distance_to_object_weight is 0.1 unless given.
    """

    distance_to_object: float
    distance_to_object_weight: float = 0.1

    def __post_init__(self) -> None:
        if self.distance_to_object <= 0 or self.distance_to_object_weight <= 0:
            raise ValueError(
                f"DistanceToObjectCost needs a positive distance_to_object and "
                f"distance_to_object_weight, and has {self.distance_to_object} and "
                f"{self.distance_to_object_weight}. Give positive values."
            )


@dataclass(frozen=True)
class SpatialManipulationProblem:
    """A box on a table in 3D, with fingers and quasi-static balance.

    Forces are in newtons. Positions are bounded by workspace_half_width in each coordinate. The cost
    weights multiply the squared terms of the cost between consecutive knot points: the box's
    displacement, ½‖ΔR‖²_F (which is ‖Δ(cos θ, sin θ)‖² for a rotation about one axis), each
    finger's displacement in B, and the finger and table forces.

    A finger's contact point stays at least contact_margin_from_face_ends from every edge of its
    face. Set to finger_radius, it keeps the whole finger within the face's edges. Unless
    allow_fingers_on_same_face, no two fingers are in contact with the same face in one segment.

    - allow_table_sliding: whether the box's states include flat on a face and sliding in each
      direction of TABLE_SLIDING_DIRECTIONS.
    - allow_table_sliding_while_turning: whether they include flat on a face and sliding while
      turning about z.
    - table_edge_x: the table covers x ≤ table_edge_x, or the whole plane z = 0 if None. With an
      edge, the box's states include flat on a face and overhanging the edge, sticking and, if
      allow_table_sliding, sliding along ±x, and lifted.
    - faces_in_object_states: if given, the box's states are only those whose faces and overhang
      face are all in faces_in_object_states.
    - finger_contact_faces: if given, the fingers touch only those faces.

    If distance_to_object_cost is not None, every free finger beyond a face has that cost at every
    knot point.
    """

    half_extents: npt.NDArray[np.float64]
    mass: float
    gravity: float
    table_friction_coeff: float
    num_fingers: int
    finger_radius: float
    finger_object_friction_coeff: float
    workspace_half_width: float
    object_displacement_weight: float
    rotation_change_weight: float
    finger_displacement_weight: float
    force_weight: float
    table_force_weight: float
    contact_margin_from_face_ends: float = 0.0
    allow_fingers_on_same_face: bool = False
    allow_table_sliding: bool = False
    allow_table_sliding_while_turning: bool = False
    table_edge_x: float | None = None
    faces_in_object_states: tuple[int, ...] | None = None
    finger_contact_faces: tuple[int, ...] | None = None
    distance_to_object_cost: DistanceToObjectCost | None = None

    def allows_contact_faces(self, contact_faces: Iterable[int | None]) -> bool:
        """Returns whether the fingers may touch contact_faces at the same time, where None marks
        a free finger. Unless allow_fingers_on_same_face, no two fingers touch the same face."""
        faces = [face for face in contact_faces if face is not None]
        return self.allow_fingers_on_same_face or len(faces) == len(set(faces))

    @property
    def corners(self) -> npt.NDArray[np.float64]:
        """Returns the 8 corners in B, one per row."""
        return CORNER_SIGNS * self.half_extents

    def face(self, i: int) -> tuple[npt.NDArray[np.float64], float, list[npt.NDArray[np.float64]]]:
        """Returns (nᵢ, dᵢ, tangents) of face i: its outward normal, its plane nᵢᵀy = dᵢ, and the
        unit vectors along its two edges."""
        axis, sign = i // 2, 1.0 - 2.0 * (i % 2)
        normal = sign * np.eye(3)[axis]
        tangents = [np.eye(3)[a] for a in range(3) if a != axis]
        return normal, float(self.half_extents[axis]), tangents

    def corners_on_faces(self, faces: tuple[int, ...]) -> list[int]:
        """Returns the indices of the corners that lie on every face in faces.

        Corner c is the entrywise product of s = CORNER_SIGNS[c] and the half extents h > 0. Let j
        be the axis of face i, so that face i has the normal nᵢ = ±𝐞ⱼ and the plane nᵢᵀy = hⱼ. Then
        the corner lies on face i exactly when nᵢᵀs = 1.
        """
        return [c for c, signs in enumerate(CORNER_SIGNS) if all(self.face(i)[0] @ signs == 1.0 for i in faces)]


class ObjectState(NamedTuple):
    """The box's contact with the table.

    - faces: the box is at height 0 with the corners that lie on every face in faces. One face when
      flat on it, two adjacent faces when pivoting on their shared edge, three pairwise adjacent
      faces when resting on their shared corner, and no face when lifted off the table.
    - sliding: the direction d in W in which the corners on the table slide, one of
      TABLE_SLIDING_DIRECTIONS, SLIDING_WHILE_TURNING when the box slides while it turns about z,
      or STICKING when they stick. Only flat states slide.
    - overhang_face: the face j whose edge with the face the box is flat on lies beyond the table's
      edge, or None when the box does not overhang.
    """

    faces: tuple[int, ...]
    sliding: tuple[int, int, int] = STICKING
    overhang_face: int | None = None

    def name(self) -> str:
        if not self.faces:
            return "lifted"
        kind = {1: "flat", 2: "pivot", 3: "corner"}[len(self.faces)]
        overhang = "" if self.overhang_face is None else f"_overhang_{self.overhang_face}"
        return f"{kind}_{'_'.join(str(i) for i in self.faces)}{overhang}{_sliding_name(self.sliding)}"

    @classmethod
    def from_name(cls, name: str) -> Self:
        """Returns the state whose name() is name, such as "flat_5_overhang_0_slide+x"."""
        if name == "lifted":
            return cls(())
        match = re.fullmatch(r"(?:flat|pivot|corner)((?:_\d)+)(?:_overhang_(\d))?(_slide_turn|_slide[+-][xyz])?", name)
        if match is None:
            raise ValueError(f"{name} is not the name of an object state, as ObjectState.name writes it.")
        faces, overhang_face, sliding = match.groups()
        state = cls(
            tuple(int(i) for i in faces[1:].split("_")),
            _sliding_from_name(sliding or ""),
            None if overhang_face is None else int(overhang_face),
        )
        if state.name() != name:
            raise ValueError(f"{name} is not the name of an object state, as ObjectState.name writes it.")
        return state


def corners_at_zero_height(problem: SpatialManipulationProblem, state: ObjectState) -> list[int]:
    """Returns the corners at height 0 in the state: those on every face of state.faces, and none
    when lifted."""
    return problem.corners_on_faces(state.faces) if state.faces else []


def corners_on_table(problem: SpatialManipulationProblem, state: ObjectState) -> list[int]:
    """Returns the corners that rest on the table and carry a table force: those at height 0, except
    the two corners beyond the edge when overhanging."""
    beyond = [] if state.overhang_face is None else problem.corners_on_faces((*state.faces, state.overhang_face))
    return [c for c in corners_at_zero_height(problem, state) if c not in beyond]


def overhang_crossing_edges(problem: SpatialManipulationProblem, state: ObjectState) -> list[tuple[int, int]]:
    """Returns, for an overhanging state, the two edges of the face the box is flat on that cross
    the table's edge, each as (corner on the table, corner beyond the edge), and no edge otherwise.

    Flat on face i and overhanging with face j, these are the edges of face i with the two faces k
    whose normals are on the axis of neither i nor j. Face j′, opposite j, has the corner on the table and face j the corner beyond.
    """
    if state.overhang_face is None:
        return []
    (i,), j = state.faces, state.overhang_face
    # j ^ 1 is the face opposite j, as faces 2a and 2a + 1 have opposite normals on axis a.
    third_axis = 3 - i // 2 - j // 2
    return [
        (problem.corners_on_faces((i, k, j ^ 1))[0], problem.corners_on_faces((i, k, j))[0])
        for k in (2 * third_axis, 2 * third_axis + 1)
    ]


def _sliding_from_name(name: str) -> tuple[int, int, int]:
    """Returns the sliding direction whose _sliding_name is name."""
    if name == "":
        return STICKING
    if name == "_slide_turn":
        return SLIDING_WHILE_TURNING
    direction = [0, 0, 0]
    direction["xyz".index(name[-1])] = 1 if name[-2] == "+" else -1
    return (direction[0], direction[1], direction[2])


def _sliding_name(direction: tuple[int, int, int]) -> str:
    """Returns "" for sticking, "_slide_turn" for sliding while turning, and otherwise "_slide" and
    the direction, such as "_slide-x"."""
    if direction == STICKING:
        return ""
    if direction == SLIDING_WHILE_TURNING:
        return "_slide_turn"
    axis = int(np.flatnonzero(direction)[0])
    return f"_slide{'+' if direction[axis] > 0 else '-'}{'xyz'[axis]}"


class ObjectSegmentVariables(NamedTuple):
    """The box's variables at the n knot points of a segment.

    - poses has rows (p, R) with R flattened row by row.
    - table_forces[k, c] is the force of the table on corner c in W at knot point k. It is a
      decision variable when forces act at k and corner c rests on the table at k, and 0 otherwise.
    - finger_forces and finger_torques hold F and τ in B, or 0 when no forces act at k.
    - For the two crossing edges e of an overhang, as overhang_crossing_edges orders them,
      edge_fractions[k, e] is s, edge_forces[k, e] the force λ in W at the crossing point and
      edge_forces_in_B[k, e] the same force γ = Rᵀλ in B, each 0 when the box does not overhang or
      no forces act at k.

    A force that does not act is the number 0, and a force that acts holds decision variables.
    """

    poses: npt.NDArray[np.object_]
    table_forces: npt.NDArray[np.object_]
    finger_forces: npt.NDArray[np.object_]
    finger_torques: npt.NDArray[np.object_]
    edge_fractions: npt.NDArray[np.object_]
    edge_forces: npt.NDArray[np.object_]
    edge_forces_in_B: npt.NDArray[np.object_]

    def edge_values(self, k: int) -> npt.NDArray[np.object_]:
        """Returns (s₀, s₁, λ_e₀, λ_e₁, γ₀, γ₁) at knot point k, where s_e, λ_e and γ_e are s, λ
        and γ of crossing edge e."""
        return np.concatenate([self.edge_fractions[k], self.edge_forces[k].flatten(), self.edge_forces_in_B[k].flatten()])

    # TODO: share knot_points_with_forces and corners_with_table_forces with the
    # ObjectSegmentVariables of vertical_plane_manipulation.
    @property
    def knot_points_with_forces(self) -> range:
        """Returns the knot points at which forces act: all n if F at the last knot point is a
        decision variable, and the first n − 1 otherwise."""
        n = len(self.poses)
        return range(n if isinstance(self.finger_forces[-1][0], Variable) else n - 1)

    def corners_with_table_forces(self, k: int) -> list[int]:
        """Returns the corners with a table force at knot point k."""
        return [c for c, force in enumerate(self.table_forces[k]) if isinstance(force[0], Variable)]


def pose_values(p: npt.NDArray[np.float64], R: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns (p, R) with R flattened row by row."""
    return np.concatenate([p, R.flatten()])


def knot_point_values(
    pose: npt.NDArray[np.float64],
    finger_positions: npt.NDArray[np.float64],
    finger_forces: npt.NDArray[np.float64],
    table_forces: npt.NDArray[np.float64],
    edge_values: npt.NDArray,
) -> npt.NDArray[np.float64]:
    """Returns (p, R, x₀, …, f₀, …, λ₀, …, λ₇) followed by edge_values, with R flattened row by row
    and one λ per corner, 0 when the corner is not on the table. edge_values is empty without a
    table edge, and otherwise ObjectSegmentVariables.edge_values."""
    return np.concatenate(
        [pose, finger_positions.flatten(), finger_forces.flatten(), table_forces.flatten(), edge_values]
    )


def object_edge_values(
    problem: SpatialManipulationProblem, variables: ObjectSegmentVariables, k: int
) -> npt.NDArray:
    """Returns variables.edge_values(k) with a table edge, and no entries without one."""
    return np.zeros(0) if problem.table_edge_x is None else variables.edge_values(k)


def nearest_rotation(R: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the rotation Q nearest to R in the Frobenius norm.

    With R = U Σ Vᵀ, Q = U diag(1, 1, det(U Vᵀ)) Vᵀ.
    """
    U, _, Vt = np.linalg.svd(R)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def distance_to_rotation(R: npt.NDArray[np.float64]) -> float:
    """Returns ‖R − Q‖_F for Q the rotation nearest to R in the Frobenius norm."""
    return float(np.linalg.norm(R - nearest_rotation(R)))


def add_object_segment_variables(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    state: ObjectState,
    n: int,
    corners_on_table_at_last_knot_point: list[int] | None,
) -> ObjectSegmentVariables:
    """Returns new variables for the box over a segment of n knot points, with F and τ.

    Forces act at the first n − 1 knot points, with table forces at the corners of corners_on_table
    and at the crossing points of an overhang. If corners_on_table_at_last_knot_point is given,
    forces also act at the last knot point, with table forces at those corners and at the crossing
    points of an overhang.
    """
    with_forces_at_last_knot_point = corners_on_table_at_last_knot_point is not None
    num_knot_points_with_forces = n if with_forces_at_last_knot_point else n - 1
    table_forces = np.zeros((n, len(problem.corners), 3), dtype=object)
    edge_fractions = np.zeros((n, 2), dtype=object)
    edge_forces = np.zeros((n, 2, 3), dtype=object)
    edge_forces_in_B = np.zeros((n, 2, 3), dtype=object)
    for k in range(num_knot_points_with_forces):
        on_table = (
            corners_on_table_at_last_knot_point
            if k == n - 1 and corners_on_table_at_last_knot_point is not None
            else corners_on_table(problem, state)
        )
        for c in on_table:
            table_forces[k, c] = prog.NewContinuousVariables(3, f"lambda_{k}_{c}")
        for e, _ in enumerate(overhang_crossing_edges(problem, state)):
            edge_fractions[k, e] = prog.NewContinuousVariables(1, f"s_{k}_{e}")[0]
            edge_forces[k, e] = prog.NewContinuousVariables(3, f"lambda_edge_{k}_{e}")
            edge_forces_in_B[k, e] = prog.NewContinuousVariables(3, f"gamma_{k}_{e}")
    no_forces = np.zeros((n - num_knot_points_with_forces, 3))
    return ObjectSegmentVariables(
        poses=prog.NewContinuousVariables(n, 12, "pose"),
        table_forces=table_forces,
        finger_forces=np.vstack([prog.NewContinuousVariables(num_knot_points_with_forces, 3, "F"), no_forces]),
        finger_torques=np.vstack([prog.NewContinuousVariables(num_knot_points_with_forces, 3, "tau"), no_forces]),
        edge_fractions=edge_fractions,
        edge_forces=edge_forces,
        edge_forces_in_B=edge_forces_in_B,
    )


def add_rotation_constraints(prog: MathematicalProgram, R: npt.NDArray[np.object_]) -> None:
    """Adds RᵀR = I, RRᵀ = I and rᵢ × rⱼ = r_k on R, for its rows r₀, r₁, r₂ and every cyclic
    permutation (i, j, k) of (0, 1, 2), and −1 ≤ R ≤ 1 entrywise."""
    prog.AddBoundingBoxConstraint(-1, 1, R.flatten())
    for product in [R.T @ R, R @ R.T]:
        for i, j in zip(*np.triu_indices(3)):
            prog.AddConstraint(product[i, j] == float(i == j))
    for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        for row in cross(R[i], R[j]) - R[k]:
            prog.AddConstraint(row == 0)


def add_orientation_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, state: ObjectState, R: npt.NDArray[np.object_]
) -> None:
    """Adds the linear constraints on R that hold for every pose of the state.

    Let e_z be the world's vertical axis, r = Rᵀe_z the row of R that gives heights, nᵢ the outward
    normal of face i in the box's frame B, and hᵢ the box's half extent along nᵢ. Then
    (R nᵢ)_z = nᵢᵀr. Every face i of the state has nᵢᵀr ≤ 0, since a corner on the table, moved by 2hᵢ
    along −nᵢ, is a corner of the box at height −2hᵢ nᵢᵀr ≥ 0. The faces of the state are on
    distinct axes, and r is orthogonal to each axis that no face of the state is on, since that axis
    runs along an edge on the table. Then Σᵢ (nᵢᵀr)² = ‖r‖² = 1 over the state's faces.

    - Flat on face i, nᵢᵀr = −1, so R nᵢ = −e_z and r = −nᵢ. These are added as equalities.
    - Pivoting or on a corner, Σᵢ nᵢᵀr ≤ −1 over the state's faces, since numbers in [−1, 0]
      whose squares sum to 1 sum to at most −1.

    Lifted, the state has no faces and no constraint is added.

    NOTE: The relaxation does not imply these constraints from RᵀR = I and the corner heights.
    """
    if not state.faces:
        return
    normals = [problem.face(i)[0] for i in state.faces]
    r = R[2]
    if len(state.faces) == 1:
        normal = normals[0]
        prog.AddLinearEqualityConstraint(R @ normal, -np.eye(3)[2])
        prog.AddLinearEqualityConstraint(r + normal, np.zeros(3))
    else:
        prog.AddLinearConstraint(sum(normal @ r for normal in normals) <= -1)


# Distance in metres from height 0, and past the table's edge, within which a corner is on the table.
CORNER_ON_TABLE_TOLERANCE = 1e-9
# Largest |(RᵀR − I)_ij| at which _is_rotation counts R as a rotation.
ROTATION_TOLERANCE = 1e-9


def corners_on_table_at_pose(problem: SpatialManipulationProblem, pose: npt.NDArray[np.float64]) -> list[int]:
    """Returns the corners within CORNER_ON_TABLE_TOLERANCE of height 0 at the pose pose = (p, R),
    where p is the box's position and R its rotation, flattened row by row. With a table edge at
    x_e, a corner also needs x ≤ x_e + CORNER_ON_TABLE_TOLERANCE."""
    edge_x = np.inf if problem.table_edge_x is None else problem.table_edge_x
    return [
        c
        for c in _corners_at_zero_height_at_pose(problem, pose)
        if point_in_world(pose, problem.corners[c])[0] <= edge_x + CORNER_ON_TABLE_TOLERANCE
    ]


def _corners_at_zero_height_at_pose(problem: SpatialManipulationProblem, pose: npt.NDArray[np.float64]) -> list[int]:
    """Returns the corners within CORNER_ON_TABLE_TOLERANCE of height 0 at the pose pose = (p, R)."""
    return [
        c
        for c, corner in enumerate(problem.corners)
        if abs(point_in_world(pose, corner)[2]) <= CORNER_ON_TABLE_TOLERANCE
    ]


def corners_on_table_at_last_knot_point(
    problem: SpatialManipulationProblem, state: ObjectState, pose: npt.NDArray[np.float64]
) -> list[int] | None:
    """Returns the corners with a table force at the last knot point of the last segment, where the
    box in the state has the pose pose = (p, R): those of corners_on_table_at_pose. Returns None, for
    no forces at that knot point, when the state does not overhang and a corner within
    CORNER_ON_TABLE_TOLERANCE of height 0 is beyond the table's edge. In that case the table also
    supports the face where the table's edge crosses it, and only an overhanging state has forces
    there.
    """
    on_table = corners_on_table_at_pose(problem, pose)
    at_zero_height = _corners_at_zero_height_at_pose(problem, pose)
    if state.overhang_face is None and len(on_table) < len(at_zero_height):
        return None
    return on_table


def add_object_pose_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, state: ObjectState, pose: npt.NDArray[np.object_]
) -> None:
    """Adds the state's constraints on one pose (p, R): those of add_orientation_constraints, height
    0 for each corner of corners_at_zero_height, and height at least 0 for every other corner. With
    a table edge at x_e, also x ≤ x_e for each corner on the table and x ≥ x_e for each corner
    beyond the edge of an overhang."""
    p, R = pose[:3], pose[3:].reshape(3, 3)
    add_orientation_constraints(prog, problem, state, R)
    at_zero_height = corners_at_zero_height(problem, state)
    for c, corner in enumerate(problem.corners):
        height = (p + R @ corner)[2]
        if c in at_zero_height:
            prog.AddLinearEqualityConstraint(height == 0)
        else:
            prog.AddLinearConstraint(height >= 0)
    if problem.table_edge_x is None:
        return
    for c in corners_on_table(problem, state):
        prog.AddLinearConstraint((p + R @ problem.corners[c])[0] <= problem.table_edge_x)
    for _, c in overhang_crossing_edges(problem, state):
        prog.AddLinearConstraint((p + R @ problem.corners[c])[0] >= problem.table_edge_x)


def add_object_knot_point_pose_constraints(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    state: ObjectState,
    pose: npt.NDArray[np.object_],
    omit_redundant_equalities: bool,
) -> None:
    """Adds the constraints of add_object_segment_constraints on the pose (p, R) of one knot point:
    −w ≤ p ≤ w, with w the workspace half width, those of add_object_pose_constraints, and those of
    add_rotation_constraints on R, or only −1 ≤ R ≤ 1 entrywise if omit_redundant_equalities."""
    R = pose[3:].reshape(3, 3)
    if omit_redundant_equalities:
        prog.AddBoundingBoxConstraint(-1, 1, R.flatten())
    else:
        add_rotation_constraints(prog, R)
    prog.AddBoundingBoxConstraint(-problem.workspace_half_width, problem.workspace_half_width, pose[:3])
    add_object_pose_constraints(prog, problem, state, pose)


def add_object_segment_constraints(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    state: ObjectState,
    variables: ObjectSegmentVariables,
    omit_redundant_equalities: bool = False,
) -> None:
    """Adds the box's constraints and cost of the state, with F and τ as given in variables. The
    force balance holds at each knot point k of variables.knot_points_with_forces, with table
    forces at the corners that variables.corners_with_table_forces(k) returns. Unless
    omit_redundant_equalities, every pose gets the constraints of add_rotation_constraints. With
    omit_redundant_equalities, the R of every pose gets only −1 ≤ R ≤ 1 entrywise.

    The table forces of a sliding state are those of its sliding at every knot point but the last.
    At the last knot point, when forces act there, the box is at rest, so the table forces there are
    in the friction pyramid of a sticking contact.

    Overhanging, the forces at the crossing points get the constraints of the corners on the table,
    with γ = Rᵀλ, s ∈ [0, 1] and (p + R u(s))_x = x_e, where u(s) = c_near + s (c_far − c_near) for
    the crossing edge (c_near, c_far) and x_e is the table's edge, and the bound of
    _add_crossing_point_constraints on γ, which every Rᵀλ meets.

    Raises ValueError if the state slides and is not flat on a face, or slides in a direction not in
    TABLE_SLIDING_DIRECTIONS and not SLIDING_WHILE_TURNING, or overhangs and slides while turning,
    or overhangs without a table edge.
    """
    sliding_values = (*TABLE_SLIDING_DIRECTIONS, SLIDING_WHILE_TURNING)
    if state.sliding != STICKING and (len(state.faces) != 1 or state.sliding not in sliding_values):
        raise ValueError(
            f"{state} slides in {state.sliding}. Only a state flat on one face slides, in a direction of "
            "TABLE_SLIDING_DIRECTIONS or as SLIDING_WHILE_TURNING. Use STICKING for the other states."
        )
    if state.overhang_face is not None and (problem.table_edge_x is None or state.sliding == SLIDING_WHILE_TURNING):
        raise ValueError(
            f"{state} overhangs, which needs a table edge and sticking or sliding in a direction of "
            "TABLE_SLIDING_DIRECTIONS. Set the problem's table_edge_x or change the state's sliding."
        )
    n = len(variables.poses)
    crossing_edges = overhang_crossing_edges(problem, state)
    weight = np.array([0.0, 0.0, -problem.mass * problem.gravity])
    for k, pose in enumerate(variables.poses):
        R = pose[3:].reshape(3, 3)
        add_object_knot_point_pose_constraints(prog, problem, state, pose, omit_redundant_equalities)
        if k not in variables.knot_points_with_forces:
            continue
        with_table_force = variables.corners_with_table_forces(k)
        # The box is at rest at the last knot point, so its contacts with the table stick there.
        sliding = STICKING if k == n - 1 else state.sliding
        total_table_force = sum((variables.table_forces[k, c] for c in with_table_force), np.zeros(3))
        total_edge_force = sum((variables.edge_forces_in_B[k, e] for e, _ in enumerate(crossing_edges)), np.zeros(3))
        for row in variables.finger_forces[k] + R.T @ (total_table_force + weight) + total_edge_force:
            prog.AddConstraint(row == 0)
        table_torque = sum(
            (cross(problem.corners[c], R.T @ variables.table_forces[k, c]) for c in with_table_force), np.zeros(3)
        )
        crossing_points = [
            problem.corners[near] + variables.edge_fractions[k, e] * (problem.corners[far] - problem.corners[near])
            for e, (near, far) in enumerate(crossing_edges)
        ]
        edge_torque = sum(
            (cross(u, variables.edge_forces_in_B[k, e]) for e, u in enumerate(crossing_points)), np.zeros(3)
        )
        for row in variables.finger_torques[k] + table_torque + edge_torque:
            prog.AddConstraint(row == 0)
        for e, u in enumerate(crossing_points):
            _add_crossing_point_constraints(
                prog,
                problem,
                sliding,
                pose,
                u,
                variables.edge_fractions[k, e],
                variables.edge_forces[k, e],
                variables.edge_forces_in_B[k, e],
            )
        for c in with_table_force:
            force = variables.table_forces[k, c]
            if sliding == SLIDING_WHILE_TURNING:
                change = point_in_world(variables.poses[k + 1], problem.corners[c]) - point_in_world(pose, problem.corners[c])
                _add_friction_opposite_to_motion(prog, problem.table_friction_coeff, force, change)
            else:
                _add_table_force_constraints(prog, problem.table_friction_coeff, sliding, force)

    corners_with_motion_constraints = (
        [] if state.sliding == SLIDING_WHILE_TURNING else corners_at_zero_height(problem, state)
    )
    for pose, next_pose in zip(variables.poses[:-1], variables.poses[1:]):
        for c in corners_with_motion_constraints:
            corner = problem.corners[c]
            change = point_in_world(next_pose, corner) - point_in_world(pose, corner)
            _add_corner_motion_constraints(prog, state.sliding, change)
        displacement = next_pose[:3] - pose[:3]
        rotation_change = next_pose[3:] - pose[3:]
        prog.AddQuadraticCost(
            problem.object_displacement_weight * (displacement @ displacement)
            + 0.5 * problem.rotation_change_weight * (rotation_change @ rotation_change),
            is_convex=True,
        )
    table_forces = np.array(
        [
            f
            for k in variables.knot_points_with_forces
            for c in variables.corners_with_table_forces(k)
            for f in variables.table_forces[k, c]
        ]
        + [
            f
            for k in variables.knot_points_with_forces
            for e, _ in enumerate(crossing_edges)
            for f in variables.edge_forces[k, e]
        ]
    )
    if len(table_forces):
        prog.AddQuadraticCost(problem.table_force_weight * (table_forces @ table_forces), is_convex=True)


def _add_crossing_point_constraints(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    sliding: tuple[int, int, int],
    pose: npt.NDArray[np.object_],
    u: npt.NDArray[np.object_],
    fraction: Variable,
    force: npt.NDArray[np.object_],
    force_in_B: npt.NDArray[np.object_],
) -> None:
    """Adds, for the crossing point u = u(s) in B at the pose (p, R), with s = fraction and its
    force λ = force in W and γ = force_in_B in B, the constraints on λ of
    _add_table_force_constraints, γ = Rᵀλ with each component of γ at most
    √3 TABLE_FORCE_COMPONENT_BOUND in absolute value, s ∈ [0, 1] and (p + R u)_x = x_e, where x_e is
    the table's edge."""
    assert problem.table_edge_x is not None
    R = pose[3:].reshape(3, 3)
    _add_table_force_constraints(prog, problem.table_friction_coeff, sliding, force)
    bound = np.sqrt(3) * TABLE_FORCE_COMPONENT_BOUND
    prog.AddBoundingBoxConstraint(-bound, bound, force_in_B)
    for row in force_in_B - R.T @ force:
        prog.AddConstraint(row == 0)
    prog.AddBoundingBoxConstraint(0.0, 1.0, fraction)
    prog.AddConstraint(point_in_world(pose, u)[0] == problem.table_edge_x)


def solve_state_sequence_restriction(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    relaxation_method: RelaxationMethod,
    num_mosek_threads: int,
) -> tuple[RestrictionSolution, MathematicalProgram, MathematicalProgramResult]:
    """Solves the semidefinite relaxation of the program of solve_state_sequence_with_snopt.

    The relaxation has one moment matrix per segment and pair of consecutive knot points, over all
    the variables of those knot points, and the products of linear constraints that
    relaxation_method names. Also returns the relaxation and Mosek's result, from which the second
    moments can be read.
    """
    build_start = time.time()
    prog, segments, entries = _build_state_sequence_program(
        problem,
        object_states,
        finger_states,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
    )

    def knot_point_variables(
        obj: ObjectSegmentVariables, xs: npt.NDArray[np.object_], fs: npt.NDArray[np.object_], k: int
    ) -> list[Variable]:
        knot_entries = np.concatenate(
            [
                knot_point_values(
                    obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], object_edge_values(problem, obj, k)
                ),
                obj.finger_forces[k],
                obj.finger_torques[k],
            ]
        )
        return [e for e in knot_entries if isinstance(e, Variable)]

    variable_groups = [
        Variables(knot_point_variables(obj, xs, fs, k) + knot_point_variables(obj, xs, fs, k + 1))
        for obj, xs, fs in segments
        for k in range(n - 1)
    ]
    # TODO: share the building and solving of the relaxation with solve_state_sequence_restriction
    # of vertical_plane_manipulation, once a helper there is public.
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
    solution = RestrictionSolution(
        result.get_optimal_cost(),
        result.is_success(),
        result.get_solver_details().optimizer_time,
        build_wall_time,
        solve_wall_time,
        [_evaluate(result, knot) for knot in entries],
    )
    return solution, relaxation, result


def solve_state_sequence_with_snopt(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    initial_guess: list[npt.NDArray[np.float64]],
    omit_redundant_equalities: bool = True,
    with_ipopt: bool = True,
) -> RoundingSolution:
    """Solves the nonconvex program of one object state and one state per finger per segment.

    Consecutive segments share the pose and finger positions at their shared instant. The first
    instant has initial_pose and initial_finger_positions, and the last has target_pose, both
    ordered as pose_values. initial_guess has one entry per segment and knot point, ordered as
    knot_point_values.

    With omit_redundant_equalities, the program is that of _build_state_sequence_program with
    omit_redundant_equalities, which has the same feasible set. With with_ipopt, Ipopt also solves
    the program from the same guess as SNOPT when its linear constraints have a solution. The plan
    is the solution of lowest cost among the solves that succeed, or SNOPT's when none does, and
    the wall time is the sum over the solves.
    """
    prog, _, entries = _build_state_sequence_program(
        problem,
        object_states,
        finger_states,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        omit_redundant_equalities=omit_redundant_equalities,
    )
    # TODO: share the initial guess with solve_state_sequence_with_snopt of
    # vertical_plane_manipulation, once a helper there is public.
    guess = np.zeros(prog.num_vars())
    for knot_entries, values in zip(entries, initial_guess):
        for entry, value in zip(knot_entries, values):
            if isinstance(entry, Variable):
                guess[prog.FindDecisionVariableIndex(entry)] = value
    # The rotated Lorentz cones of prog are those of add_distance_to_object_cost, [s; b; 1] with the
    # slack s. Each s starts at 1 / b, the smallest value its cone allows at the guess. Started at
    # 0, SNOPT can return success at a point that is not a local minimum, with the free fingers on
    # their faces.
    for binding in prog.rotated_lorentz_cone_constraints():
        A = binding.evaluator().A().toarray()
        indices = [prog.FindDecisionVariableIndex(v) for v in binding.variables()]
        b = A[1] @ guess[indices] + binding.evaluator().b()[1]
        if b > 0:
            guess[indices[np.flatnonzero(A[0])[0]]] = 1 / b
    result, runs = solve_with_snopt_and_ipopt(prog, guess, with_ipopt)
    knot_points = [_evaluate(result, knot) for knot in entries]
    return RoundingSolution(
        result.get_optimal_cost(),
        result.is_success(),
        sum(run.wall_time for run in runs),
        knot_points,
        solver=result.get_solver_id().name(),
        solver_runs=runs,
    )


def _build_state_sequence_program(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    omit_redundant_equalities: bool = False,
) -> tuple[
    MathematicalProgram,
    list[tuple[ObjectSegmentVariables, npt.NDArray[np.object_], npt.NDArray[np.object_]]],
    list[npt.NDArray[np.object_]],
]:
    """Returns the nonconvex program of a state sequence, its segments, and its knot point entries
    ordered as knot_point_values, one per segment and knot point. In the last segment, forces act
    at the first n − 1 knot points, and also at the last unless corners_on_table_at_last_knot_point
    returns None for the segment's state and target_pose. Table forces act there at the corners it
    returns.

    With omit_redundant_equalities, the program has the same feasible set without the equality
    constraints that its other constraints imply. Let R_{s,k} be the R at knot point k of segment s.

    - The rotations get −1 ≤ R ≤ 1 entrywise and the constraints of
      _add_rotation_constraints_without_redundant_equalities in place of add_rotation_constraints.
    - remove_dependent_linear_equalities removes each linear equality row that the rows before it
      imply. The rows are in this order: the rows that join consecutive segments and fix the first
      and last instants, then the rows of the segments, then the rows R_{s,k} = R_{s,k−1}.

    Raises ValueError if the problem does not allow the contact faces of the fingers in a segment,
    as SpatialManipulationProblem.allows_contact_faces says.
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
                corners_on_table_at_last_knot_point(problem, object_state, target_pose)
                if s == len(object_states) - 1
                else None
            ),
            omit_redundant_equalities=omit_redundant_equalities,
        )
        for s, (object_state, fingers) in enumerate(zip(object_states, finger_states))
    ]
    if omit_redundant_equalities:
        _add_rotation_constraints_without_redundant_equalities(
            prog, problem, [obj for obj, _, _ in segments], object_states, initial_pose, target_pose
        )
    num_before_joints = len(prog.linear_equality_constraints())
    for (obj, xs, _), (next_obj, next_xs, _) in zip(segments[:-1], segments[1:]):
        prog.AddLinearEqualityConstraint(next_obj.poses[0] - obj.poses[-1], np.zeros(12))
        for x, next_x in zip(xs, next_xs):
            prog.AddLinearEqualityConstraint(next_x[0] - x[-1], np.zeros(3))
    prog.AddLinearEqualityConstraint(segments[0][0].poses[0], initial_pose)
    for x, initial_x in zip(segments[0][1], initial_finger_positions):
        prog.AddLinearEqualityConstraint(x[0], initial_x)
    prog.AddLinearEqualityConstraint(segments[-1][0].poses[-1], target_pose)
    if omit_redundant_equalities:
        linear = list(prog.linear_equality_constraints())
        remove_dependent_linear_equalities(prog, linear[num_before_joints:] + linear[:num_before_joints])
    entries = [
        knot_point_values(obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], object_edge_values(problem, obj, k))
        for obj, xs, fs in segments
        for k in range(n)
    ]
    return prog, segments, entries


def _add_rotation_constraints_without_redundant_equalities(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    segments: list[ObjectSegmentVariables],
    object_states: list[ObjectState],
    initial_pose: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
) -> None:
    """Adds constraints that make the matrix R of every pose of segments a rotation, leaving out the
    quadratic equalities that the other constraints of the program imply. Let n be the number of
    knot points of a segment, R_{s,k} the matrix R at knot point k of segment s, and e_a the a-th
    standard basis vector. Each R_{s,k} gets

    - only R_{s,k} = R_{s,k−1} when k ≥ 1 and the state of segment s is flat on one face and its
      sliding is not SLIDING_WHILE_TURNING
    - nothing when k = 0 and s ≥ 1, since R_{s,0} = R_{s−1,n−1} by the joint of the segments
    - nothing when the joints, the equalities R_{s,k} = R_{s,k−1} and the constraint that fixes the
      first or the last pose make R_{s,k} equal to the R of initial_pose or of target_pose, and
      _is_rotation holds for that R
    - the constraints of _add_rotation_constraints_without_implied_entries otherwise, with

          fixed_column = a       when the state of segment s, or at k = n − 1 that of segment
                                 s + 1, is flat on a face with outward normal ±e_a
          unit_norm_column = d   when k ≥ 1 and the state of segment s sticks and pivots on an
                                 edge along axis d

    For a state flat on face i with outward normal nᵢ = ±e_a, add_orientation_constraints gives
    R nᵢ = −e_z and Rᵀe_z = −nᵢ. So column a of R equals ∓e_z, (RᵀR)_aa = 1, and
    (RᵀR)_ab = ∓(Rᵀe_z)_b = 0 for b ≠ a.

    A flat state whose sliding is not SLIDING_WHILE_TURNING has R_{s,k} = R_{s,k−1} for k ≥ 1. Its
    corners of face i keep their x and y when it sticks, and their coordinate along the horizontal
    direction orthogonal to the sliding when it slides. This makes both horizontal rows of R_{s,k},
    or the one orthogonal to the sliding, equal to those of R_{s,k−1}. The row Rᵀe_z = −nᵢ is the
    same at both too. When both are in SO(3), each row is the cross product of the other two, so
    R_{s,k} = R_{s,k−1}.

    A sticking state that pivots on the edge from corner c₁ to corner c₂ = c₁ + 2h_d e_d, with h_d
    the half extent along axis d, keeps both corners at height 0 and fixed in x and y. So
    R_{s,k}(c₂ − c₁) = R_{s,k−1}(c₂ − c₁). This linear equality makes column d of R_{s,k} equal to
    column d of R_{s,k−1}, and that column has unit norm.
    """
    n = len(segments[0].poses)
    # keeps_rotation[s][k] says whether R_{s,k} = R_{s,k−1}, for k ≥ 1.
    keeps_rotation = [
        [k >= 1 and len(state.faces) == 1 and state.sliding != SLIDING_WHILE_TURNING for k in range(n)]
        for state in object_states
    ]
    knots = [(s, k) for s in range(len(segments)) for k in range(n)]
    equal_to_initial = knot_points_equal_to_first(knots, keeps_rotation)
    equal_to_target = knot_points_equal_to_first(knots[::-1], keeps_rotation)
    for s, (obj, state) in enumerate(zip(segments, object_states)):
        for k, pose in enumerate(obj.poses):
            if keeps_rotation[s][k]:
                for entry, previous_entry in zip(pose[3:], obj.poses[k - 1][3:]):
                    prog.AddLinearEqualityConstraint(entry == previous_entry)
            is_fixed = ((s, k) in equal_to_initial and _is_rotation(initial_pose[3:].reshape(3, 3))) or (
                (s, k) in equal_to_target and _is_rotation(target_pose[3:].reshape(3, 3))
            )
            if (k == 0 and s >= 1) or keeps_rotation[s][k] or is_fixed:
                continue
            states_at_pose = [state] + ([object_states[s + 1]] if k == n - 1 and s + 1 < len(segments) else [])
            flat_states = [state_at_pose for state_at_pose in states_at_pose if len(state_at_pose.faces) == 1]
            fixed_column = _face_axis(problem, flat_states[0].faces[0]) if flat_states else None
            is_sticking_pivot = len(state.faces) == 2 and state.sliding == STICKING
            # The axes of the two faces and of their edge are 0, 1 and 2 in some order.
            unit_norm_column = (
                3 - sum(_face_axis(problem, face) for face in state.faces) if is_sticking_pivot and k >= 1 else None
            )
            _add_rotation_constraints_without_implied_entries(prog, pose[3:].reshape(3, 3), fixed_column, unit_norm_column)


def _face_axis(problem: SpatialManipulationProblem, face: int) -> int:
    """Returns the axis a, in 0, 1, 2, along which the outward normal of the face lies."""
    return int(np.argmax(np.abs(problem.face(face)[0])))


def _add_rotation_constraints_without_implied_entries(
    prog: MathematicalProgram, R: npt.NDArray[np.object_], fixed_column: int | None, unit_norm_column: int | None
) -> None:
    """Adds (RᵀR)_ij = δ_ij for i ≤ j and det R ≥ 0, with δ_ij = 1 if i = j and 0 otherwise, and
    det R = r₀ · (r₁ × r₂) for the rows r₀, r₁, r₂ of R. It leaves out the entries with i or j equal
    to fixed_column, and the entry (d, d) for d = unit_norm_column, when they are given.

    These constraints and (RᵀR)_ij = δ_ij for the left-out entries hold if and only if R ∈ SO(3),
    since RᵀR = I gives det R = ±1.
    """
    product = R.T @ R
    for i, j in zip(*np.triu_indices(3)):
        if fixed_column not in (i, j) and not i == j == unit_norm_column:
            prog.AddConstraint(product[i, j] == float(i == j))
    prog.AddConstraint(R[0] @ cross(R[1], R[2]) >= 0)


def _is_rotation(R: npt.NDArray[np.float64]) -> bool:
    """Returns whether RᵀR = I to within ROTATION_TOLERANCE in each entry and det R > 0."""
    return bool(np.max(np.abs(R.T @ R - np.eye(3))) <= ROTATION_TOLERANCE and np.linalg.det(R) > 0)


def _add_segment(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    object_state: ObjectState,
    finger_states: tuple[FingerState, ...],
    n: int,
    corners_on_table_at_last_knot_point: list[int] | None,
    omit_redundant_equalities: bool,
) -> tuple[ObjectSegmentVariables, npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    """Adds one segment of the nonconvex program and returns the box's variables and the fingers'
    positions and forces, indexed [finger, knot point]. Forces act at the first n − 1 knot points,
    and also at the last if corners_on_table_at_last_knot_point is given, with table forces at
    those corners."""
    obj = add_object_segment_variables(prog, problem, object_state, n, corners_on_table_at_last_knot_point)
    xs = np.zeros((problem.num_fingers, n, 3), dtype=object)
    fs = np.zeros((problem.num_fingers, n, 3), dtype=object)
    torque = np.zeros((n, 3), dtype=object)
    for j, state in enumerate(finger_states):
        if state.beyond_table_edge and problem.table_edge_x is None:
            raise ValueError("The table has no edge, so no finger state can be beyond it.")
        normal, _, _ = problem.face(state.face_idx)
        if state.is_contact:
            x = prog.NewContinuousVariables(3, f"x{j}")
            add_contact_position_constraints(prog, problem, x, state.face_idx)
            for k in range(n):
                xs[j, k] = x
            for k in obj.knot_points_with_forces:
                f = prog.NewContinuousVariables(3, f"f{j}_{k}")
                add_contact_force_constraints(prog, problem, f, state.face_idx)
                fs[j, k] = f
                torque[k] = torque[k] + cross(x - problem.finger_radius * normal, f)
        else:
            for k in range(n):
                xs[j, k] = prog.NewContinuousVariables(3, f"x{j}_{k}")
                add_free_constraints(prog, problem, xs[j, k], state.face_idx)
            if problem.distance_to_object_cost is not None:
                add_distance_to_object_cost(
                    prog, problem, problem.distance_to_object_cost, xs[j], state.face_idx
                )
        for k in range(n):
            add_finger_table_constraint(prog, problem, obj.poses[k], xs[j, k], state.beyond_table_edge)
        for k in range(n - 1):
            step = xs[j, k + 1] - xs[j, k]
            prog.AddQuadraticCost(
                problem.finger_displacement_weight * (step @ step)
                + problem.force_weight * (fs[j, k] @ fs[j, k]),
                is_convex=True,
            )
        if n - 1 in obj.knot_points_with_forces and state.is_contact:
            prog.AddQuadraticCost(problem.force_weight * (fs[j, -1] @ fs[j, -1]), is_convex=True)
    for k in obj.knot_points_with_forces:
        total = sum(fs[j, k] for j in range(problem.num_fingers))
        prog.AddLinearEqualityConstraint(obj.finger_forces[k] - total, np.zeros(3))
        for row in obj.finger_torques[k] - torque[k]:
            prog.AddConstraint(row == 0)
    add_object_segment_constraints(
        prog, problem, object_state, obj, omit_redundant_equalities=omit_redundant_equalities
    )
    return obj, xs, fs


# TODO: share this function with vertical_plane_manipulation, which has the same one for its
# problem type.
def add_finger_table_constraint(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    pose: npt.NDArray,
    x: npt.NDArray,
    beyond_table_edge: bool,
) -> None:
    """Adds w_z ≥ r, or w_x ≥ x_e + r when beyond_table_edge, for the finger with center x in B and
    radius r, at w = p + R x in W, where pose = (p, R) and x_e is the table's edge.

    NOTE: A finger with 0 < w_z < r and x_e < w_x < x_e + r is clear of the table when its distance
    to the edge line is at least r, but neither constraint allows it.
    """
    w = point_in_world(pose, x)
    if beyond_table_edge:
        assert problem.table_edge_x is not None
        prog.AddConstraint(w[0] >= problem.table_edge_x + problem.finger_radius)
    else:
        prog.AddConstraint(w[2] >= problem.finger_radius)


def contact_faces(finger_states: tuple[FingerState, ...]) -> tuple[int | None, ...]:
    """Returns, per finger, the face it is in contact with, or None when it is free."""
    return tuple(state.face_idx if state.is_contact else None for state in finger_states)


def add_contact_position_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, x: npt.NDArray[np.object_], face_idx: int
) -> None:
    """Adds nᵢᵀx = dᵢ + r and |tᵀx| ≤ h_t − m for both tangents t of face i, with h_t the half
    extent along t and m the problem's contact_margin_from_face_ends."""
    normal, offset, tangents = problem.face(face_idx)
    prog.AddLinearEqualityConstraint(normal @ x, offset + problem.finger_radius)
    for tangent in tangents:
        half_extent = tangent @ problem.half_extents - problem.contact_margin_from_face_ends
        prog.AddLinearConstraint(tangent @ x, -half_extent, half_extent)


def add_contact_force_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, f: npt.NDArray[np.object_], face_idx: int
) -> None:
    """Adds −nᵢᵀf ≥ 0 and |tᵀf| ≤ μ_F (−nᵢᵀf) for both tangents t of face i."""
    normal, _, tangents = problem.face(face_idx)
    normal_force = -(normal @ f)
    prog.AddLinearConstraint(normal_force >= 0)
    for tangent in tangents:
        tangential_force = tangent @ f
        prog.AddLinearConstraint(tangential_force <= problem.finger_object_friction_coeff * normal_force)
        prog.AddLinearConstraint(-problem.finger_object_friction_coeff * normal_force <= tangential_force)


def add_free_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, x: npt.NDArray[np.object_], face_idx: int
) -> None:
    """Adds nᵢᵀx ≥ dᵢ + r and the workspace bounds on x."""
    normal, offset, _ = problem.face(face_idx)
    bound = problem.workspace_half_width
    prog.AddLinearConstraint(normal @ x >= offset + problem.finger_radius)
    prog.AddBoundingBoxConstraint(-bound, bound, x)


def add_distance_to_object_cost(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    cost: DistanceToObjectCost,
    xs: Iterable[npt.NDArray[np.object_]],
    face_idx: int,
) -> None:
    """Adds, for each position x in xs of a finger free beyond face i = face_idx, a slack s with the
    linear cost s and the constraint

        [s; 1/c₁ + (c₂/c₁) φ; 1] ∈ RotatedLorentzCone

    which is s ≥ c₁ / (1 + c₂ φ). Here φ = nᵢᵀx − dᵢ − r is the distance from the finger to the
    plane nᵢᵀy = dᵢ of face i, r = problem.finger_radius, c₁ = cost.distance_to_object_weight and
    c₂ = 1 / cost.distance_to_object.
    """
    normal, offset, _ = problem.face(face_idx)
    c_1 = cost.distance_to_object_weight
    c_2 = 1 / cost.distance_to_object
    for x in xs:
        s = prog.NewContinuousVariables(1, "s")[0]
        prog.AddLinearCost(s)
        phi = normal @ x - offset - problem.finger_radius
        # Drake's type stubs list only the overload with three expressions.
        prog.AddRotatedLorentzConeConstraint(  # pyright: ignore[reportCallIssue]
            np.array([s, 1 / c_1 + (c_2 / c_1) * phi, 1])
        )


def _add_table_force_constraints(
    prog: MathematicalProgram, mu: float, sliding: tuple[int, int, int], force: npt.NDArray[np.object_]
) -> None:
    """Adds λ_z ≥ 0 and, for a = x, y,

        |λ_a| ≤ μ_T λ_z         when sticking, sliding = (0, 0, 0)
        λ_a = −μ_T λ_z d_a      when sliding in the direction d = sliding

    with μ_T = mu, and bounds each component of λ by TABLE_FORCE_COMPONENT_BOUND in absolute value.
    """
    normal = force[2]
    prog.AddLinearConstraint(normal >= 0)
    prog.AddBoundingBoxConstraint(-TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, force)
    for a, tangential in enumerate(force[:2]):
        if sliding == STICKING:
            prog.AddLinearConstraint(tangential <= mu * normal)
            prog.AddLinearConstraint(-mu * normal <= tangential)
        else:
            prog.AddLinearEqualityConstraint(tangential + mu * sliding[a] * normal == 0)


def _add_friction_opposite_to_motion(
    prog: MathematicalProgram, mu: float, force: npt.NDArray[np.object_], change: npt.NDArray[np.object_]
) -> None:
    """Adds, for the force λ in W at a corner on the table and the change v of the corner's position
    in W to the next knot point,

        λ_z ≥ 0,   λ_x² + λ_y² = μ_T² λ_z²,   λ_x v_y − λ_y v_x = 0,   λ_x v_x + λ_y v_y ≤ 0

    with μ_T = mu, and bounds each component of λ by TABLE_FORCE_COMPONENT_BOUND in absolute value.
    With v_xy = (v_x, v_y) ≠ 0 they hold exactly when (λ_x, λ_y) = −μ_T λ_z v_xy / ‖v_xy‖.
    """
    prog.AddLinearConstraint(force[2] >= 0)
    prog.AddBoundingBoxConstraint(-TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, force)
    prog.AddConstraint(force[0] ** 2 + force[1] ** 2 - mu**2 * force[2] ** 2 == 0)
    prog.AddConstraint(force[0] * change[1] - force[1] * change[0] == 0)
    prog.AddConstraint(force[0] * change[0] + force[1] * change[1] <= 0)


def _add_corner_motion_constraints(
    prog: MathematicalProgram, sliding: tuple[int, int, int], change: npt.NDArray[np.object_]
) -> None:
    """Adds the constraints on the change Δ in W of the position of a corner on the table between
    two consecutive knot points. For a = x, y,

        Δ_a = 0          when sliding[a] = 0, so for both a when sticking
        d_a Δ_a ≥ 0      when sliding in the direction d = sliding and d_a ≠ 0
    """
    for a in range(2):
        if sliding[a] == 0:
            prog.AddLinearEqualityConstraint(change[a] == 0)
        else:
            prog.AddLinearConstraint(sliding[a] * change[a] >= 0)


def point_in_world(pose: npt.NDArray, point: npt.NDArray) -> npt.NDArray[np.object_]:
    """Returns p + R y, for a point y in B."""
    return pose[:3] + pose[3:].reshape(3, 3) @ point


# TODO: import _evaluate of vertical_plane_manipulation once it is public.
def _evaluate(result: MathematicalProgramResult, entries: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    """Returns the values of entries, each a variable or a constant, in result."""
    return np.array([result.GetSolution(e) if isinstance(e, Variable) else float(e) for e in entries])


def cross(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """Returns a × b, for arrays of expressions, on which np.cross warns."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
