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
three pairwise adjacent faces when it rests on their shared corner. The contacts stick: a corner
on the table is at height 0 and keeps its x and y. Every corner stays at or above height 0.

Wall. Optionally, a vertical wall at x = x_w bounds the space, so every corner has x ≤ x_w. The
corners against the wall are those that lie on every face of a second set of faces: none, one face,
the edge of two adjacent faces, or the corner of three pairwise adjacent faces. The wall contacts
stick: a corner against the wall is at x = x_w and keeps its y and z.

Table forces. Each corner on the table gets a force λ = (λ_x, λ_y, λ_z) in W, in the friction
pyramid

    λ_z ≥ 0,   |λ_x| ≤ μ_T λ_z,   |λ_y| ≤ μ_T λ_z

where μ_T is the friction coefficient of the table, and each component of λ is bounded by
TABLE_FORCE_COMPONENT_BOUND in absolute value. Each corner against the wall gets a force
λ = (λ_x, λ_y, λ_z) in W in the friction pyramid

    λ_x ≤ 0,   |λ_y| ≤ μ_w (−λ_x),   |λ_z| ≤ μ_w (−λ_x)

where μ_w is the friction coefficient of the wall, with the same bound on each component.

Force balance. With F and τ the summed force and torque of the fingers on the box, in B,

    F + Rᵀ(Σ_c λ_c + Σ_c λ_w,c + m g) = 0
    τ + Σ_c c × (Rᵀ λ_c) + Σ_c c × (Rᵀ λ_w,c) = 0

where λ_c are the forces at the corners on the table, λ_w,c those at the corners against the wall,
and m g = (0, 0, −m g₀) the weight, which acts
at the origin of B. Every product is of two of the box's variables, and F and τ enter linearly.

Fingers. A finger is a sphere of radius r with center x in B. It is in contact with face i, or free
beyond face i, where nᵢ is the face's outward normal and the face lies in the plane nᵢᵀy = dᵢ. In
contact, the finger sticks: x is fixed over the segment, with nᵢᵀx = dᵢ + r and x within the face
along the face's two tangents t. Its force f in B lies in the friction pyramid of the face,

    −nᵢᵀf ≥ 0,   |tᵀf| ≤ μ_F (−nᵢᵀf)   for both tangents t

and it adds (x − r nᵢ) × f to τ. Free, nᵢᵀx ≥ dᵢ + r. A finger at w = p + R x in W stays above the
table top, w_z ≥ r, and, with a wall, out of the wall, w_x ≤ x_w − r. Both are bilinear in R and x.

The box's position p and the position x of a free finger are bounded by the workspace half
width in each coordinate.

A trajectory has segments of n knot points, and consecutive segments share their boundary instant.
Forces act at the first n − 1 knot points of a segment.
"""

import itertools
import time
from dataclasses import dataclass
from typing import Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SemidefiniteRelaxationOptions,
    SnoptSolver,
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
    SnoptSolution,
)

# The corners (±1, ±1, ±1), to be scaled by the half extents.
CORNER_SIGNS = np.array(list(itertools.product([1.0, -1.0], repeat=3)))


class Wall(NamedTuple):
    """A vertical wall at x = x, with the box and the fingers at x ≤ x, and its friction coefficient
    with the box."""

    x: float
    friction_coeff: float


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
    wall: Wall | None = None

    def allows_contact_faces(self, contact_faces: Iterable[int | None]) -> bool:
        """Returns whether the fingers may be in contact with contact_faces at the same time, where
        None means a free finger: unless allow_fingers_on_same_face, no two fingers are in contact
        with the same face."""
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
        """Returns the indices of the corners that lie on every face in faces."""
        return [
            c
            for c, corner in enumerate(self.corners)
            if all(np.isclose(self.face(i)[0] @ corner, self.face(i)[1]) for i in faces)
        ]

    def corners_against_wall(self, state: "ObjectState") -> list[int]:
        """Returns the indices of the corners at x = x_w in the state, none without wall_faces."""
        return self.corners_on_faces(state.wall_faces) if state.wall_faces else []


class ObjectState(NamedTuple):
    """The box rests on the table with the corners that lie on every face in faces: one face when
    flat on it, two adjacent faces when pivoting on their shared edge, and three pairwise adjacent
    faces when resting on their shared corner. The corners that lie on every face in wall_faces are
    against the wall: none when wall_faces is empty, and otherwise a face, an edge or a corner in
    the same way. The contacts stick."""

    faces: tuple[int, ...]
    wall_faces: tuple[int, ...] = ()

    def name(self) -> str:
        kind = {1: "flat", 2: "pivot", 3: "corner"}[len(self.faces)]
        name = f"{kind}_{'_'.join(str(i) for i in self.faces)}"
        if self.wall_faces:
            wall_kind = {1: "face", 2: "edge", 3: "corner"}[len(self.wall_faces)]
            name += f"_wall_{wall_kind}_{'_'.join(str(i) for i in self.wall_faces)}"
        return name


class ObjectSegmentVariables(NamedTuple):
    """The box's variables at the n knot points of a segment.

    poses has rows (p, R) with R flattened row by row. table_forces[k, c] is the force of corner c in
    W, or 0 when the corner is not on the table or k = n − 1. wall_forces[k, c] is the force of the
    wall on corner c in W, or 0 when the corner is not against the wall or k = n − 1, and has no
    entries without a wall. finger_forces and finger_torques hold F and τ in B, or 0 at k = n − 1.
    """

    poses: npt.NDArray[np.object_]
    table_forces: npt.NDArray[np.object_]
    wall_forces: npt.NDArray[np.object_]
    finger_forces: npt.NDArray[np.object_]
    finger_torques: npt.NDArray[np.object_]


def pose_values(p: npt.NDArray[np.float64], R: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns (p, R) with R flattened row by row."""
    return np.concatenate([p, R.flatten()])


def knot_point_values(
    pose: npt.NDArray[np.float64],
    finger_positions: npt.NDArray[np.float64],
    finger_forces: npt.NDArray[np.float64],
    table_forces: npt.NDArray[np.float64],
    wall_forces: npt.NDArray[np.float64] = np.zeros(0),
) -> npt.NDArray[np.float64]:
    """Returns (p, R, x₀, …, f₀, …, λ₀, …, λ₇) and, with a wall, the wall forces λ_w,0, …, λ_w,7,
    with R flattened row by row and one λ per corner, 0 when the corner is not in contact."""
    return np.concatenate(
        [pose, finger_positions.flatten(), finger_forces.flatten(), table_forces.flatten(), wall_forces.flatten()]
    )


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
    prog: MathematicalProgram, problem: SpatialManipulationProblem, state: ObjectState, n: int
) -> ObjectSegmentVariables:
    """Returns new variables for the box over a segment of n knot points, with F and τ."""
    table_forces = np.zeros((n, len(problem.corners), 3), dtype=object)
    for k in range(n - 1):
        for c in problem.corners_on_faces(state.faces):
            table_forces[k, c] = prog.NewContinuousVariables(3, f"lambda_{k}_{c}")
    num_wall_corners = 0 if problem.wall is None else len(problem.corners)
    wall_forces = np.zeros((n, num_wall_corners, 3), dtype=object)
    for k in range(n - 1):
        for c in problem.corners_against_wall(state):
            wall_forces[k, c] = prog.NewContinuousVariables(3, f"lambda_wall_{k}_{c}")
    return ObjectSegmentVariables(
        poses=prog.NewContinuousVariables(n, 12, "pose"),
        table_forces=table_forces,
        wall_forces=wall_forces,
        finger_forces=np.vstack([prog.NewContinuousVariables(n - 1, 3, "F"), np.zeros((1, 3))]),
        finger_torques=np.vstack([prog.NewContinuousVariables(n - 1, 3, "tau"), np.zeros((1, 3))]),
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

    The same argument holds for the wall with r = Rᵀe_x, the row of R that gives x, and the faces
    of wall_faces, with the signs flipped, since the corners against the wall have the largest x.
    Every face j of wall_faces has nⱼᵀr ≥ 0. With one face, R nⱼ = e_x and r = nⱼ. With more,
    Σⱼ nⱼᵀr ≥ 1.

    NOTE: The relaxation does not imply these constraints from RᵀR = I and the corner heights.
    """
    normals = [problem.face(i)[0] for i in state.faces]
    r = R[2]
    if len(state.faces) == 1:
        normal = normals[0]
        prog.AddLinearEqualityConstraint(R @ normal, -np.eye(3)[2])
        prog.AddLinearEqualityConstraint(r + normal, np.zeros(3))
    else:
        prog.AddLinearConstraint(sum(normal @ r for normal in normals) <= -1)
    wall_normals = [problem.face(j)[0] for j in state.wall_faces]
    r_x = R[0]
    for normal in wall_normals:
        prog.AddLinearConstraint(normal @ r_x >= 0)
    if len(wall_normals) == 1:
        prog.AddLinearEqualityConstraint(R @ wall_normals[0], np.eye(3)[0])
        prog.AddLinearEqualityConstraint(r_x - wall_normals[0], np.zeros(3))
    elif wall_normals:
        prog.AddLinearConstraint(sum(normal @ r_x for normal in wall_normals) >= 1)


def add_object_pose_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, state: ObjectState, pose: npt.NDArray[np.object_]
) -> None:
    """Adds the state's constraints on one pose (p, R): those of add_orientation_constraints, height
    0 for each corner on the table, and height at least 0 for every other corner. With a wall, also
    x = x_w for each corner against the wall and x ≤ x_w for every other corner."""
    p, R = pose[:3], pose[3:].reshape(3, 3)
    add_orientation_constraints(prog, problem, state, R)
    on_table = problem.corners_on_faces(state.faces)
    for c, corner in enumerate(problem.corners):
        height = (p + R @ corner)[2]
        if c in on_table:
            prog.AddLinearEqualityConstraint(height == 0)
        else:
            prog.AddLinearConstraint(height >= 0)
    if problem.wall is None:
        return
    against_wall = problem.corners_against_wall(state)
    for c, corner in enumerate(problem.corners):
        x = (p + R @ corner)[0]
        if c in against_wall:
            prog.AddLinearEqualityConstraint(x == problem.wall.x)
        else:
            prog.AddLinearConstraint(x <= problem.wall.x)


def add_object_segment_constraints(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    state: ObjectState,
    variables: ObjectSegmentVariables,
) -> None:
    """Adds the box's constraints and cost of the state, with F and τ as given in variables."""
    n = len(variables.poses)
    on_table = problem.corners_on_faces(state.faces)
    against_wall = problem.corners_against_wall(state)
    weight = np.array([0.0, 0.0, -problem.mass * problem.gravity])
    for k, pose in enumerate(variables.poses):
        R = pose[3:].reshape(3, 3)
        add_rotation_constraints(prog, R)
        prog.AddBoundingBoxConstraint(-problem.workspace_half_width, problem.workspace_half_width, pose[:3])
        add_object_pose_constraints(prog, problem, state, pose)
        if k == n - 1:
            continue
        contact_forces = [(c, variables.table_forces[k, c]) for c in on_table]
        contact_forces += [(c, variables.wall_forces[k, c]) for c in against_wall]
        total_contact_force = sum(force for _, force in contact_forces)
        for row in variables.finger_forces[k] + R.T @ (total_contact_force + weight):
            prog.AddConstraint(row == 0)
        contact_torque = sum(cross(problem.corners[c], R.T @ force) for c, force in contact_forces)
        for row in variables.finger_torques[k] + contact_torque:
            prog.AddConstraint(row == 0)
        for c in on_table:
            _add_table_force_constraints(prog, problem.table_friction_coeff, variables.table_forces[k, c])
        for c in against_wall:
            _add_wall_force_constraints(prog, problem.wall.friction_coeff, variables.wall_forces[k, c])

    for pose, next_pose in zip(variables.poses[:-1], variables.poses[1:]):
        for c in on_table:
            corner = problem.corners[c]
            change = point_in_world(next_pose, corner)[:2] - point_in_world(pose, corner)[:2]
            prog.AddLinearEqualityConstraint(change, np.zeros(2))
        for c in against_wall:
            corner = problem.corners[c]
            change = point_in_world(next_pose, corner)[1:] - point_in_world(pose, corner)[1:]
            prog.AddLinearEqualityConstraint(change, np.zeros(2))
        displacement = next_pose[:3] - pose[:3]
        rotation_change = next_pose[3:] - pose[3:]
        prog.AddQuadraticCost(
            problem.object_displacement_weight * (displacement @ displacement)
            + 0.5 * problem.rotation_change_weight * (rotation_change @ rotation_change),
            is_convex=True,
        )
    contact_forces = np.array(
        [f for k in range(n - 1) for c in on_table for f in variables.table_forces[k, c]]
        + [f for k in range(n - 1) for c in against_wall for f in variables.wall_forces[k, c]]
    )
    prog.AddQuadraticCost(problem.table_force_weight * (contact_forces @ contact_forces), is_convex=True)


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
                knot_point_values(obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], obj.wall_forces[k]),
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
) -> SnoptSolution:
    """Solves the nonconvex program of one object state and one state per finger per segment.

    Consecutive segments share the pose and finger positions at their shared instant. The first
    instant has initial_pose and initial_finger_positions, and the last has target_pose, both
    ordered as pose_values. initial_guess has one entry per segment and knot point, ordered as
    knot_point_values.
    """
    prog, _, entries = _build_state_sequence_program(
        problem,
        object_states,
        finger_states,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
    )
    # TODO: share the initial guess and the SNOPT solve with solve_state_sequence_with_snopt of
    # vertical_plane_manipulation, once a helper there is public.
    guess = np.zeros(prog.num_vars())
    for knot_entries, values in zip(entries, initial_guess):
        for entry, value in zip(knot_entries, values):
            if isinstance(entry, Variable):
                guess[prog.FindDecisionVariableIndex(entry)] = value
    start = time.time()
    result = SnoptSolver().Solve(prog, guess)
    wall_time = time.time() - start
    knot_points = [_evaluate(result, knot) for knot in entries]
    return SnoptSolution(result.get_optimal_cost(), result.is_success(), wall_time, knot_points)


def _build_state_sequence_program(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
) -> tuple[
    MathematicalProgram,
    list[tuple[ObjectSegmentVariables, npt.NDArray[np.object_], npt.NDArray[np.object_]]],
    list[npt.NDArray[np.object_]],
]:
    """Returns the nonconvex program of a state sequence, its segments, and its knot point entries
    ordered as knot_point_values, one per segment and knot point.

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
        _add_segment(prog, problem, object_state, fingers, n)
        for object_state, fingers in zip(object_states, finger_states)
    ]
    for (obj, xs, _), (next_obj, next_xs, _) in zip(segments[:-1], segments[1:]):
        prog.AddLinearEqualityConstraint(next_obj.poses[0] - obj.poses[-1], np.zeros(12))
        for x, next_x in zip(xs, next_xs):
            prog.AddLinearEqualityConstraint(next_x[0] - x[-1], np.zeros(3))
    prog.AddLinearEqualityConstraint(segments[0][0].poses[0], initial_pose)
    for x, initial_x in zip(segments[0][1], initial_finger_positions):
        prog.AddLinearEqualityConstraint(x[0], initial_x)
    prog.AddLinearEqualityConstraint(segments[-1][0].poses[-1], target_pose)
    entries = [
        knot_point_values(obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], obj.wall_forces[k])
        for obj, xs, fs in segments
        for k in range(n)
    ]
    return prog, segments, entries


def _add_segment(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    object_state: ObjectState,
    finger_states: tuple[FingerState, ...],
    n: int,
) -> tuple[ObjectSegmentVariables, npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    """Adds one segment of the nonconvex program and returns the box's variables and the fingers'
    positions and forces, indexed [finger, knot point]."""
    obj = add_object_segment_variables(prog, problem, object_state, n)
    xs = np.zeros((problem.num_fingers, n, 3), dtype=object)
    fs = np.zeros((problem.num_fingers, n, 3), dtype=object)
    torque = np.zeros((n - 1, 3), dtype=object)
    for j, state in enumerate(finger_states):
        if state.beyond_table_edge:
            raise ValueError("The table has no edge, so no finger state can be beyond it.")
        normal, _, _ = problem.face(state.face_idx)
        if state.is_contact:
            x = prog.NewContinuousVariables(3, f"x{j}")
            add_contact_position_constraints(prog, problem, x, state.face_idx)
            for k in range(n):
                xs[j, k] = x
            for k in range(n - 1):
                f = prog.NewContinuousVariables(3, f"f{j}_{k}")
                add_contact_force_constraints(prog, problem, f, state.face_idx)
                fs[j, k] = f
                torque[k] = torque[k] + cross(x - problem.finger_radius * normal, f)
        else:
            for k in range(n):
                xs[j, k] = prog.NewContinuousVariables(3, f"x{j}_{k}")
                add_free_constraints(prog, problem, xs[j, k], state.face_idx)
        for k in range(n):
            add_finger_outside_constraints(prog, problem, obj.poses[k], xs[j, k])
        for k in range(n - 1):
            step = xs[j, k + 1] - xs[j, k]
            prog.AddQuadraticCost(
                problem.finger_displacement_weight * (step @ step)
                + problem.force_weight * (fs[j, k] @ fs[j, k]),
                is_convex=True,
            )
    for k in range(n - 1):
        total = sum(fs[j, k] for j in range(problem.num_fingers))
        prog.AddLinearEqualityConstraint(obj.finger_forces[k] - total, np.zeros(3))
        for row in obj.finger_torques[k] - torque[k]:
            prog.AddConstraint(row == 0)
    add_object_segment_constraints(prog, problem, object_state, obj)
    return obj, xs, fs


def add_finger_outside_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, pose: npt.NDArray[np.object_], x: npt.NDArray[np.object_]
) -> None:
    """Adds w_z ≥ r and, with a wall, w_x ≤ x_w − r, for the finger's center w = p + R x in W."""
    w = point_in_world(pose, x)
    prog.AddConstraint(w[2] >= problem.finger_radius)
    if problem.wall is not None:
        prog.AddConstraint(w[0] <= problem.wall.x - problem.finger_radius)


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


def _add_table_force_constraints(prog: MathematicalProgram, mu: float, force: npt.NDArray[np.object_]) -> None:
    """Adds λ_z ≥ 0 and |λ_x|, |λ_y| ≤ μ_T λ_z, with μ_T = mu, and bounds each component."""
    normal = force[2]
    prog.AddLinearConstraint(normal >= 0)
    prog.AddBoundingBoxConstraint(-TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, force)
    for tangential in force[:2]:
        prog.AddLinearConstraint(tangential <= mu * normal)
        prog.AddLinearConstraint(-mu * normal <= tangential)


def _add_wall_force_constraints(prog: MathematicalProgram, mu: float, force: npt.NDArray[np.object_]) -> None:
    """Adds λ_x ≤ 0 and |λ_y|, |λ_z| ≤ μ_w (−λ_x), with μ_w = mu, and bounds each component."""
    normal = -force[0]
    prog.AddLinearConstraint(normal >= 0)
    prog.AddBoundingBoxConstraint(-TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, force)
    for tangential in force[1:]:
        prog.AddLinearConstraint(tangential <= mu * normal)
        prog.AddLinearConstraint(-mu * normal <= tangential)


def point_in_world(pose: npt.NDArray[np.object_], point: npt.NDArray) -> npt.NDArray[np.object_]:
    """Returns p + R y, for a point y in B."""
    return pose[:3] + pose[3:].reshape(3, 3) @ point


# TODO: import _evaluate of vertical_plane_manipulation once it is public.
def _evaluate(result: MathematicalProgramResult, entries: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    """Returns the values of entries, each a variable or a constant, in result."""
    return np.array([result.GetSolution(e) if isinstance(e, Variable) else float(e) for e in entries])


def cross(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """Returns a × b, for arrays of expressions, on which np.cross warns."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
