"""A convex polygon on a table in a vertical plane, moved by fingers, with quasi-static force balance.

The world frame W has x horizontal and z up. The table top is at z = 0 and ends at the edge point
e = (x_e, 0), so it covers x ≤ x_e (x_e may be infinite). The object frame B has its origin at the
object's center of mass. The object has vertices c₀, …, c_{F−1} in B, counterclockwise, and face i
goes from cᵢ to cᵢ₊₁. Its pose is (p, cos θ, sin θ) with rotation R, so corner c is at p + R c,
which is linear in (p, cos θ, sin θ).

Object states. The object touches the table in one of four ways:
- flat on face i: the corners cᵢ and cᵢ₊₁ are on the table
- pivoting on corner i: the corner cᵢ is on the table
- overhanging on face i: face i lies on the table's edge, with cᵢ on the table and cᵢ₊₁ past the
  edge, both at height 0, so the table touches the face at e
- not touching the table
and the contacts stick (the contact points keep their x) or slide in the direction ±x. A corner on
the table is at height 0 with x ≤ x_e. Every corner stays at or above height 0.

Table forces. Each contact gets a force λ = (λ_t, λ_n) in W with λ_n ≥ 0. Sticking,
|λ_t| ≤ μ_T λ_n. Sliding in the direction d = ±1, λ_t = −d μ_T λ_n, where μ_T is the friction
coefficient of the table.

Force balance. With F and τ the summed force and torque of the fingers on the object, in B,

    F + Rᵀ(Σ_c λ_c + λ_e + m g) = 0
    τ + Σ_c c × (Rᵀ λ_c) + (e − p) × λ_e = 0

where λ_c are the forces at the corners on the table, λ_e the force at the edge point, and
m g = (0, −m g₀) the weight, which acts at the origin of B. The torques use that a cross product in
the plane does not change under rotation. Every product is of two of the object's variables, and F
and τ enter linearly.

Fingers. Each finger is in contact with a face or free beyond it, in B, as in multi_finger_pushing,
and only sticks. A finger at w = p + R x in W stays above the table top, w_z ≥ r, or, when its state
says it is past the edge, beyond it, w_x ≥ x_e + r. Both are bilinear in the object's pose and the
finger's position.

A trajectory has segments of n knot points, and consecutive segments share their boundary instant.
Forces act at the first n − 1 knot points of a segment.
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    MosekSolver,
    SemidefiniteRelaxationOptions,
    SnoptSolver,
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
)
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    add_contact_force_constraints,
    add_contact_position_constraints,
    add_free_constraints,
    polygon_face,
)

# Bound on each component of a table force, so that every vertex set is bounded.
TABLE_FORCE_COMPONENT_BOUND = 20.0


@dataclass(frozen=True)
class VerticalPlaneProblem:
    """A convex polygon on a table in a vertical plane, with fingers and quasi-static balance.

    Forces are in newtons, so force_scale is 1. Positions are bounded by workspace_half_width in
    each coordinate. The table ends at x = table_edge_x, which may be infinite. The cost weights
    multiply the squared terms of the cost between consecutive knot points: the object's
    displacement and change in (cos θ, sin θ), each finger's displacement in B, and the finger and
    table forces.

    A finger's contact point stays at least contact_margin_from_face_ends from both ends of its
    face. Set to finger_radius, it keeps the whole finger between the two ends of the face. Unless
    allow_fingers_on_same_face, no two fingers are in contact with the same face in one segment.

    If distance_to_object is not None, every knot point of a free finger has the cost of
    add_distance_to_object_cost, which is distance_to_object_weight when the finger touches the
    face it is free beyond and falls as the finger moves away from it, to half that at
    distance_to_object from the face.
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
    distance_to_object: float | None = None
    distance_to_object_weight: float = 0.1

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


class ObjectState(NamedTuple):
    """How the object touches the table: flat on face index, pivoting on corner index, overhanging
    on face index, or not at all (index unused), with the contacts sticking (sliding = 0) or sliding
    in the direction sliding = ±1 along x."""

    contact: TableContact
    index: int
    sliding: int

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

    def name(self) -> str:
        motion = {0: "stick", 1: "slide+", -1: "slide-"}[self.sliding]
        if self.contact == TableContact.NONE:
            return "no_table_contact"
        return f"{self.contact.value}_{self.index}_{motion}"


class ObjectSegmentVariables(NamedTuple):
    """The object's variables at the n knot points of a segment.

    poses has rows (p, cos θ, sin θ). table_forces[k, c] is the force of corner c, or 0 when the
    corner is not on the table or k = n − 1. edge_forces[k] is the force at the table's edge point,
    or 0 when not overhanging or k = n − 1. finger_forces and finger_torques hold F and τ, or 0 at
    k = n − 1.
    """

    poses: npt.NDArray[np.object_]
    table_forces: npt.NDArray[np.object_]
    edge_forces: npt.NDArray[np.object_]
    finger_forces: npt.NDArray[np.object_]
    finger_torques: npt.NDArray[np.object_]


def all_object_states(problem: VerticalPlaneProblem, allow_sliding: bool) -> list[ObjectState]:
    """Returns flat on every face, pivoting on every corner, not touching the table, and, when the
    table has a finite edge, overhanging it on every face.

    Pivoting sticks. Flat and overhanging stick, and also slide both ways if allow_sliding.
    """
    sliding_contacts = [TableContact.FLAT]
    if np.isfinite(problem.table_edge_x):
        sliding_contacts.append(TableContact.OVERHANG)
    return (
        [
            ObjectState(contact, index, sliding)
            for contact in sliding_contacts
            for index in range(problem.num_faces)
            for sliding in _sliding_directions(allow_sliding)
        ]
        + [ObjectState(TableContact.PIVOT, index, 0) for index in range(problem.num_faces)]
        + [ObjectState(TableContact.NONE, 0, 0)]
    )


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
    states = set(all_object_states(problem, allow_sliding))
    return [
        next_state
        for contact, index in contacts
        for sliding in (0, 1, -1)
        if (next_state := ObjectState(contact, index, sliding)) in states
    ]


def add_object_segment_variables(
    prog: MathematicalProgram, problem: VerticalPlaneProblem, state: ObjectState, n: int
) -> ObjectSegmentVariables:
    """Returns new variables for the object over a segment of n knot points, with F and τ."""
    table_forces = np.zeros((n, problem.num_faces, 2), dtype=object)
    edge_forces = np.zeros((n, 2), dtype=object)
    for k in range(n - 1):
        for c in state.corners_on_table(problem.num_faces):
            table_forces[k, c] = prog.NewContinuousVariables(2, f"lambda_{k}_{c}")
        if state.contact == TableContact.OVERHANG:
            edge_forces[k] = prog.NewContinuousVariables(2, f"lambda_edge_{k}")
    return ObjectSegmentVariables(
        poses=prog.NewContinuousVariables(n, 4, "pose"),
        table_forces=table_forces,
        edge_forces=edge_forces,
        finger_forces=np.vstack([prog.NewContinuousVariables(n - 1, 2, "F"), np.zeros((1, 2))]),
        finger_torques=np.concatenate([prog.NewContinuousVariables(n - 1, "tau"), [0.0]]),
    )


def add_object_segment_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: ObjectState,
    variables: ObjectSegmentVariables,
) -> None:
    """Adds the object's constraints and cost of the state, with F and τ as given in variables."""
    n = len(variables.poses)
    num_corners = problem.num_faces
    on_table = state.corners_on_table(num_corners)
    has_edge_contact = state.contact == TableContact.OVERHANG
    bound = problem.workspace_half_width
    mu = problem.table_friction_coeff
    edge = np.array([problem.table_edge_x, 0.0])
    weight = np.array([0.0, -problem.mass * problem.gravity])
    for k, pose in enumerate(variables.poses):
        p, cos_th, sin_th = pose[:2], pose[2], pose[3]
        prog.AddConstraint(cos_th**2 + sin_th**2 == 1)
        prog.AddBoundingBoxConstraint(-1, 1, pose[2:])
        prog.AddBoundingBoxConstraint(-bound, bound, p)
        add_object_pose_constraints(prog, problem, state, pose)
        if k == n - 1:
            continue
        R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
        total_table_force = sum(variables.table_forces[k, c] for c in on_table) + variables.edge_forces[k]
        balance = variables.finger_forces[k] + R.T @ (total_table_force + weight)
        for row in balance:
            prog.AddConstraint(row == 0)
        table_torque = 0
        for c in on_table:
            force_B = R.T @ variables.table_forces[k, c]
            corner = problem.object_vertices[c]
            table_torque = table_torque + corner[0] * force_B[1] - corner[1] * force_B[0]
        if has_edge_contact:
            lever = edge - p
            edge_force = variables.edge_forces[k]
            table_torque = table_torque + lever[0] * edge_force[1] - lever[1] * edge_force[0]
            _add_table_force_constraints(prog, mu, state.sliding, edge_force)
        prog.AddConstraint(variables.finger_torques[k] + table_torque == 0)
        for c in on_table:
            _add_table_force_constraints(prog, mu, state.sliding, variables.table_forces[k, c])

    for pose, next_pose in zip(variables.poses[:-1], variables.poses[1:]):
        for c in on_table:
            corner = problem.object_vertices[c]
            change = _corner_in_world(next_pose, corner)[0] - _corner_in_world(pose, corner)[0]
            if state.sliding == 0:
                prog.AddLinearEqualityConstraint(change == 0)
            else:
                prog.AddLinearConstraint(state.sliding * change >= 0)
        displacement = next_pose[:2] - pose[:2]
        rotation_change = next_pose[2:] - pose[2:]
        prog.AddQuadraticCost(
            problem.object_displacement_weight * (displacement @ displacement)
            + problem.rotation_change_weight * (rotation_change @ rotation_change),
            is_convex=True,
        )
    table_forces = [
        f
        for k in range(n - 1)
        for force in [*(variables.table_forces[k, c] for c in on_table), variables.edge_forces[k]]
        for f in force
        if isinstance(f, Variable)
    ]
    if table_forces:
        table_forces = np.array(table_forces)
        prog.AddQuadraticCost(
            problem.table_force_weight * (table_forces @ table_forces), is_convex=True
        )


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
    """
    num_corners = problem.num_faces
    on_table = state.corners_on_table(num_corners)
    at_zero_height = state.corners_at_zero_height(num_corners)
    for c, corner in enumerate(problem.object_vertices):
        corner_W = _corner_in_world(pose, corner)
        if c in at_zero_height:
            prog.AddLinearEqualityConstraint(corner_W[1] == 0)
        else:
            prog.AddLinearConstraint(corner_W[1] >= 0)
        if c in on_table and np.isfinite(problem.table_edge_x):
            prog.AddLinearConstraint(corner_W[0] <= problem.table_edge_x)
    if state.contact == TableContact.OVERHANG:
        far_corner = _corner_in_world(pose, problem.object_vertices[(state.index + 1) % num_corners])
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


class SnoptSolution(NamedTuple):
    """SNOPT's verdict, cost and wall time, and the knot points ordered as in knot_point_values."""

    cost: float
    success: bool
    wall_time: float
    knot_points: list[npt.NDArray[np.float64]]


def knot_point_values(
    pose: npt.NDArray[np.float64],
    finger_positions: npt.NDArray[np.float64],
    finger_forces: npt.NDArray[np.float64],
    table_forces: npt.NDArray[np.float64],
    edge_force: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Returns (p, cos θ, sin θ, x₀, …, f₀, …, λ₀, …, λ_e), with one λ per corner and the force λ_e
    at the table's edge point, each 0 when not in contact."""
    return np.concatenate(
        [pose, finger_positions.flatten(), finger_forces.flatten(), table_forces.flatten(), edge_force]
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

    def knot_point_variables(obj: ObjectSegmentVariables, xs, fs, k: int) -> list[Variable]:
        knot_entries = np.concatenate(
            [
                knot_point_values(
                    obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], obj.edge_forces[k]
                ),
                obj.finger_forces[k],
                [obj.finger_torques[k]],
            ]
        )
        return [e for e in knot_entries if isinstance(e, Variable)]

    variable_groups = [
        Variables(knot_point_variables(obj, xs, fs, k) + knot_point_variables(obj, xs, fs, k + 1))
        for obj, xs, fs in segments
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
) -> SnoptSolution:
    """Solves the nonconvex program of one object state and one state per finger per segment.

    Consecutive segments share the object pose and finger positions at their shared instant. The
    first instant has initial_pose and initial_finger_positions, and the last has target_pose.
    initial_guess has one entry per segment and knot point, ordered as knot_point_values.
    """
    prog, _, entries = _build_state_sequence_program(
        problem, object_states, finger_states, n, initial_pose, initial_finger_positions, target_pose
    )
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
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
) -> tuple[MathematicalProgram, list, list[npt.NDArray[np.object_]]]:
    """Returns the nonconvex program of a state sequence, its segments, and its knot point entries
    ordered as knot_point_values, one per segment and knot point.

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
        _add_segment(prog, problem, object_state, fingers, n)
        for object_state, fingers in zip(object_states, finger_states)
    ]
    for (obj, xs, _), (next_obj, next_xs, _) in zip(segments[:-1], segments[1:]):
        prog.AddLinearEqualityConstraint(next_obj.poses[0] - obj.poses[-1], np.zeros(4))
        for x, next_x in zip(xs, next_xs):
            prog.AddLinearEqualityConstraint(next_x[0] - x[-1], np.zeros(2))
    prog.AddLinearEqualityConstraint(segments[0][0].poses[0], initial_pose)
    for x, initial_x in zip(segments[0][1], initial_finger_positions):
        prog.AddLinearEqualityConstraint(x[0], initial_x)
    prog.AddLinearEqualityConstraint(segments[-1][0].poses[-1], target_pose)
    entries = [
        knot_point_values(obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], obj.edge_forces[k])
        for obj, xs, fs in segments
        for k in range(n)
    ]
    return prog, segments, entries


def _evaluate(result, entries: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    return np.array([result.GetSolution(e) if isinstance(e, Variable) else float(e) for e in entries])


def _add_segment(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    finger_states: tuple[FingerState, ...],
    n: int,
) -> tuple[ObjectSegmentVariables, npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    """Adds one segment of the nonconvex program and returns the object's variables and the
    fingers' positions and forces, indexed [finger, knot point].

    When the object is flat or overhanging on face i = object_state.index, every pose also meets the
    constraints of add_orientation_of_face_on_table for face i. Every pose that meets the object
    state's constraints meets these too.
    """
    obj = add_object_segment_variables(prog, problem, object_state, n)
    xs = np.zeros((problem.num_fingers, n, 2), dtype=object)
    fs = np.zeros((problem.num_fingers, n, 2), dtype=object)
    torque = [0] * (n - 1)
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
            for k in range(n - 1):
                f = prog.NewContinuousVariables(2, f"f{j}_{k}")
                add_contact_force_constraints(prog, problem, f, state.face_idx)
                fs[j, k] = f
                contact_point = x - problem.finger_radius * normal
                torque[k] = torque[k] + contact_point[0] * f[1] - contact_point[1] * f[0]
        else:
            for k in range(n):
                xs[j, k] = prog.NewContinuousVariables(2, f"x{j}_{k}")
                add_free_constraints(prog, problem, xs[j, k], state.face_idx)
            add_distance_to_object_cost(prog, problem, xs[j], state.face_idx)
        for k in range(n):
            add_finger_table_constraint(prog, problem, obj.poses[k], xs[j, k], state.beyond_table_edge)
        for k in range(n - 1):
            step = xs[j, k + 1] - xs[j, k]
            prog.AddQuadraticCost(
                problem.finger_displacement_weight * (step @ step)
                + problem.force_weight * (fs[j, k] @ fs[j, k]),
                is_convex=True,
            )
    for k in range(n - 1):
        total = sum(fs[j, k] for j in range(problem.num_fingers))
        for row in range(2):
            prog.AddConstraint(obj.finger_forces[k][row] - total[row] == 0)
        prog.AddConstraint(obj.finger_torques[k] - torque[k] == 0)
    add_object_segment_constraints(prog, problem, object_state, obj)
    if object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        add_orientation_of_face_on_table(prog, problem, object_state.index, obj.poses)
    return obj, xs, fs


def add_distance_to_object_cost(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    xs: npt.NDArray[np.object_],
    face_idx: int,
) -> None:
    """Adds, at each position x in xs of a finger free beyond face i = face_idx, a slack s with the
    linear cost s and the constraint [s; 1/c₁ + (c₂/c₁) φ; 1] ∈ RotatedLorentzCone, as the
    avoid_object cost of the planar pushing planner. Does nothing if problem.distance_to_object is
    None.

    Here φ = nᵢᵀx − nᵢᵀcᵢ − r is the distance from the finger to the plane of face i, which is the
    only plane that bounds the free region, c₁ = distance_to_object_weight and
    c₂ = 1 / distance_to_object. The constraint is s ≥ c₁ / (1 + c₂ φ).
    """
    if problem.distance_to_object is None:
        return
    start, _, normal = problem.face(face_idx)
    c_1 = problem.distance_to_object_weight
    c_2 = 1 / problem.distance_to_object
    for x in xs:
        s = prog.NewContinuousVariables(1, "s")[0]
        prog.AddLinearCost(s)
        dist = normal @ x - normal @ start - problem.finger_radius
        prog.AddRotatedLorentzConeConstraint(np.array([s, 1 / c_1 + (c_2 / c_1) * dist, 1]))


def add_finger_table_constraint(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    pose: npt.NDArray[np.object_],
    x: npt.NDArray[np.object_],
    beyond_table_edge: bool,
) -> None:
    """Adds w_z ≥ r, or w_x ≥ x_e + r when beyond_table_edge, for the finger at w = p + R x."""
    finger_W = _corner_in_world(pose, x)
    if beyond_table_edge:
        prog.AddConstraint(finger_W[0] >= problem.table_edge_x + problem.finger_radius)
    else:
        prog.AddConstraint(finger_W[1] >= problem.finger_radius)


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


def _corner_in_world(pose: npt.NDArray[np.object_], corner: npt.NDArray) -> npt.NDArray[np.object_]:
    """Returns p + R c, for a point c in B."""
    p, cos_th, sin_th = pose[:2], pose[2], pose[3]
    return p + np.array([cos_th * corner[0] - sin_th * corner[1], sin_th * corner[0] + cos_th * corner[1]])
