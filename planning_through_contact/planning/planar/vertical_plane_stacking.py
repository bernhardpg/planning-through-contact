"""Convex polygons stacked on a table in a vertical plane, moved by fingers, with quasi-static force
balance.

The world frame W has x horizontal and z up, with the table top at z = 0. There are several
objects, each a convex polygon. Object o has vertices c, ordered counterclockwise, in its frame
B_o, whose origin is its center of mass. Face j of an object goes from v_j to v_{j+1}, with outward
unit normal n_j and tangent t_j = (−n_j,z, n_j,x). An object is fixed at a given pose or movable,
with pose (p_o, cos θ_o, sin θ_o) and rotation R_o. A point s in W has coordinates

    d = R_kᵀ(s − p_k)

in the frame B_k of an object k. For a corner s = p_o + R_o c of object o, d is quadratic in the poses of o and k, since
R_kᵀR_o has the products of their rotation entries.

Supports. In each segment a movable object rests on its support, the table or a face j of another
object k. It is flat on one of its faces, pivots on one of its corners, or does not touch the
support, and the contacts stick or slide.

- On the table the object has the table's constraints and forces: corners on the table at height 0,
  every corner at height ≥ 0, and forces λ in W with λ_n ≥ 0 and table friction coefficient μ_T.
- On face j of object k, a corner c of o in contact has

      n_jᵀd = n_jᵀv_j
      t_jᵀv_j ≤ t_jᵀd ≤ t_jᵀv_{j+1}

  and a force λ in W from k onto o, with normal component λ_n = (R_k n_j)ᵀλ ≥ 0 and tangential
  component λ_t = (R_k t_j)ᵀλ. Here μ_O is the friction coefficient between objects.
  - Sticking: |λ_t| ≤ μ_O λ_n, and t_jᵀd is the same at consecutive knot points.
  - Sliding in direction σ = ±1 along t_j: λ_t = −σ μ_O λ_n, and σ t_jᵀd does not decrease.

Separation. Two convex polygons do not overlap if the corners of one lie on the outer side of the
line of a face of the other. This is the separating axis theorem with the axis fixed to that face's
normal, and it is sufficient for no overlap. The state of each segment names the faces of other
objects whose lines a movable object's corners stay beyond, n_jᵀd ≥ n_jᵀv_j for every corner. The
corners of an object not in contact with its support face stay beyond that face's line too.

Force balance. A movable object has the balance

    F + Rᵀ(Σ_c λ_c + m g) = 0
    τ + Σ_c c × (Rᵀ λ_c) = 0

over its table contacts λ_c, with m g = (0, −m g₀) its weight, where F and τ are the summed force
and torque in B of everything but the table: the fingers and the other objects. A force λ in W from
object k onto corner c of object o, at s = p_o + R_o c, adds R_oᵀλ to F_o and c × (R_oᵀλ) to τ_o.
If k is movable, it adds −R_kᵀλ to F_k and (s − p_k) × (−λ) to τ_k. This is the torque in B_k, since
a cross product in the plane does not change under rotation. Every term is a product of two
variables.

Fingers. A finger is in contact with a face of one object, or free beyond it, with its position x
and force f in that object's frame B_o. Its contact point x − r n_j adds f to F_o and
(x − r n_j) × f to τ_o, where r is the finger radius. The finger at w = p_o + R_o x stays above the
table top, w_z ≥ r, and beyond the lines of the faces its state names by r, n_jᵀd ≥ n_jᵀv_j + r with
d = R_kᵀ(w − p_k). The named faces must belong to fixed objects, for which this constraint is
quadratic.

A trajectory has segments of n knot points, and consecutive segments share their boundary instant.
Forces act at the first n − 1 knot points of a segment.
"""

import time
from dataclasses import dataclass
from typing import NamedTuple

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
from pydrake.symbolic import Expression, Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
)
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    add_contact_force_constraints,
    add_contact_position_constraints,
    add_free_constraints,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    TABLE_FORCE_COMPONENT_BOUND,
    ObjectSegmentVariables,
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    RoundingSolution,
    TableContact,
    VerticalPlaneProblem,
    add_finger_table_constraint,
    add_object_segment_constraints,
    add_object_segment_variables,
)

POSE_SIZE = 4
NO_TABLE_CONTACT = ObjectState(TableContact.NONE, 0, 0)


@dataclass(frozen=True)
class StackingProblem:
    """Convex polygons on a table in a vertical plane, with fingers and quasi-static balance.

    objects[o] holds the vertices and mass of object o, and the parameters of the table, the
    fingers, the workspace and the cost. Every object must have the same gravity, table friction
    coefficient, table edge, number of fingers and finger radius. fixed_poses[o] is the pose
    (p, cos θ, sin θ) of a fixed object, or None for a movable one. object_friction_coeff is the
    friction coefficient μ_O between two objects.
    """

    # TODO: Hold the parameters shared by every object once, instead of in each VerticalPlaneProblem.

    objects: tuple[VerticalPlaneProblem, ...]
    fixed_poses: tuple[npt.NDArray[np.float64] | None, ...]
    object_friction_coeff: float

    def __post_init__(self) -> None:
        if len(self.fixed_poses) != len(self.objects):
            raise ValueError("Give one entry of fixed_poses per object, None for a movable object.")
        shared = [
            (o.gravity, o.table_friction_coeff, o.table_edge_x, o.num_fingers, o.finger_radius)
            for o in self.objects
        ]
        if any(s != shared[0] for s in shared):
            raise ValueError("Every object must have the same table, gravity and finger parameters.")

    @property
    def num_objects(self) -> int:
        return len(self.objects)

    @property
    def num_fingers(self) -> int:
        return self.objects[0].num_fingers

    @property
    def finger_radius(self) -> float:
        return self.objects[0].finger_radius

    def is_fixed(self, o: int) -> bool:
        return self.fixed_poses[o] is not None


class Face(NamedTuple):
    """Face face_index of object object_index."""

    object_index: int
    face_index: int


class ObjectSegmentState(NamedTuple):
    """A movable object's state over a segment.

    contact says how the object touches its support, which is the table when support is None and a
    face of another object otherwise. separating_faces are faces of other objects whose lines the
    object's corners stay beyond, besides the support.
    """

    contact: ObjectState
    support: Face | None
    separating_faces: tuple[Face, ...]

    def name(self) -> str:
        if self.contact.contact == TableContact.NONE:
            return "no_contact"
        on = "table" if self.support is None else f"object{self.support.object_index}"
        return f"{self.contact.name()}_on_{on}"


class FingerSegmentState(NamedTuple):
    """A finger's state over a segment: state relative to object object_index, and the faces of
    fixed objects whose lines the finger stays beyond by its radius."""

    object_index: int
    state: FingerState
    separating_faces: tuple[Face, ...]


class KnotPointValues(NamedTuple):
    """The values at one knot point, split by quantity.

    poses[o] is (p, cos θ, sin θ) of object o. finger_positions[j] and finger_forces[j] are in the
    frame of finger j's object. table_forces[o, c] and support_forces[o, c] are the forces in W on
    corner c of object o from the table and from its support object, and edge_forces[o] the force
    at the table's edge point. Forces not in contact are 0.
    """

    poses: npt.NDArray[np.float64]
    finger_positions: npt.NDArray[np.float64]
    finger_forces: npt.NDArray[np.float64]
    table_forces: npt.NDArray[np.float64]
    edge_forces: npt.NDArray[np.float64]
    support_forces: npt.NDArray[np.float64]


def split_knot_point_values(problem: StackingProblem, z: npt.NDArray[np.float64]) -> KnotPointValues:
    """Returns the entries of z, ordered as in _knot_point_entries, split by quantity.

    Raises if the objects have different numbers of corners.
    """
    num_objects, num_fingers = problem.num_objects, problem.num_fingers
    num_corners = _num_corners(problem)
    sizes = [
        num_objects * POSE_SIZE,
        num_fingers * 2,
        num_fingers * 2,
        num_objects * num_corners * 2,
        num_objects * 2,
        num_objects * num_corners * 2,
    ]
    if len(z) != sum(sizes):
        raise ValueError(f"A knot point has {sum(sizes)} entries, got {len(z)}.")
    parts = np.split(z, np.cumsum(sizes)[:-1])
    return KnotPointValues(
        poses=parts[0].reshape(num_objects, POSE_SIZE),
        finger_positions=parts[1].reshape(num_fingers, 2),
        finger_forces=parts[2].reshape(num_fingers, 2),
        table_forces=parts[3].reshape(num_objects, num_corners, 2),
        edge_forces=parts[4].reshape(num_objects, 2),
        support_forces=parts[5].reshape(num_objects, num_corners, 2),
    )


class _SegmentVariables(NamedTuple):
    """The variables of one segment of n knot points.

    objects[o] holds the variables of movable object o, or None if object o is fixed. poses[o] has
    the n poses of object o, constant for a fixed object. finger_positions and finger_forces are
    indexed [finger, knot point], and support_forces[o] is indexed [knot point, corner], each 0 when
    not in contact or at the last knot point.
    """

    objects: list[ObjectSegmentVariables | None]
    poses: list[npt.NDArray[np.object_]]
    finger_positions: npt.NDArray[np.object_]
    finger_forces: npt.NDArray[np.object_]
    support_forces: list[npt.NDArray[np.object_]]


def solve_state_sequence_restriction(
    problem: StackingProblem,
    object_states: list[list[ObjectSegmentState | None]],
    finger_states: list[list[FingerSegmentState]],
    n: int,
    initial_poses: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_poses: npt.NDArray[np.float64],
    relaxation_method: RelaxationMethod,
    num_mosek_threads: int,
) -> RestrictionSolution:
    """Solves the semidefinite relaxation of the program of solve_state_sequence_with_snopt.

    The relaxation has one moment matrix per segment and pair of consecutive knot points, over all
    the variables of those knot points, and the products of linear constraints that
    relaxation_method names.
    """
    # TODO: Share the relaxation and the MOSEK solve with solve_state_sequence_restriction of
    # vertical_plane_manipulation.
    build_start = time.time()
    prog, segments, entries = _build_state_sequence_program(
        problem, object_states, finger_states, n, initial_poses, initial_finger_positions, target_poses
    )
    variable_groups = [
        Variables(_knot_point_variables(segment, i) + _knot_point_variables(segment, i + 1))
        for segment in segments
        for i in range(n - 1)
    ]
    if relaxation_method == RelaxationMethod.EQUALITY_COORDINATES:
        # "pivot" selects the products that depend on no variable names.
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
    problem: StackingProblem,
    object_states: list[list[ObjectSegmentState | None]],
    finger_states: list[list[FingerSegmentState]],
    n: int,
    initial_poses: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_poses: npt.NDArray[np.float64],
    initial_guess: list[npt.NDArray[np.float64]],
) -> RoundingSolution:
    """Solves the nonconvex program of one state per object and per finger per segment.

    The arguments must satisfy:

    - object_states[t][o] is None exactly when object o is fixed.
    - Every finger stays on one object.
    - initial_poses and target_poses have one row per object, and the rows of fixed objects equal
      their fixed poses.
    - initial_guess has one entry per segment and knot point, ordered as split_knot_point_values
      reads it.

    Consecutive segments share the object poses and finger positions at their shared instant. The
    first instant has initial_poses and initial_finger_positions, and the last has target_poses.
    """
    prog, _, entries = _build_state_sequence_program(
        problem, object_states, finger_states, n, initial_poses, initial_finger_positions, target_poses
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
    return RoundingSolution(result.get_optimal_cost(), result.is_success(), wall_time, knot_points)


def _build_state_sequence_program(
    problem: StackingProblem,
    object_states: list[list[ObjectSegmentState | None]],
    finger_states: list[list[FingerSegmentState]],
    n: int,
    initial_poses: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_poses: npt.NDArray[np.float64],
) -> tuple[MathematicalProgram, list[_SegmentVariables], list[npt.NDArray[np.object_]]]:
    """Returns the nonconvex program of a state sequence, its segments, and its knot point entries,
    one per segment and knot point."""
    _check_state_sequence(problem, object_states, finger_states, initial_poses, target_poses)
    prog = MathematicalProgram()
    segments = [
        _add_segment(prog, problem, objects, fingers, n)
        for objects, fingers in zip(object_states, finger_states)
    ]
    movable = [o for o in range(problem.num_objects) if not problem.is_fixed(o)]
    for segment, next_segment in zip(segments[:-1], segments[1:]):
        for o in movable:
            prog.AddLinearEqualityConstraint(
                next_segment.poses[o][0] - segment.poses[o][-1], np.zeros(POSE_SIZE)
            )
        for x, next_x in zip(segment.finger_positions, next_segment.finger_positions):
            prog.AddLinearEqualityConstraint(next_x[0] - x[-1], np.zeros(2))
    for o in movable:
        prog.AddLinearEqualityConstraint(segments[0].poses[o][0], initial_poses[o])
        prog.AddLinearEqualityConstraint(segments[-1].poses[o][-1], target_poses[o])
    for x, initial_x in zip(segments[0].finger_positions, initial_finger_positions):
        prog.AddLinearEqualityConstraint(x[0], initial_x)
    entries = [_knot_point_entries(segment, i) for segment in segments for i in range(n)]
    return prog, segments, entries


def _check_state_sequence(
    problem: StackingProblem,
    object_states: list[list[ObjectSegmentState | None]],
    finger_states: list[list[FingerSegmentState]],
    initial_poses: npt.NDArray[np.float64],
    target_poses: npt.NDArray[np.float64],
) -> None:
    """Raises if the states or the poses do not fit the problem."""
    if len(object_states) != len(finger_states):
        raise ValueError("Give the same number of segments of object states and of finger states.")
    for o in range(problem.num_objects):
        fixed_pose = problem.fixed_poses[o]
        if fixed_pose is not None and not (
            np.allclose(initial_poses[o], fixed_pose) and np.allclose(target_poses[o], fixed_pose)
        ):
            raise ValueError(f"The initial and target poses of fixed object {o} must be its fixed pose.")
    for objects in object_states:
        for o, state in enumerate(objects):
            if (state is None) != problem.is_fixed(o):
                raise ValueError(f"Give a state for object {o} exactly when it is movable.")
            if state is None or state.support is None:
                continue
            if state.contact.contact == TableContact.OVERHANG:
                raise ValueError("An object resting on another object cannot overhang.")
            if state.support.object_index == o:
                raise ValueError(f"Object {o} cannot rest on itself.")
            if state.support.object_index >= problem.num_objects:
                raise ValueError(f"Object {o} rests on object {state.support.object_index}, which does not exist.")
    for fingers in finger_states:
        if len(fingers) != problem.num_fingers:
            raise ValueError(f"Give one state per finger, {problem.num_fingers}, in every segment.")
        for j, finger in enumerate(fingers):
            if finger.object_index != finger_states[0][j].object_index:
                raise ValueError(f"Finger {j} must stay on one object over the whole sequence.")
            if problem.is_fixed(finger.object_index):
                raise ValueError(f"Finger {j} is on fixed object {finger.object_index}. Put it on a movable object.")
            if any(not problem.is_fixed(face.object_index) for face in finger.separating_faces):
                raise ValueError(
                    f"Finger {j} can stay beyond the faces of fixed objects only. Name no face of a "
                    "movable object in its separating_faces."
                )


def _add_segment(
    prog: MathematicalProgram,
    problem: StackingProblem,
    object_states: list[ObjectSegmentState | None],
    finger_states: list[FingerSegmentState],
    n: int,
) -> _SegmentVariables:
    """Adds one segment of the nonconvex program and returns its variables."""
    objects = [
        None
        if state is None
        else add_object_segment_variables(
            prog,
            problem.objects[o],
            _table_state(state),
            n,
            corners_on_table_at_last_knot_point=None,
        )
        for o, state in enumerate(object_states)
    ]
    poses = [
        np.tile(problem.fixed_poses[o], (n, 1)).astype(object) if obj is None else obj.poses
        for o, obj in enumerate(objects)
    ]
    finger_positions, finger_forces = _add_finger_variables(prog, problem, finger_states, n)
    support_forces = [
        _add_support_force_variables(prog, problem, o, state, n)
        for o, state in enumerate(object_states)
    ]
    segment = _SegmentVariables(objects, poses, finger_positions, finger_forces, support_forces)
    _add_force_balance_terms(prog, problem, object_states, finger_states, segment)
    for o, (state, obj) in enumerate(zip(object_states, objects)):
        if state is None or obj is None:
            continue
        add_object_segment_constraints(prog, problem.objects[o], _table_state(state), obj)
        if state.support is not None:
            _add_support_constraints(prog, problem, o, state, segment)
        for face in state.separating_faces:
            _add_object_separation_constraints(prog, problem, o, face, segment)
    for j, finger in enumerate(finger_states):
        _add_finger_constraints(prog, problem, j, finger, segment)
    return segment


def _table_state(state: ObjectSegmentState) -> ObjectState:
    """Returns the object's state on the table, which is no contact when it rests on an object."""
    return state.contact if state.support is None else NO_TABLE_CONTACT


def _add_finger_variables(
    prog: MathematicalProgram, problem: StackingProblem, finger_states: list[FingerSegmentState], n: int
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    """Returns the fingers' positions and forces, indexed [finger, knot point], with the contact or
    free constraints on the positions and the friction cone constraints on the forces."""
    xs = np.zeros((problem.num_fingers, n, 2), dtype=object)
    fs = np.zeros((problem.num_fingers, n, 2), dtype=object)
    for j, finger in enumerate(finger_states):
        obj = problem.objects[finger.object_index]
        face_idx = finger.state.face_idx
        if finger.state.is_contact:
            x = prog.NewContinuousVariables(2, f"x{j}")
            add_contact_position_constraints(prog, obj, x, face_idx)
            for i in range(n):
                xs[j, i] = x
            for i in range(n - 1):
                fs[j, i] = prog.NewContinuousVariables(2, f"f{j}_{i}")
                add_contact_force_constraints(prog, obj, fs[j, i], face_idx)
        else:
            for i in range(n):
                xs[j, i] = prog.NewContinuousVariables(2, f"x{j}_{i}")
                add_free_constraints(prog, obj, xs[j, i], face_idx)
    return xs, fs


def _add_support_force_variables(
    prog: MathematicalProgram,
    problem: StackingProblem,
    o: int,
    state: ObjectSegmentState | None,
    n: int,
) -> npt.NDArray[np.object_]:
    """Returns the forces on object o's corners from its support object, indexed [knot point,
    corner], with variables for the corners in contact at the first n − 1 knot points."""
    num_corners = problem.objects[o].num_faces
    forces = np.zeros((n, num_corners, 2), dtype=object)
    if state is None or state.support is None:
        return forces
    for i in range(n - 1):
        for c in state.contact.corners_on_table(num_corners):
            forces[i, c] = prog.NewContinuousVariables(2, f"lambda_support{o}_{i}_{c}")
    return forces


def _add_force_balance_terms(
    prog: MathematicalProgram,
    problem: StackingProblem,
    object_states: list[ObjectSegmentState | None],
    finger_states: list[FingerSegmentState],
    segment: _SegmentVariables,
) -> None:
    """Adds, for every movable object o, its summed force and torque in B_o

        F_o = Σ f + Σ R_oᵀλ − Σ R_oᵀλ′
        τ_o = Σ (x − r n_j) × f + Σ c × (R_oᵀλ) − Σ (s − p_o) × λ′

    The sums run over the finger forces f on o, at x − r n_j, the forces λ in W from its support onto
    its corners c, and the forces λ′ in W that o exerts on corners s in W of the objects it
    supports. R_o and p_o are the rotation and position of o.
    """
    n = len(segment.poses[0])
    forces = [[np.zeros(2, dtype=object) for _ in range(n - 1)] for _ in range(problem.num_objects)]
    torques: list[list[Expression | float]] = [[0.0] * (n - 1) for _ in range(problem.num_objects)]
    for j, finger in enumerate(finger_states):
        if not finger.state.is_contact:
            continue
        o = finger.object_index
        _, _, normal = problem.objects[o].face(finger.state.face_idx)
        for i in range(n - 1):
            f = segment.finger_forces[j, i]
            contact_point = segment.finger_positions[j, i] - problem.finger_radius * normal
            forces[o][i] = forces[o][i] + f
            torques[o][i] = torques[o][i] + _cross(contact_point, f)
    for o, state in enumerate(object_states):
        if state is None or state.support is None:
            continue
        k = state.support.object_index
        vertices = problem.objects[o].object_vertices
        for i in range(n - 1):
            R_o = _rotation(segment.poses[o][i])
            R_k = _rotation(segment.poses[k][i])
            for c in state.contact.corners_on_table(len(vertices)):
                force = segment.support_forces[o][i, c]
                force_B = R_o.T @ force
                forces[o][i] = forces[o][i] + force_B
                torques[o][i] = torques[o][i] + _cross(vertices[c], force_B)
                if problem.is_fixed(k):
                    continue
                lever = _corner_in_world(segment.poses[o][i], vertices[c]) - segment.poses[k][i][:2]
                forces[k][i] = forces[k][i] - R_k.T @ force
                torques[k][i] = torques[k][i] - _cross(lever, force)
    for o, obj in enumerate(segment.objects):
        if obj is None:
            continue
        for i in range(n - 1):
            for row in range(2):
                prog.AddConstraint(obj.finger_forces[i][row] - forces[o][i][row] == 0)
            prog.AddConstraint(obj.finger_torques[i] - torques[o][i] == 0)


def _add_support_constraints(
    prog: MathematicalProgram,
    problem: StackingProblem,
    o: int,
    state: ObjectSegmentState,
    segment: _SegmentVariables,
) -> None:
    """Adds, for object o on face j of object k, the corners in contact on the face, the friction
    cone of their forces, sticking or sliding, the separation from k, and the cost of the forces."""
    support = state.support
    if support is None:
        raise ValueError(f"Object {o} rests on the table, not on an object.")
    k = support.object_index
    start, end, normal = problem.objects[k].face(support.face_index)
    tangent = _tangent(normal)
    vertices = problem.objects[o].object_vertices
    # TODO: ObjectState's corners_on_table and sliding, and table_force_weight, describe the contacts
    # with the face of the support here too. Give them names that cover both supports.
    in_contact = state.contact.corners_on_table(len(vertices))
    poses, support_poses = segment.poses[o], segment.poses[k]
    n = len(poses)
    # d[i][c] = R_kᵀ(p_o + R_o c − p_k), corner c in the frame of object k at knot point i.
    d = [
        [_in_frame(support_pose, _corner_in_world(pose, corner)) for corner in vertices]
        for pose, support_pose in zip(poses, support_poses)
    ]
    for i in range(n):
        for c in in_contact:
            prog.AddConstraint(normal @ d[i][c] == normal @ start)
    _add_object_separation_constraints(prog, problem, o, support, segment, skip_corners=in_contact)
    # coordinates[i][c] = t_jᵀd, the coordinate of corner c along the face at knot point i.
    coordinates = [[tangent @ d[i][c] for c in range(len(vertices))] for i in range(n)]
    forces = segment.support_forces[o]
    for i in range(n):
        for c in in_contact:
            prog.AddConstraint(coordinates[i][c] >= tangent @ start)
            prog.AddConstraint(coordinates[i][c] <= tangent @ end)
    for i in range(n - 1):
        for c in in_contact:
            _add_support_force_constraints(prog, problem, state, _rotation(support_poses[i]), normal, forces[i, c])
            change = coordinates[i + 1][c] - coordinates[i][c]
            if state.contact.sliding == 0:
                prog.AddConstraint(change == 0)
            else:
                prog.AddConstraint(state.contact.sliding * change >= 0)
    force_values = np.array([f for i in range(n - 1) for c in in_contact for f in forces[i, c]])
    if len(force_values) > 0:
        prog.AddQuadraticCost(problem.objects[o].table_force_weight * (force_values @ force_values), is_convex=True)


def _add_support_force_constraints(
    prog: MathematicalProgram,
    problem: StackingProblem,
    state: ObjectSegmentState,
    R_k: npt.NDArray,
    normal: npt.NDArray[np.float64],
    force: npt.NDArray[np.object_],
) -> None:
    """Adds λ_n ≥ 0 and |λ_t| ≤ μ_O λ_n when sticking, or λ_t = −σ μ_O λ_n when sliding in direction
    σ = ±1 along t_j, and bounds on λ, for a force λ in W on face j of object k. Here
    λ_n = (R_k n_j)ᵀλ and λ_t = (R_k t_j)ᵀλ, with R_k the rotation of object k and n_j the given
    normal."""
    tangent = _tangent(normal)
    mu = problem.object_friction_coeff
    normal_force = (R_k @ normal) @ force
    tangential_force = (R_k @ tangent) @ force
    prog.AddConstraint(normal_force >= 0)
    prog.AddBoundingBoxConstraint(-TABLE_FORCE_COMPONENT_BOUND, TABLE_FORCE_COMPONENT_BOUND, force)
    if state.contact.sliding == 0:
        prog.AddConstraint(tangential_force - mu * normal_force <= 0)
        prog.AddConstraint(tangential_force + mu * normal_force >= 0)
    else:
        prog.AddConstraint(tangential_force + state.contact.sliding * mu * normal_force == 0)


def _add_object_separation_constraints(
    prog: MathematicalProgram,
    problem: StackingProblem,
    o: int,
    face: Face,
    segment: _SegmentVariables,
    skip_corners: list[int] | None = None,
) -> None:
    """Adds n_jᵀd ≥ n_jᵀv_j for every corner of object o not in skip_corners, with d the corner in
    the frame of face.object_index, at every knot point."""
    start, _, normal = problem.objects[face.object_index].face(face.face_index)
    vertices = problem.objects[o].object_vertices
    corners = [c for c in range(len(vertices)) if skip_corners is None or c not in skip_corners]
    for pose, face_pose in zip(segment.poses[o], segment.poses[face.object_index]):
        for c in corners:
            d = _in_frame(face_pose, _corner_in_world(pose, vertices[c]))
            prog.AddConstraint(normal @ d >= normal @ start)


def _add_finger_constraints(
    prog: MathematicalProgram,
    problem: StackingProblem,
    j: int,
    finger: FingerSegmentState,
    segment: _SegmentVariables,
) -> None:
    """Adds finger j's table constraint, its separation from the faces of fixed objects its state
    names, and its cost."""
    o = finger.object_index
    obj = problem.objects[o]
    xs, fs = segment.finger_positions[j], segment.finger_forces[j]
    for pose, x in zip(segment.poses[o], xs):
        add_finger_table_constraint(prog, obj, pose, x, finger.state.beyond_table_edge)
        finger_W = _corner_in_world(pose, x)
        for face in finger.separating_faces:
            start, _, normal = problem.objects[face.object_index].face(face.face_index)
            d = _in_frame(problem.fixed_poses[face.object_index], finger_W)
            prog.AddConstraint(normal @ d >= normal @ start + problem.finger_radius)
    for i in range(len(xs) - 1):
        step = xs[i + 1] - xs[i]
        prog.AddQuadraticCost(
            obj.finger_displacement_weight * (step @ step) + obj.force_weight * (fs[i] @ fs[i]),
            is_convex=True,
        )


def _knot_point_entries(segment: _SegmentVariables, i: int) -> npt.NDArray[np.object_]:
    """Returns the entries of knot point i: the poses, the finger positions, the finger forces, and
    per object the table forces, the edge force and the support forces."""
    table_forces = [
        np.zeros(segment.support_forces[o].shape[1:]) if obj is None else obj.table_forces[i]
        for o, obj in enumerate(segment.objects)
    ]
    edge_forces = [np.zeros(2) if obj is None else obj.edge_forces[i] for obj in segment.objects]
    return np.concatenate(
        [pose[i] for pose in segment.poses]
        + [segment.finger_positions[:, i].flatten(), segment.finger_forces[:, i].flatten()]
        + [f.flatten() for f in table_forces]
        + edge_forces
        + [f[i].flatten() for f in segment.support_forces]
    )


def _knot_point_variables(segment: _SegmentVariables, i: int) -> list[Variable]:
    """Returns the variables of knot point i, with F and τ of every movable object."""
    entries = list(_knot_point_entries(segment, i))
    for obj in segment.objects:
        if obj is not None:
            entries += [*obj.finger_forces[i], obj.finger_torques[i]]
    return [e for e in entries if isinstance(e, Variable)]


def _num_corners(problem: StackingProblem) -> int:
    counts = {obj.num_faces for obj in problem.objects}
    if len(counts) != 1:
        raise ValueError("Every object must have the same number of corners.")
    return counts.pop()


# TODO: Import _evaluate, _rotation and _corner_in_world from vertical_plane_manipulation once they
# are public there.
def _evaluate(result: MathematicalProgramResult, entries: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    """Returns the values of the entries in the solution, with constant entries as they are."""
    return np.array([result.GetSolution(e) if isinstance(e, Variable) else float(e) for e in entries])


def _cross(a: npt.NDArray, b: npt.NDArray) -> Expression | float:
    """Returns a × b = a_x b_z − a_z b_x."""
    return a[0] * b[1] - a[1] * b[0]


def _tangent(normal: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the tangent t = (−n_z, n_x) of a face with outward unit normal n."""
    return np.array([-normal[1], normal[0]])


def _rotation(pose: npt.NDArray) -> npt.NDArray:
    """Returns R of a pose (p, cos θ, sin θ)."""
    cos_th, sin_th = pose[2], pose[3]
    return np.array([[cos_th, -sin_th], [sin_th, cos_th]])


def _corner_in_world(pose: npt.NDArray, point: npt.NDArray) -> npt.NDArray:
    """Returns p + R c, for a point c in the object's frame."""
    return pose[:2] + _rotation(pose) @ point


def _in_frame(pose: npt.NDArray, point_W: npt.NDArray) -> npt.NDArray:
    """Returns Rᵀ(s − p), the coordinates of a point s in W in the frame of an object at pose."""
    return _rotation(pose).T @ (point_W - pose[:2])
