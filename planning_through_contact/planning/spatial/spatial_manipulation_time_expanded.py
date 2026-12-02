"""A time-expanded graph for the box's states of contact with the table and one per finger in 3D, coupled by a set per
pair of states.

The box and each finger have their own time-expanded graph over the same segments. A graph has a
vertex per segment and state, and a flow and a copy of the vertex sets per edge. The box's states
are flat on a face, pivoting on an edge, or resting on a corner, with the contacts sticking. A
finger's states are in contact with face i, or free beyond face i. A vertex set of either graph is
only the bounding box of its variables.

Pairs. For each finger, each segment has a set per pair of a box state o and a finger state σ. The
set P_oσ is the equality coordinates relaxation of the joint program of o and σ over one segment:
the box's constraints, the finger's constraints, and the finger-table constraint, which is bilinear
in the box's pose and the finger's position. The pair has a weight y_oσ ≥ 0 and a point
z_oσ ∈ y_oσ P_oσ. The weights summed over σ equal the flows of the edges into the box's vertex of o
from o itself or the source, and summed over o the flow into the finger's vertex of σ. The same
holds for the pairs' points and the vertex copies' scaled variables. The pairs carry the costs,
except with the contact face sets of plan.

Each edge from a box state o to a box state o′ ≠ o into a segment has its own pairs instead. The
pair (o → o′, σ) has the set P_o′σ of o′ and σ whose program also holds o's pose constraints at the
first knot point, where the two segments meet. The weights of the pairs (o → o′, σ) summed over σ
equal the edge's flow, and their box variables summed over σ equal the edge's copy. Their finger
variables enter the finger's sums as those of (o′, σ) do.

Let F and τ be the summed finger force and torque on the box, and f and τ_f one finger's force
and torque on the box. With one finger, F = f and τ = τ_f in each pair. With several fingers, F and
τ summed over the box's copies of a segment equal f and τ_f summed over the fingers and their
copies.

The graphs also leave out pairs and add constraints, and each holds in every plan the graphs allow:

- A pair is left out when the box is flat on face i and the finger is on or beyond face i, where
  the table is, or when MOSEK reports its set infeasible. A vertex with no pair is left out of the
  graphs, since its flow can then only be 0.
- When the linear equalities of every pair program of a segment fix the box's pose, or the finger's
  position, at the last knot point to one value, every pair program of the next segment fixes it at
  the first knot point to that value.
- When every finger vertex of a segment is free, every pair program of the segment fixes F = 0 and
  τ = 0.
"""

# TODO: Move the functions that repeat those of vertical_plane_manipulation_time_expanded
# (RoundingCandidate, PlanResult, _round_path, _add_force_and_torque_coupling,
# _object_states_holding_pose, _finger_segment_bounds_program, _value_fixed_in_all, _contact_face,
# _finger_states_per_segment) into one module that both use.

import itertools
import time
from typing import Callable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
)
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    FORCE_COMPONENT_BOUND,
    FingerSegmentVariables,
)
from planning_through_contact.planning.planar.time_expanded_graph import (
    GraphEdge,
    StateProgram,
    VertexCopy,
    add_pair,
    add_sum_equalities,
    add_time_expanded_graph_relaxation,
    holds_values,
    incoming_copies,
    incoming_copies_by_state,
    is_infeasible,
    paths_from_pair_weights,
    value_fixed_by_linear_equalities,
    vertices_on_paths,
    vertices_with_pairs,
    with_only_bounding_boxes,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    RelaxationMethod,
    RestrictionSolution,
    SnoptSolution,
)
from planning_through_contact.planning.spatial.spatial_manipulation import (
    ObjectSegmentVariables,
    ObjectState,
    SpatialManipulationProblem,
    add_contact_force_constraints,
    add_contact_position_constraints,
    add_free_constraints,
    add_object_pose_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    cross,
    knot_point_values,
    point_in_world,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)

NUM_FACES = 6


class RoundingCandidate(NamedTuple):
    """One sequence of states tried in rounding, and the outcome of rounding it.

    is_largest_weight says whether the sequence takes the pair of largest weight in each segment,
    or was sampled from the weights. relaxed_knot_points are the first moments of the graphs'
    relaxation on the sequence's vertices. restriction is the convex restriction to the sequence,
    and rounded is SNOPT from the restriction's first moments. The knot points list one entry per
    segment and knot point, ordered as knot_point_values.
    """

    is_largest_weight: bool
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    relaxed_knot_points: list[npt.NDArray[np.float64]]
    restriction: RestrictionSolution
    rounded: SnoptSolution


class PlanResult(NamedTuple):
    """The outcome of the graphs' relaxation, with MOSEK's own status and time, and of rounding
    each candidate sequence of states.

    relaxed_cost is a lower bound on the cost of every plan through the graphs' states.
    relaxed_mosek_rescode and relaxed_mosek_solution_status are MOSEK's response code and solution
    status.
    graph_build_wall_time includes the solves that check which pair sets are infeasible.
    num_pairs_per_segment counts the pairs of each segment, summed over the fingers, and
    num_contact_face_sets_per_segment the sets of _add_contact_face_coupling, or is empty without
    them.
    candidates[0] takes the pairs of largest weight.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_solution_result: str
    relaxed_mosek_rescode: int
    relaxed_mosek_solution_status: int
    relaxed_mosek_time: float
    graph_build_wall_time: float
    num_pairs_per_segment: list[int]
    num_contact_face_sets_per_segment: list[int]
    candidates: list[RoundingCandidate]

    @property
    def best(self) -> RoundingCandidate:
        """Returns the candidate whose SNOPT solve succeeds at the lowest cost, or candidates[0]
        if none succeeds."""
        succeeded = [c for c in self.candidates if c.rounded.success]
        if not succeeded:
            return self.candidates[0]
        return min(succeeded, key=lambda c: c.rounded.cost)


class _PairVariables(NamedTuple):
    """The variables of a pair's program: the box's and the finger's over one segment."""

    object_variables: ObjectSegmentVariables
    finger_variables: FingerSegmentVariables


class _PairPrograms(NamedTuple):
    """The pair programs of one segment, by pair of states, and the values to which the linear
    equalities of every one of them fix the box's pose and the finger's position at the last knot
    point, or None where they do not."""

    programs: dict[tuple[ObjectState, FingerState], StateProgram]
    last_pose: npt.NDArray[np.float64] | None
    last_finger_position: npt.NDArray[np.float64] | None


def all_object_states(include_corner_states: bool) -> list[ObjectState]:
    """Returns flat on every face, pivoting on the edge of every two adjacent faces, and, if
    include_corner_states, resting on the corner of every three pairwise adjacent faces.

    Two faces are adjacent when their normals are on different axes, as face i's normal is on axis
    ⌊i/2⌋.
    """
    states = [ObjectState((i,)) for i in range(NUM_FACES)]
    states += [ObjectState(faces) for faces in itertools.combinations(range(NUM_FACES), 2) if _on_distinct_axes(faces)]
    if include_corner_states:
        states += [
            ObjectState(faces) for faces in itertools.combinations(range(NUM_FACES), 3) if _on_distinct_axes(faces)
        ]
    return states


def object_next_states(state: ObjectState, states: list[ObjectState]) -> list[ObjectState]:
    """Returns the states of states whose faces contain the state's faces or are contained in them.

    At the instant two segments share, the box meets the constraints of both states. The state
    with fewer faces has more corners on the table. Its corners on the table include those of the
    other state. So flat on face i goes to itself, to pivoting on an edge of face i and to
    resting on a corner of face i. Pivoting on the edge of faces i and j goes to itself, to flat on
    face i or j, and to resting on a corner of the edge. Resting on a corner goes to itself and to
    every state of its faces.
    """
    faces = set(state.faces)
    return [s for s in states if set(s.faces) <= faces or faces <= set(s.faces)]


def finger_states() -> list[FingerState]:
    """Returns in contact with and free beyond every face."""
    return [FingerState(i, is_contact) for i in range(NUM_FACES) for is_contact in (False, True)]


def finger_next_states(state: FingerState) -> list[FingerState]:
    """Returns the state itself, the other state on the same face, and, when free, free beyond
    each adjacent face."""
    next_states = [state, state._replace(is_contact=not state.is_contact)]
    if not state.is_contact:
        next_states += [
            FingerState(i, False) for i in range(NUM_FACES) if _on_distinct_axes((state.face_idx, i))
        ]
    return next_states


def plan(
    problem: SpatialManipulationProblem,
    num_segments: int,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    include_corner_states: bool,
    couple_contact_faces: bool,
    num_sampled_paths: int,
    num_mosek_threads: int,
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the pairs' weights, and rounds each.

    Poses are ordered as pose_values and finger positions are in B. The sequences are the one of
    largest pair weights and up to num_sampled_paths more, as paths_from_pair_weights picks them.
    Rounding a sequence solves its convex restriction with the equality coordinates relaxation and
    then runs SNOPT from the restriction's first moments.

    With couple_contact_faces, which needs several fingers, each segment also has a set per tuple
    of a box state and the contact face of every finger, as _contact_face_programs_by_segment
    builds them, coupled as _add_contact_face_coupling does. The tuples then carry the box's costs
    and the force costs of the fingers in contact, and the pairs only the costs of free fingers.
    """
    if couple_contact_faces and problem.num_fingers < 2:
        raise ValueError(
            "couple_contact_faces needs several fingers, and the problem has one. Pass couple_contact_faces=False."
        )
    graph_start = time.time()
    prog = MathematicalProgram()
    object_edges, finger_graphs, pairs, contact_face_sets = _add_graphs(
        prog,
        problem,
        num_segments,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        include_corner_states,
        couple_contact_faces,
        num_mosek_threads,
    )
    if problem.num_fingers > 1:
        _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
    build_wall_time = time.time() - graph_start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve eliminator can return a solution of prog that MOSEK reports optimal but
    # that violates linear equality constraints.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    result = MosekSolver().Solve(prog, solver_options=options)
    paths = paths_from_pair_weights(
        object_edges,
        finger_graphs,
        pairs,
        result,
        num_sampled_paths,
        follows_object_state=_follows_object_state,
    )
    candidates = [
        _round_path(
            problem,
            result,
            object_path,
            finger_paths,
            i == 0,
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
        )
        for i, (object_path, finger_paths) in enumerate(paths)
    ]
    return PlanResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_solution_result=result.get_solution_result().name,
        relaxed_mosek_rescode=result.get_solver_details().rescode,
        relaxed_mosek_solution_status=result.get_solver_details().solution_status,
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=build_wall_time,
        num_pairs_per_segment=[sum(len(finger_pairs[s]) for finger_pairs in pairs) for s in range(num_segments)],
        num_contact_face_sets_per_segment=[len(sets) for sets in contact_face_sets],
        candidates=candidates,
    )


def _follows_object_state(
    pair: tuple[ObjectState | None, ObjectState, FingerState], previous_object_state: ObjectState | None
) -> bool:
    """Returns whether the pair (o, o′, σ) can follow the box state of the previous segment, which
    is None in the first segment.

    A pair with o ≠ None belongs to the edge o → o′ and follows only o. A pair with o = None belongs
    to the source edge or the edge o′ → o′, and follows only None or o′.
    """
    o, next_o, _ = pair
    if o is not None:
        return previous_object_state == o
    return previous_object_state in (None, next_o)


def _add_graphs(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    num_segments: int,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    include_corner_states: bool,
    couple_contact_faces: bool,
    num_mosek_threads: int,
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState | None, ObjectState, FingerState], VertexCopy]]],
    list[dict[tuple, VertexCopy]],
]:
    """Adds the box's graph, each finger's graph, the pairs and, if couple_contact_faces, the sets
    of _add_contact_face_coupling to prog, and returns the box's edges, each finger's edges, each
    finger's pairs per segment and the contact face sets per segment."""
    object_states = all_object_states(include_corner_states)
    object_initial_states = _object_states_holding_pose(problem, object_states, n, 0, initial_pose)
    object_final_states = _object_states_holding_pose(problem, object_states, n, n - 1, target_pose)
    states_of_finger = finger_states()
    finger_initial_states = [
        _free_states_holding_position(problem, states_of_finger, n, initial_finger_positions[j])
        for j in range(problem.num_fingers)
    ]

    def object_vertices_on_paths(is_vertex: Callable[[int, ObjectState], bool]) -> list[list]:
        return vertices_on_paths(
            object_states,
            num_segments,
            lambda state: object_next_states(state, object_states),
            object_initial_states,
            object_final_states,
            is_vertex,
        )

    def finger_vertices_on_paths(j: int, is_vertex: Callable[[int, FingerState], bool]) -> list[list]:
        return vertices_on_paths(
            states_of_finger,
            num_segments,
            finger_next_states,
            finger_initial_states[j],
            states_of_finger,
            is_vertex,
        )

    object_vertices = object_vertices_on_paths(lambda segment, state: True)
    finger_vertices = [
        finger_vertices_on_paths(j, lambda segment, state: True) for j in range(problem.num_fingers)
    ]
    all_fingers_free = [
        all(not state.is_contact for j in range(problem.num_fingers) for state in finger_vertices[j][segment])
        for segment in range(num_segments)
    ]
    pair_programs = [
        _pair_programs_by_segment(
            problem,
            object_vertices,
            finger_vertices[j],
            num_segments,
            n,
            with_object_cost=j == 0 and not couple_contact_faces,
            with_contact_force_cost=not couple_contact_faces,
            all_fingers_free=all_fingers_free,
            initial_values=(initial_pose, initial_finger_positions[j]),
            final_pose=target_pose,
            num_mosek_threads=num_mosek_threads,
        )
        for j in range(problem.num_fingers)
    ]
    object_vertices, finger_vertices = vertices_with_pairs(
        object_vertices_on_paths,
        finger_vertices_on_paths,
        [[segment_programs.programs for segment_programs in finger_programs] for finger_programs in pair_programs],
    )
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        object_states,
        num_segments,
        {state: _object_segment_bounds_program(problem, state, n) for state in object_states},
        lambda state: object_next_states(state, object_states),
        object_initial_states,
        object_final_states,
        lambda segment, state: state in object_vertices[segment],
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=initial_pose,
        final_values=target_pose,
    )
    finger_graphs = [
        add_time_expanded_graph_relaxation(
            prog,
            states_of_finger,
            num_segments,
            {state: _finger_segment_bounds_program(problem, state, n) for state in states_of_finger},
            finger_next_states,
            finger_initial_states[j],
            states_of_finger,
            lambda segment, state, j=j: state in finger_vertices[j][segment],
            lambda variables: (variables.xs[0], variables.xs[-1]),
            initial_values=initial_finger_positions[j],
            final_values=None,
        )
        for j in range(problem.num_fingers)
    ]
    transition_cache: dict[tuple, StateProgram | None] = {}
    pairs = [
        [
            _add_pairwise_coupling(
                prog,
                segment,
                object_edges,
                finger_edges,
                pair_programs[j][segment].programs,
                _transition_programs(
                    problem,
                    segment,
                    n,
                    object_edges,
                    pair_programs[j][segment].programs,
                    with_object_cost=j == 0 and not couple_contact_faces,
                    with_contact_force_cost=not couple_contact_faces,
                    fingers_free=all_fingers_free[segment],
                    first_values=(
                        (pair_programs[j][segment - 1].last_pose, pair_programs[j][segment - 1].last_finger_position)
                        if segment > 0
                        else (initial_pose, initial_finger_positions[j])
                    ),
                    last_pose=target_pose if segment == num_segments - 1 else None,
                    num_mosek_threads=num_mosek_threads,
                    cache=transition_cache,
                ),
            )
            for segment in range(num_segments)
        ]
        for j, finger_edges in enumerate(finger_graphs)
    ]
    contact_face_sets = []
    if couple_contact_faces:
        contact_face_programs = _contact_face_programs_by_segment(
            problem,
            object_vertices,
            pair_programs,
            num_segments,
            n,
            initial_pose,
            target_pose,
            num_mosek_threads,
        )
        contact_face_sets = [
            _add_contact_face_coupling(prog, segment, object_edges, finger_graphs, contact_face_programs[segment])
            for segment in range(num_segments)
        ]
    return object_edges, finger_graphs, pairs, contact_face_sets


def _add_force_and_torque_coupling(
    prog: MathematicalProgram,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    num_segments: int,
    n: int,
) -> None:
    """Adds, at each knot point k = 0, …, n − 2 of each segment, that F summed over the copies on
    the incoming edges of the segment's box vertices equals f summed over the fingers and the
    copies on the incoming edges of their vertices, and the same for τ."""
    for segment in range(num_segments):
        object_copies = incoming_copies(object_edges, segment)
        finger_copies = [c for edges in finger_graphs for c in incoming_copies(edges, segment)]
        for k in range(n - 1):
            for row in range(3):
                object_force = sum(c.scaled(c.variables.finger_forces[k][row]) for c in object_copies)
                finger_force = sum(c.scaled(c.variables.fs[k][row]) for c in finger_copies)
                prog.AddLinearEqualityConstraint(object_force - finger_force == 0)
                object_torque = sum(c.scaled(c.variables.finger_torques[k][row]) for c in object_copies)
                finger_torque = sum(c.scaled(c.variables.taus[k][row]) for c in finger_copies)
                prog.AddLinearEqualityConstraint(object_torque - finger_torque == 0)


def _round_path(
    problem: SpatialManipulationProblem,
    result: MathematicalProgramResult,
    object_path: list[VertexCopy],
    finger_paths: list[list[VertexCopy]],
    is_largest_weight: bool,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> RoundingCandidate:
    """Solves the restriction to the paths' states, then SNOPT from its first moments."""
    object_states = [copy.state for copy in object_path]
    finger_states_per_segment = _finger_states_per_segment(finger_paths)
    arguments = (
        problem,
        object_states,
        finger_states_per_segment,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
    )
    restriction, _, _ = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, num_mosek_threads
    )
    rounded = solve_state_sequence_with_snopt(*arguments, restriction.knot_points)
    return RoundingCandidate(
        is_largest_weight,
        object_states,
        finger_states_per_segment,
        _relaxed_knot_points(result, object_path, finger_paths, n),
        restriction,
        rounded,
    )


def _finger_states_per_segment(finger_paths: list[list[VertexCopy]]) -> list[tuple[FingerState, ...]]:
    return [tuple(path[s].state for path in finger_paths) for s in range(len(finger_paths[0]))]


def _on_distinct_axes(faces: tuple[int, ...]) -> bool:
    """Returns whether the normals of the faces are on pairwise different axes."""
    axes = [i // 2 for i in faces]
    return len(set(axes)) == len(axes)


def _object_segment_program(
    problem: SpatialManipulationProblem, state: ObjectState, n: int
) -> tuple[MathematicalProgram, ObjectSegmentVariables]:
    """Returns the box's program of the state over a segment, with the bounds on F and τ of
    _add_finger_force_and_torque_bounds, and the program's variables."""
    prog = MathematicalProgram()
    variables = add_object_segment_variables(prog, problem, state, n)
    add_object_segment_constraints(prog, problem, state, variables)
    _add_finger_force_and_torque_bounds(prog, problem, variables)
    return prog, variables


def _add_finger_force_and_torque_bounds(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, variables: ObjectSegmentVariables
) -> None:
    """Adds |F_r| ≤ F̄ and |τ_r| ≤ 2 w F̄ for each entry r at knot points k = 0, …, n − 2, where
    F̄ = num_fingers · FORCE_COMPONENT_BOUND and w is the workspace's half width."""
    force_bound = problem.num_fingers * FORCE_COMPONENT_BOUND
    torque_bound = 2 * problem.workspace_half_width * force_bound
    for k in range(len(variables.poses) - 1):
        prog.AddBoundingBoxConstraint(-force_bound, force_bound, variables.finger_forces[k])
        prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, variables.finger_torques[k])


def _object_segment_bounds_program(problem: SpatialManipulationProblem, state: ObjectState, n: int) -> StateProgram:
    return with_only_bounding_boxes(*_object_segment_program(problem, state, n))


def _object_states_holding_pose(
    problem: SpatialManipulationProblem,
    states: list[ObjectState],
    n: int,
    k: int,
    pose: npt.NDArray[np.float64],
) -> list[ObjectState]:
    """Returns the states whose constraints on the pose at knot point k hold at pose."""

    def holds_pose(state: ObjectState) -> bool:
        prog, variables = _object_segment_program(problem, state, n)
        return holds_values(prog, variables.poses[k], pose)

    return [state for state in states if holds_pose(state)]


def add_finger_segment_constraints(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, state: FingerState, n: int
) -> FingerSegmentVariables:
    """Adds one finger's variables, constraints and cost over a segment of n knot points.

    In contact with face i, x is fixed over the segment and on the face, fₖ is in the face's
    friction pyramid with |fₖ| ≤ FORCE_COMPONENT_BOUND entrywise for k < n − 1, and
    τₖ = (x − r nᵢ) × fₖ, where r is the finger radius and nᵢ the face's outward normal. Free beyond
    face i, each xₖ is beyond the face and in the workspace, and f = τ = 0. The cost is the weighted
    sum of ‖xₖ₊₁ − xₖ‖² and ‖fₖ‖², as in spatial_manipulation.
    """
    if state.is_contact:
        x = prog.NewContinuousVariables(3, "x")
        add_contact_position_constraints(prog, problem, x, state.face_idx)
        normal, _, _ = problem.face(state.face_idx)
        contact_point = x - problem.finger_radius * normal
        torque_bound = 2 * problem.workspace_half_width * FORCE_COMPONENT_BOUND
        fs, taus = [], []
        for k in range(n - 1):
            f = prog.NewContinuousVariables(3, f"f_{k}")
            tau = prog.NewContinuousVariables(3, f"tau_{k}")
            add_contact_force_constraints(prog, problem, f, state.face_idx)
            prog.AddBoundingBoxConstraint(-FORCE_COMPONENT_BOUND, FORCE_COMPONENT_BOUND, f)
            prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, tau)
            for row in tau - cross(contact_point, f):
                prog.AddConstraint(row == 0)
            prog.AddQuadraticCost(problem.force_weight * (f @ f), is_convex=True)
            fs.append(f)
            taus.append(tau)
        return FingerSegmentVariables(
            xs=np.array([x] * n),
            fs=np.array(fs + [np.zeros(3)], dtype=object),
            taus=np.array(taus + [np.zeros(3)], dtype=object),
        )
    xs = [prog.NewContinuousVariables(3, f"x_{k}") for k in range(n)]
    for x in xs:
        add_free_constraints(prog, problem, x, state.face_idx)
    for x, next_x in zip(xs[:-1], xs[1:]):
        prog.AddQuadraticCost(problem.finger_displacement_weight * ((next_x - x) @ (next_x - x)), is_convex=True)
    return FingerSegmentVariables(
        xs=np.array(xs),
        fs=np.zeros((n, 3), dtype=object),
        taus=np.zeros((n, 3), dtype=object),
    )


def _free_states_holding_position(
    problem: SpatialManipulationProblem,
    states: list[FingerState],
    n: int,
    position: npt.NDArray[np.float64],
) -> list[FingerState]:
    """Returns the free states whose constraints on x at the first knot point hold at position."""

    def holds_position(state: FingerState) -> bool:
        prog = MathematicalProgram()
        variables = add_finger_segment_constraints(prog, problem, state, n)
        return holds_values(prog, variables.xs[0], position)

    return [state for state in states if not state.is_contact and holds_position(state)]


def _finger_segment_bounds_program(problem: SpatialManipulationProblem, state: FingerState, n: int) -> StateProgram:
    """Returns the finger's variables over a segment and the box of their bounds, with each entry
    of x in [−w, w], where w is the workspace's half width, and no costs."""
    prog = MathematicalProgram()
    variables = add_finger_segment_constraints(prog, problem, state, n)
    bound = problem.workspace_half_width
    for x in variables.xs:
        prog.AddBoundingBoxConstraint(-bound, bound, x)
    return with_only_bounding_boxes(prog, variables)


def _pair_programs_by_segment(
    problem: SpatialManipulationProblem,
    object_states: list[list[ObjectState]],
    states_of_finger: list[list[FingerState]],
    num_segments: int,
    n: int,
    with_object_cost: bool,
    with_contact_force_cost: bool,
    all_fingers_free: list[bool],
    initial_values: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    final_pose: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> list[_PairPrograms]:
    """Returns, per segment s, the pair programs of _pair_programs of the box states
    object_states[s] and the finger states states_of_finger[s].

    - In the first segment, initial_values fixes the box's pose and the finger's position at the
      first knot point.
    - In the last segment, final_pose fixes the box's pose at the last knot point.
    - When the linear equalities of every pair program of a segment fix the box's pose, or the
      finger's position, at the last knot point to one value, the next segment's pair programs
      fix it at their first knot point to that value.
    - In a segment where all_fingers_free is true, the pair programs fix F = 0 and τ = 0.

    Segments with the same fixed values, states and entry of all_fingers_free share one result.
    """
    first_pose, first_finger_position = initial_values
    cache: dict[tuple, _PairPrograms] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose if segment == num_segments - 1 else None
        key = tuple(
            None if values is None else tuple(np.round(values, 9))
            for values in (first_pose, first_finger_position, last_pose)
        ) + (all_fingers_free[segment], tuple(object_states[segment]), tuple(states_of_finger[segment]))
        if key not in cache:
            cache[key] = _pair_programs(
                problem,
                object_states[segment],
                states_of_finger[segment],
                n,
                with_object_cost,
                with_contact_force_cost,
                all_fingers_free[segment],
                first_pose,
                first_finger_position,
                last_pose,
                num_mosek_threads,
            )
        pair_programs = cache[key]
        by_segment.append(pair_programs)
        first_pose, first_finger_position = pair_programs.last_pose, pair_programs.last_finger_position
    return by_segment


def _pair_programs(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    states_of_finger: list[FingerState],
    n: int,
    with_object_cost: bool,
    with_contact_force_cost: bool,
    fingers_free: bool,
    first_pose: npt.NDArray[np.float64] | None,
    first_finger_position: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    num_mosek_threads: int,
) -> _PairPrograms:
    """Returns the relaxed program of each pair of a box state and a finger state that can occur
    together in a segment, as _pair_program builds it, and the values that the linear equalities of
    every pair's nonconvex program fix at the last knot point.

    A pair cannot occur when the box is flat on face i and the finger is on or beyond face i, where
    the table is, or when MOSEK reports the pair's relaxed set infeasible.
    """
    nonconvex = {
        (o, f): _pair_nonconvex_program(
            problem,
            o,
            f,
            n,
            with_object_cost,
            with_contact_force_cost,
            fingers_free,
            first_pose,
            first_finger_position,
            last_pose,
            previous_object_state=None,
        )
        for o in object_states
        for f in states_of_finger
        if not (len(o.faces) == 1 and f.face_idx == o.faces[0])
    }
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    programs = {}
    for pair, (pair_prog, variables) in nonconvex.items():
        relaxed = _relaxed_pair_program(pair_prog, variables, n)
        if not is_infeasible(relaxed.convex_program, options):
            programs[pair] = relaxed
    kept = [nonconvex[pair] for pair in programs]
    return _PairPrograms(
        programs,
        _value_fixed_in_all([(p, v.object_variables.poses[-1]) for p, v in kept]),
        _value_fixed_in_all([(p, v.finger_variables.xs[-1]) for p, v in kept]),
    )


def _pair_nonconvex_program(
    problem: SpatialManipulationProblem,
    object_state: ObjectState,
    finger_state: FingerState,
    n: int,
    with_object_cost: bool,
    with_contact_force_cost: bool,
    fingers_free: bool,
    first_pose: npt.NDArray[np.float64] | None,
    first_finger_position: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    previous_object_state: ObjectState | None,
) -> tuple[MathematicalProgram, _PairVariables]:
    """Returns the joint program of a box state and a finger state over a segment, and its
    variables.

    The joint program holds the box's constraints with the orientation constraints of its state,
    the finger's constraints, and the finger-table constraint (p + R x)_z ≥ r at every knot point,
    where p and R are the box's pose, x the finger's position and r its radius. Let f and τ_f be
    the finger's force and torque.

    - With one finger, F = f and τ = τ_f.
    - With several fingers, F and τ have the bounds of _add_finger_force_and_torque_bounds.
    - If fingers_free, F = 0 and τ = 0.
    - If given, first_pose fixes the box's pose and first_finger_position fixes x at the first
      knot point, and last_pose fixes the box's pose at the last knot point.
    - If given, the box's pose at the first knot point also meets the constraints of
      add_object_pose_constraints for previous_object_state.

    Its costs are the box's if with_object_cost, and the finger's, except the force cost of a
    finger in contact when not with_contact_force_cost.
    """
    prog, obj = _object_segment_program(problem, object_state, n)
    if not with_object_cost:
        for cost in prog.GetAllCosts():
            prog.RemoveCost(cost)
    num_costs = len(prog.GetAllCosts())
    finger = add_finger_segment_constraints(prog, problem, finger_state, n)
    if finger_state.is_contact and not with_contact_force_cost:
        for cost in prog.GetAllCosts()[num_costs:]:
            prog.RemoveCost(cost)
    for pose, x in zip(obj.poses, finger.xs):
        prog.AddConstraint(point_in_world(pose, x)[2] >= problem.finger_radius)
    if problem.num_fingers == 1:
        for k in range(n - 1):
            prog.AddLinearEqualityConstraint(obj.finger_forces[k] - finger.fs[k], np.zeros(3))
            prog.AddLinearEqualityConstraint(obj.finger_torques[k] - finger.taus[k], np.zeros(3))
    if fingers_free:
        for k in range(n - 1):
            prog.AddLinearEqualityConstraint(obj.finger_forces[k], np.zeros(3))
            prog.AddLinearEqualityConstraint(obj.finger_torques[k], np.zeros(3))
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(obj.poses[0], first_pose)
    if first_finger_position is not None:
        prog.AddLinearEqualityConstraint(finger.xs[0], first_finger_position)
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(obj.poses[-1], last_pose)
    if previous_object_state is not None:
        add_object_pose_constraints(prog, problem, previous_object_state, obj.poses[0])
    return prog, _PairVariables(obj, finger)


def _relaxed_pair_program(prog: MathematicalProgram, variables: _PairVariables, n: int) -> StateProgram:
    """Returns the equality coordinates relaxation of a pair's program, with one moment matrix per
    pair of consecutive knot points, with its costs removed and returned.

    NOTE: The equality coordinates relaxation eliminates the coordinates that the linear
    equalities fix, so its moment matrices can be positive definite.
    """

    def entries(k: int) -> list[object]:
        return _object_entries(variables.object_variables, k) + _finger_entries(variables.finger_variables, k)

    groups = [
        Variables([e for e in entries(k) + entries(k + 1) if isinstance(e, Variable)]) for k in range(n - 1)
    ]
    relaxation = make_equality_coordinate_relaxation(prog, groups, "pivot")
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    return StateProgram(variables, relaxation, costs)


def _value_fixed_in_all(
    programs_and_entries: list[tuple[MathematicalProgram, npt.NDArray[np.object_]]],
) -> npt.NDArray[np.float64] | None:
    """Returns the value to which the linear equalities of every program fix its entries, or None
    if some program leaves them free or two fix them to different values."""
    values = [value_fixed_by_linear_equalities(prog, entries) for prog, entries in programs_and_entries]
    if not values or any(v is None for v in values):
        return None
    if not all(np.allclose(v, values[0], atol=1e-9) for v in values):
        return None
    return values[0]


def _add_pairwise_coupling(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_edges: list[GraphEdge],
    pair_programs: dict[tuple[ObjectState, FingerState], StateProgram],
    transition_programs: dict[tuple[ObjectState, ObjectState, FingerState], StateProgram],
) -> dict[tuple[ObjectState | None, ObjectState, FingerState], VertexCopy]:
    """Couples the box's and one finger's vertices of a segment through a set per pair of states and
    per pair of an edge between two box states and a finger state, and returns the pairs' weights
    and scaled points as copies, keyed (o, o′, σ) for the edge o → o′ and (None, o′, σ) otherwise.

    Let P_o′σ be the set of the pair (o′, σ) of pair_programs, and P_oo′σ the set of the edge
    o → o′, o ≠ o′, and σ of transition_programs, for the vertices in the segment.

    - Each pair has a weight y ≥ 0 and a point z ∈ y P.
    - The weights of the pairs (None, o′, σ) summed over σ equal the flows of the edges into the
      box's vertex (segment, o′) from o′ or the source. The weights of the pairs (o, o′, σ) summed
      over σ equal the flow of the edge o → o′. The box variables of z sum the same way to the
      scaled variables of the copies on those edges.
    - The weights of all pairs with finger state σ equal the flow into the finger's vertex
      (segment, σ), and their finger variables sum to the copies' scaled variables.
    - Each pair carries the costs of its program, in perspective form.

    A plan has one edge into its box vertex and one finger state σ. The pair of that edge and σ has
    weight 1 and the plan's point, and every other pair has weight 0. So every sum holds.
    """
    copies_by_edge_states: dict[tuple[ObjectState | None, ObjectState], list[VertexCopy]] = {}
    for edge in object_edges:
        if edge.v is None or edge.v.segment != segment:
            continue
        o = None if edge.u is None or edge.u.state == edge.v.state else edge.u.state
        copies_by_edge_states.setdefault((o, edge.v.state), []).append(edge.v)
    finger_copies = incoming_copies_by_state(finger_edges, segment)

    def program(o: ObjectState | None, next_o: ObjectState, f: FingerState) -> StateProgram | None:
        if o is None:
            return pair_programs.get((next_o, f))
        return transition_programs.get((o, next_o, f))

    pairs = {}
    for o, next_o in copies_by_edge_states:
        for f in finger_copies:
            pair_program = program(o, next_o, f)
            if pair_program is not None:
                pairs[(o, next_o, f)] = add_pair(prog, segment, (o, next_o, f), pair_program)
    for (o, next_o), copies in copies_by_edge_states.items():
        add_sum_equalities(
            prog,
            [pair for (pair_o, pair_next_o, _), pair in pairs.items() if (pair_o, pair_next_o) == (o, next_o)],
            lambda pair: _object_entries(pair.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for f, copies in finger_copies.items():
        add_sum_equalities(
            prog,
            [pair for (_, _, pair_f), pair in pairs.items() if pair_f == f],
            lambda pair: _finger_entries(pair.variables.finger_variables),
            copies,
            lambda copy: _finger_entries(copy.variables),
        )
    return pairs


def _transition_programs(
    problem: SpatialManipulationProblem,
    segment: int,
    n: int,
    object_edges: list[GraphEdge],
    pair_programs: dict[tuple[ObjectState, FingerState], StateProgram],
    with_object_cost: bool,
    with_contact_force_cost: bool,
    fingers_free: bool,
    first_values: tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None],
    last_pose: npt.NDArray[np.float64] | None,
    num_mosek_threads: int,
    cache: dict[tuple, StateProgram | None],
) -> dict[tuple[ObjectState, ObjectState, FingerState], StateProgram]:
    """Returns, for each edge from a box state o to a box state o′ ≠ o into the segment and each
    finger state σ with a pair (o′, σ) in pair_programs, the relaxation of _pair_nonconvex_program
    for (o′, σ) with the first pose also meeting o's constraints of add_object_pose_constraints,
    with its costs removed and returned.

    The program takes with_object_cost, with_contact_force_cost, fingers_free, first_values (the
    box's pose and the finger's position at the first knot point, where not None) and last_pose as
    the segment's pair programs do. An entry is left out when MOSEK reports its set infeasible.
    cache holds the results of earlier calls for this problem, keyed by the arguments, with None
    for an infeasible set.

    In a plan with box state o in segment − 1, o′ in the segment, and finger state σ, the segments
    share the boundary pose. So the first pose of the segment meets o's pose constraints, and the
    plan's point in the segment is in the program's relaxation.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    first_pose, first_finger_position = first_values
    values_key = tuple(
        None if values is None else tuple(np.round(values, 9))
        for values in (first_pose, first_finger_position, last_pose)
    )
    transitions = {
        (edge.u.state, edge.v.state)
        for edge in object_edges
        if edge.u is not None and edge.v is not None and edge.v.segment == segment and edge.u.state != edge.v.state
    }
    programs = {}
    for o, next_o in transitions:
        for next_o_of_pair, f in pair_programs:
            if next_o_of_pair != next_o:
                continue
            key = (o, next_o, f, n, with_object_cost, with_contact_force_cost, fingers_free) + values_key
            if key not in cache:
                nonconvex, variables = _pair_nonconvex_program(
                    problem,
                    next_o,
                    f,
                    n,
                    with_object_cost,
                    with_contact_force_cost,
                    fingers_free,
                    first_pose,
                    first_finger_position,
                    last_pose,
                    previous_object_state=o,
                )
                relaxed = _relaxed_pair_program(nonconvex, variables, n)
                cache[key] = None if is_infeasible(relaxed.convex_program, options) else relaxed
            if cache[key] is not None:
                programs[(o, next_o, f)] = cache[key]
    return programs


def _contact_face(state: FingerState) -> int | None:
    """Returns the face the finger touches, or None when it is free."""
    return state.face_idx if state.is_contact else None


def _contact_face_programs_by_segment(
    problem: SpatialManipulationProblem,
    object_states: list[list[ObjectState]],
    pair_programs: list[list[_PairPrograms]],
    num_segments: int,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    final_pose: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> list[dict[tuple, StateProgram]]:
    """Returns, per segment, the program of _contact_face_program of each tuple (o, c₀, …, c_{J−1})
    of a box state o of object_states[segment] and, per finger j, the face cⱼ it touches or None
    when it is free.

    The tuple is kept only if, for every finger j, some pair (o, σ) of pair_programs has a state σ
    with contact face cⱼ, and MOSEK does not report its set infeasible. The box's pose is fixed at
    the first knot point of a segment to the value that the linear equalities of every pair
    program of finger 0 fix at the last knot point of the previous segment, to initial_pose in the
    first segment, and to final_pose at the last knot point of the last segment.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    first_pose: npt.NDArray[np.float64] | None = initial_pose
    cache: dict[tuple, dict[tuple, StateProgram]] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose if segment == num_segments - 1 else None
        segment_pairs = [pair_programs[j][segment].programs for j in range(problem.num_fingers)]
        key = tuple(None if values is None else tuple(np.round(values, 9)) for values in (first_pose, last_pose)) + tuple(
            id(pairs) for pairs in segment_pairs
        )
        if key not in cache:
            candidates = [
                (o, *faces)
                for o in object_states[segment]
                for faces in itertools.product(
                    *[
                        sorted(
                            {_contact_face(f) for (pair_o, f) in pairs if pair_o == o},
                            key=lambda face: -1 if face is None else face,
                        )
                        for pairs in segment_pairs
                    ]
                )
            ]
            programs = {
                states: _contact_face_program(problem, states[0], states[1:], n, first_pose, last_pose)
                for states in candidates
            }
            cache[key] = {
                states: program
                for states, program in programs.items()
                if not is_infeasible(program.convex_program, options)
            }
        by_segment.append(cache[key])
        first_pose = pair_programs[0][segment].last_pose
    return by_segment


def _contact_face_program(
    problem: SpatialManipulationProblem,
    object_state: ObjectState,
    contact_faces: tuple[int | None, ...],
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the joint program of a box state and, per
    finger j, contact with face contact_faces[j] or no contact (None), over a segment, with its
    costs removed and returned.

    The joint program holds the box's constraints with the orientation constraints of its state,
    the contact constraints of add_finger_segment_constraints of each finger in contact, and, at
    each knot point k = 0, …, n − 2, F = Σⱼ fⱼ and τ = Σⱼ τⱼ in B, with f = 0 and τ = 0 for a free
    finger. It does not hold the finger-table constraints. If given, first_pose fixes the box's pose
    at the first knot point and last_pose at the last. The relaxation has one moment matrix per
    pair of consecutive knot points, over the box's entries and those of every finger in contact.
    Its costs are the box's and the force costs of the fingers in contact.

    A plan's box state o and finger states σⱼ in a segment meet every constraint of the joint
    program of (o, contact face of σ₀, …), since the box's and each finger's constraints of the
    plan include these and F, τ are the fingers' summed forces and torques. So the plan's point is
    in the relaxation.
    """
    prog, obj = _object_segment_program(problem, object_state, n)
    fingers = [
        add_finger_segment_constraints(prog, problem, FingerState(face, True), n)
        for face in contact_faces
        if face is not None
    ]
    for k in range(n - 1):
        prog.AddLinearEqualityConstraint(
            obj.finger_forces[k] - sum((finger.fs[k] for finger in fingers), np.zeros(3)), np.zeros(3)
        )
        prog.AddLinearEqualityConstraint(
            obj.finger_torques[k] - sum((finger.taus[k] for finger in fingers), np.zeros(3)), np.zeros(3)
        )
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(obj.poses[0], first_pose)
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(obj.poses[-1], last_pose)

    def entries(k: int) -> list[object]:
        return _object_entries(obj, k) + [e for finger in fingers for e in _finger_entries(finger, k)]

    groups = [
        Variables([e for e in entries(k) + entries(k + 1) if isinstance(e, Variable)]) for k in range(n - 1)
    ]
    relaxation = make_equality_coordinate_relaxation(prog, groups, "pivot")
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    finger_variables = iter(fingers)
    return StateProgram(
        (obj, tuple(None if face is None else next(finger_variables) for face in contact_faces)),
        relaxation,
        costs,
    )


def _add_contact_face_coupling(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    contact_face_programs: dict[tuple, StateProgram],
) -> dict[tuple, VertexCopy]:
    """Couples the box's and every finger's vertices of a segment through a set per tuple of
    _contact_face_programs_by_segment, and returns the tuples' weights and scaled points as copies.

    The tuples with the box state o have weights summing to the flow into (segment, o) and box
    variables summing to the box's scaled variables on the incoming edges of (segment, o). For
    each finger j and face i, the tuples with cⱼ = i have weights summing to the flow into finger
    j's vertex of the segment in contact with face i, and finger variables summing to that
    vertex's scaled variables. The tuples with cⱼ = None have weights summing to the flows into
    finger j's free vertices.

    In a plan, the tuple of the plan's states has weight 1 and every other tuple weight 0, and its
    variables are the plan's. So each sum equals the plan's flows and variables.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = [incoming_copies_by_state(edges, segment) for edges in finger_graphs]
    tuples = {
        states: add_pair(prog, segment, states, program)
        for states, program in contact_face_programs.items()
        if states[0] in object_copies
        and all(any(_contact_face(f) == face for f in copies) for face, copies in zip(states[1:], finger_copies))
    }
    for o, copies in object_copies.items():
        add_sum_equalities(
            prog,
            [t for states, t in tuples.items() if states[0] == o],
            lambda t: _object_entries(t.variables[0]),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for j, copies_by_state in enumerate(finger_copies):
        for face in {_contact_face(f) for f in copies_by_state}:
            copies = [c for f, cs in copies_by_state.items() if _contact_face(f) == face for c in cs]
            add_sum_equalities(
                prog,
                [t for states, t in tuples.items() if states[1 + j] == face],
                lambda t, j=j, face=face: [] if face is None else _finger_entries(t.variables[1][j]),
                copies,
                lambda copy, face=face: [] if face is None else _finger_entries(copy.variables),
            )
    return tuples


def _object_entries(variables: ObjectSegmentVariables, k: int | None = None) -> list[object]:
    """Returns the box's entries of knot point k, or of all knot points, in a fixed order."""
    knots = range(len(variables.poses)) if k is None else [k]
    return [
        entry
        for i in knots
        for entry in [
            *variables.poses[i],
            *variables.table_forces[i].flatten(),
            *variables.finger_forces[i],
            *variables.finger_torques[i],
        ]
    ]


def _finger_entries(variables: FingerSegmentVariables, k: int | None = None) -> list[object]:
    """Returns the finger's entries of knot point k, or of all knot points, in a fixed order, with
    a variable that several knot points share, such as x in contact, listed once."""
    knots = range(len(variables.xs)) if k is None else [k]
    entries = [e for i in knots for e in [*variables.xs[i], *variables.fs[i], *variables.taus[i]]]
    seen: set[int] = set()
    unique = []
    for entry in entries:
        if isinstance(entry, Variable):
            if entry.get_id() in seen:
                continue
            seen.add(entry.get_id())
        unique.append(entry)
    return unique


def _relaxed_knot_points(
    result: MathematicalProgramResult,
    object_path: list[VertexCopy],
    finger_paths: list[list[VertexCopy]],
    n: int,
) -> list[npt.NDArray[np.float64]]:
    """Returns the first moments of the relaxation on the paths' vertices, one entry per segment
    and knot point, ordered as knot_point_values.

    Each value is the scaled variable of the copy on the path divided by its edge's flow.
    """
    knot_points = []
    for segment, object_copy in enumerate(object_path):
        obj = object_copy.variables
        finger_copies = [path[segment] for path in finger_paths]

        def values(copy: VertexCopy, entries: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
            return np.array([copy.unscaled_value(result, e) for e in np.asarray(entries).flatten()])

        for k in range(n):
            knot_points.append(
                knot_point_values(
                    values(object_copy, obj.poses[k]),
                    np.array([values(c, c.variables.xs[k]) for c in finger_copies]),
                    np.array([values(c, c.variables.fs[k]) for c in finger_copies]),
                    values(object_copy, obj.table_forces[k]),
                )
            )
    return knot_points
