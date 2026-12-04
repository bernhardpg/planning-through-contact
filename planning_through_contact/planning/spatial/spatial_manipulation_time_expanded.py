"""A time-expanded graph for the box's states of contact with the table and one per finger in 3D, coupled by a set per
pair of states.

The box and each finger have their own time-expanded graph over the same segments. A graph has a
vertex per segment and state, and a flow and a copy of the vertex sets per edge. The box's states
are flat on a face, pivoting on an edge, or resting on a corner, with the contacts sticking.
Optionally, the box flat on a face also slides along ±x or ±y, or slides while it turns about z.
With a table edge, the box can also be flat on a face and overhang the edge, or be lifted. A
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
  the table is, unless the box overhangs and the finger is beyond the table's edge. A pair is also
  left out when MOSEK reports its set infeasible. A vertex with no pair is left out of the
  graphs, since its flow can then only be 0.
- When the linear equalities of every pair program of a segment fix the box's pose, or the finger's
  position, at the last knot point to one value, every pair program of the next segment fixes it at
  the first knot point to that value.
- When every finger vertex of a segment is free, every pair program of the segment fixes F = 0 and
  τ = 0.
"""

# TODO: Move the types and functions that repeat those of vertical_plane_manipulation_time_expanded
# (RoundingCandidate, PlanResult, NoPathThroughGraphsError, NoAllowedSequenceError,
# ObjectGraphResult, TriedObjectSequence, ObjectStatesThenFingersResult, the search loop of
# plan_object_states_then_fingers, _vertex_key, _new_object_state_sequence,
# _restriction_and_rounding, _add_force_and_torque_coupling, _object_states_holding_pose,
# _finger_segment_bounds_program, _value_fixed_in_all, _contact_face, _finger_states_per_segment)
# into one module that both use.

import contextlib
import itertools
import logging
import time
from concurrent.futures import Executor, ProcessPoolExecutor
from functools import partial
from typing import Any, Callable, Hashable, NamedTuple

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
    follow_largest_flow,
    holds_values,
    incoming_copies,
    incoming_copies_by_state,
    is_infeasible,
    paths_from_pair_weights,
    sample_path,
    value_fixed_by_linear_equalities,
    vertices_on_paths,
    vertices_with_pairs,
    with_only_bounding_boxes,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    RelaxationMethod,
    RestrictionSolution,
    RoundingSolution,
)
from planning_through_contact.planning.spatial.spatial_manipulation import (
    SLIDING_WHILE_TURNING,
    STICKING,
    TABLE_SLIDING_DIRECTIONS,
    ObjectSegmentVariables,
    ObjectState,
    SpatialManipulationProblem,
    add_contact_force_constraints,
    add_contact_position_constraints,
    add_distance_to_object_cost,
    add_finger_table_constraint,
    add_free_constraints,
    add_object_knot_point_pose_constraints,
    add_object_pose_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    contact_faces,
    corners_on_table_at_last_knot_point,
    cross,
    knot_point_values,
    object_edge_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)

NUM_FACES = 6
# MOSEK's value of MSK_IPAR_INTPNT_ORDER_METHOD that tries graph partitioning to order the
# interior point factorization.
MOSEK_ORDER_METHOD_TRY_GRAPHPAR = 3
# The number of entries of a pose (p, R): 3 for p and 9 for R.
POSE_SIZE = 12
# The largest violation of a linear equality on a fixed pose that counts as satisfied.
POSE_EQUALITY_TOL = 1e-6

_logger = logging.getLogger(__name__)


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
    rounded: RoundingSolution


class PlanResult(NamedTuple):
    """The outcome of the graphs' relaxation, with MOSEK's own status and time, and of rounding
    each candidate sequence of states.

    relaxed_cost is a lower bound on the cost of every plan through the graphs' states.
    relaxed_mosek_rescode and relaxed_mosek_solution_status are MOSEK's response code and solution
    status.
    graph_build_wall_time includes the solves that check which pair sets are infeasible.
    rounding_wall_time is the wall time in seconds to pick the sequences, then to solve the
    restriction and run SNOPT on each, until the last one finishes.
    num_pairs_per_segment counts the pairs of each segment, summed over the fingers, and
    num_contact_face_sets_per_segment the sets of _add_contact_face_coupling, or is empty without
    them.
    A candidate's is_largest_weight says whether it takes the pairs of largest weight.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_solution_result: str
    relaxed_mosek_rescode: int
    relaxed_mosek_solution_status: int
    relaxed_mosek_time: float
    graph_build_wall_time: float
    rounding_wall_time: float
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


def all_object_states(problem: SpatialManipulationProblem, include_corner_states: bool) -> list[ObjectState]:
    """Returns these states:

    - sticking flat on every face, pivoting on the edge of every two adjacent faces, and, if
      include_corner_states, resting on the corner of every three pairwise adjacent faces
    - if problem.allow_table_sliding, flat on every face and sliding in every direction of
      TABLE_SLIDING_DIRECTIONS
    - if problem.allow_table_sliding_while_turning, flat on every face and sliding while turning
      about z
    - with a table edge, flat on every face i and overhanging with every adjacent face j, sticking
      and, if problem.allow_table_sliding, sliding along ±x, and lifted

    If problem.faces_in_object_states is given, only the states whose faces and overhang face are
    all in problem.faces_in_object_states are returned.

    NOTE: An overhang that slides along ±y is left out.

    Two faces are adjacent when their normals are on different axes, as face i's normal is on axis
    ⌊i/2⌋.
    """
    states = [ObjectState((i,)) for i in range(NUM_FACES)]
    if problem.allow_table_sliding:
        states += [ObjectState((i,), d) for i in range(NUM_FACES) for d in TABLE_SLIDING_DIRECTIONS]
    if problem.allow_table_sliding_while_turning:
        states += [ObjectState((i,), SLIDING_WHILE_TURNING) for i in range(NUM_FACES)]
    if problem.table_edge_x is not None:
        sliding = (STICKING, (1, 0, 0), (-1, 0, 0)) if problem.allow_table_sliding else (STICKING,)
        states += [
            ObjectState((i,), d, j)
            for i in range(NUM_FACES)
            for j in range(NUM_FACES)
            if _on_distinct_axes((i, j))
            for d in sliding
        ]
        states.append(ObjectState(()))
    states += [ObjectState(faces) for faces in itertools.combinations(range(NUM_FACES), 2) if _on_distinct_axes(faces)]
    if include_corner_states:
        states += [
            ObjectState(faces) for faces in itertools.combinations(range(NUM_FACES), 3) if _on_distinct_axes(faces)
        ]
    if problem.faces_in_object_states is not None:
        allowed = set(problem.faces_in_object_states)
        states = [
            state
            for state in states
            if set(state.faces) <= allowed and (state.overhang_face is None or state.overhang_face in allowed)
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

    The states that slide or overhang, and lifted, have these next states:

    - Sticking flat on face i also goes to flat on face i sliding in every direction, to the
      sticking overhangs on face i, and, with a table edge, to lifted.
    - Sliding flat on face i goes to itself, to sticking flat on face i, and to the overhangs on
      face i with the same sliding.
    - An overhang on face i with overhang face j goes to itself, to flat on face i with its sliding,
      and to the other overhangs on face i with overhang face j when one of the two sticks. A sticking
      overhang also goes to lifted.
    - Lifted goes to itself and to every sticking flat state, overhanging or not.

    NOTE: Real plans that pivot from an overhang or a sliding state, go from one sliding state to
    another with no sticking segment between them, or lift the box from or set it down on an edge, a
    corner or a sliding state, have no path in the box's graph.
    """
    if not state.faces:
        return [s for s in states if not s.faces or (len(s.faces) == 1 and s.sliding == STICKING)]
    if state.overhang_face is not None:
        return [
            s
            for s in states
            if s.faces == state.faces
            and (
                (s.overhang_face == state.overhang_face and (s == state or state.sliding == STICKING or s.sliding == STICKING))
                or (s.overhang_face is None and s.sliding == state.sliding)
            )
        ] + ([s for s in states if not s.faces] if state.sliding == STICKING else [])
    faces = set(state.faces)
    flat_overhangs = [
        s for s in states if s.overhang_face is not None and s.faces == state.faces and s.sliding == state.sliding
    ]
    lifted = [s for s in states if not s.faces] if len(state.faces) == 1 and state.sliding == STICKING else []
    non_overhangs = [s for s in states if s.overhang_face is None and s.faces]
    if state.sliding != STICKING:
        return [s for s in non_overhangs if s == state or (s.faces == state.faces and s.sliding == STICKING)] + flat_overhangs
    return (
        [
            s
            for s in non_overhangs
            if (set(s.faces) <= faces or faces <= set(s.faces)) and (s.sliding == STICKING or s.faces == state.faces)
        ]
        + flat_overhangs
        + lifted
    )


def finger_states(problem: SpatialManipulationProblem) -> list[FingerState]:
    """Returns in contact with and free beyond every face, and, with a table edge, each of these
    beyond the table's edge too. If problem.finger_contact_faces is given, the states in contact are
    only those with a face in problem.finger_contact_faces."""
    states = [FingerState(i, is_contact) for i in range(NUM_FACES) for is_contact in (False, True)]
    if problem.table_edge_x is not None:
        states += [state._replace(beyond_table_edge=True) for state in states]
    return [state for state in states if _finger_contact_allowed(problem, state)]


def _finger_contact_allowed(problem: SpatialManipulationProblem, state: FingerState) -> bool:
    """Returns whether the state is free, or touches a face of the problem's finger_contact_faces."""
    return not state.is_contact or problem.finger_contact_faces is None or state.face_idx in problem.finger_contact_faces


def finger_next_states(problem: SpatialManipulationProblem, state: FingerState) -> list[FingerState]:
    """Returns these states, without those in contact with a face outside
    problem.finger_contact_faces:

    - the state itself and the other state on the same face
    - when free, free beyond each adjacent face, with the state's beyond_table_edge
    - with a table edge, the state with beyond_table_edge flipped
    """
    next_states = [state, state._replace(is_contact=not state.is_contact)]
    if not state.is_contact:
        next_states += [
            FingerState(i, False, state.beyond_table_edge)
            for i in range(NUM_FACES)
            if _on_distinct_axes((state.face_idx, i))
        ]
    if problem.table_edge_x is not None:
        next_states.append(state._replace(beyond_table_edge=not state.beyond_table_edge))
    return [next_state for next_state in next_states if _finger_contact_allowed(problem, next_state)]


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
    object_state_sequence: list[ObjectState] | None = None,
    program_cache: dict | None = None,
    rounding_executor: Executor | None = None,
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the pairs' weights, and rounds each.

    Poses are ordered as pose_values and finger positions are in B. The sequences are the one of
    largest pair weights and up to num_sampled_paths more, as paths_from_pair_weights picks them.
    A sequence is rounded only if the problem allows the contact faces of its fingers in every
    segment, as SpatialManipulationProblem.allows_contact_faces says. Raises
    NoAllowedSequenceError if the problem allows no sequence picked from the relaxation.

    Rounding a sequence solves its convex restriction with the equality coordinates relaxation and
    then runs SNOPT from the restriction's first moments.

    With couple_contact_faces, which needs several fingers, each segment also has a set per tuple
    of a box state and the contact face of every finger, as _contact_face_programs_by_segment
    builds them, coupled as _add_contact_face_coupling does. The tuples then carry the box's costs
    and the force costs of the fingers in contact, and the pairs only the costs of free fingers.

    If object_state_sequence is given, the box's graph has only the vertex of that state in each
    segment, so the graphs choose only the fingers' states. It raises NoPathThroughGraphsError when
    no path of the box's graph then has a pair with a path through every finger's graph.

    program_cache, if given, holds the pair, transition and contact face programs, with None for
    those whose sets MOSEK reports infeasible, keyed by everything they depend on. Calls of plan on
    the same problem with the same program_cache build each program once. If rounding_executor is
    given, the sequences are rounded in its worker processes.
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
        object_state_sequence,
        {} if program_cache is None else program_cache,
    )
    if problem.num_fingers > 1:
        _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
        _add_force_and_torque_coupling_at_last_knot_point(prog, [finger_pairs[-1] for finger_pairs in pairs])
    build_wall_time = time.time() - graph_start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve eliminator can return a solution of prog that MOSEK reports optimal but
    # that violates linear equality constraints.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    options.SetOption(MosekSolver.id(), "MSK_IPAR_INTPNT_ORDER_METHOD", MOSEK_ORDER_METHOD_TRY_GRAPHPAR)
    result = MosekSolver().Solve(prog, solver_options=options)
    rounding_start = time.time()
    paths = paths_from_pair_weights(
        object_edges,
        finger_graphs,
        pairs,
        result,
        num_sampled_paths,
        follows_object_state=_follows_object_state,
    )
    # Each entry is (is_largest_weight, object_path, finger_paths). The first path of
    # paths_from_pair_weights takes the pairs of largest weight.
    allowed_paths = [
        (i == 0, object_path, finger_paths)
        for i, (object_path, finger_paths) in enumerate(paths)
        if all(
            problem.allows_contact_faces(contact_faces(fingers))
            for fingers in _finger_states_per_segment(finger_paths)
        )
    ]
    if not allowed_paths:
        raise NoAllowedSequenceError(
            "Every sequence picked from the relaxation has contact faces that the problem does not "
            "allow, so none is rounded."
        )
    rounding_arguments = [
        (
            problem,
            [copy.state for copy in object_path],
            _finger_states_per_segment(finger_paths),
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
        )
        for _, object_path, finger_paths in allowed_paths
    ]
    restrictions_and_roundings = (
        list(rounding_executor.map(_restriction_and_rounding, *zip(*rounding_arguments)))
        if rounding_executor is not None and rounding_arguments
        else [_restriction_and_rounding(*arguments) for arguments in rounding_arguments]
    )
    candidates = [
        RoundingCandidate(
            is_largest,
            arguments[1],
            arguments[2],
            _relaxed_knot_points(problem, result, object_path, finger_paths, n),
            restriction,
            rounded,
        )
        for (is_largest, object_path, finger_paths), arguments, (restriction, rounded) in zip(
            allowed_paths, rounding_arguments, restrictions_and_roundings
        )
    ]
    return PlanResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_solution_result=result.get_solution_result().name,
        relaxed_mosek_rescode=result.get_solver_details().rescode,
        relaxed_mosek_solution_status=result.get_solver_details().solution_status,
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=build_wall_time,
        rounding_wall_time=time.time() - rounding_start,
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


class NoPathThroughGraphsError(ValueError):
    """Raised when no path through the box's graph has a pair with a path through every finger's
    graph, so no plan follows the graphs."""


class NoAllowedSequenceError(RuntimeError):
    """Raised when every sequence of states that plan picks from the relaxation has contact faces
    that the problem does not allow, so plan rounds none."""


class ObjectGraphResult(NamedTuple):
    """The outcome of the relaxation of the graph over the box's states only, with MOSEK's success
    flag and time, and the box's sequence of states of largest flow.

    relaxed_cost is a lower bound on the cost of every plan of plan, as _object_graph_relaxation
    argues. num_vertices and num_edges count the box graph's vertices and edges, and num_sets the
    sets of _add_object_sets.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    num_vertices: int
    num_edges: int
    num_sets: int
    object_state_sequence: list[ObjectState]


class TriedObjectSequence(NamedTuple):
    """A sequence of box states taken from the box graph's flow by plan_object_states_then_fingers:
    the box graph's relaxed cost of the solve it was taken from, and plan's outcome with the box's
    states fixed to it, or None when plan raises NoPathThroughGraphsError or
    NoAllowedSequenceError."""

    object_states: list[ObjectState]
    object_graph_cost: float
    finger_plan: PlanResult | None

    @property
    def rounded_cost(self) -> float:
        """The lowest cost of plan's rounded plans, or infinity if none rounded."""
        if self.finger_plan is None:
            return np.inf
        return min((c.rounded.cost for c in self.finger_plan.candidates if c.rounded.success), default=np.inf)


class ObjectStatesThenFingersResult(NamedTuple):
    """The outcome of plan_object_states_then_fingers.

    - root is the box graph's first relaxation. Its relaxed cost is a lower bound on the cost of
      every plan.
    - best is the rounded plan of lowest cost, or None if none rounded, and best_cost its cost or
      infinity.
    - tried lists the sequences of box states in the order they were tried.
    - stop_reason is "first plan", "time after first plan", "time limit", "no new sequence" or
      "object graph infeasible".
    - num_coarse_solves counts the solves of the box graph. coarse_mosek_time is MOSEK's reported
      time summed over them, and fine_mosek_time over plan's relaxations and the restrictions of
      its rounding. coarse_wall_time and fine_wall_time are the wall times spent on the box graph,
      its build included, and on plan.
    """

    root: ObjectGraphResult
    best: RoundingCandidate | None
    best_cost: float
    tried: list[TriedObjectSequence]
    stop_reason: str
    num_coarse_solves: int
    coarse_mosek_time: float
    fine_mosek_time: float
    coarse_wall_time: float
    fine_wall_time: float


def plan_object_states_then_fingers(
    problem: SpatialManipulationProblem,
    num_segments: int,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    include_corner_states: bool,
    num_sampled_paths: int,
    num_mosek_threads: int,
    num_rounding_processes: int,
    seconds_after_first_plan: float,
    max_seconds: float,
) -> ObjectStatesThenFingersResult:
    """Returns the best rounded plan found by taking sequences of box states from the flow of the
    box graph's relaxation of _object_graph_relaxation and placing the fingers on each with plan.

    Each step solves the box graph, takes the sequence of its largest flow when every edge's flow
    is 0 or 1, and otherwise samples one with sample_path, with the random seed 0, skipping
    sequences already tried. plan then runs with the box's states fixed to the sequence, with the
    contact face sets when there are several fingers, and num_sampled_paths sampled sequences. The
    sequences tried share one program cache, so a program that several of them need is built once,
    and round in a pool of num_rounding_processes processes, each solving its restrictions with
    num_mosek_threads MOSEK threads. If num_rounding_processes is 1, the sequences round in the
    calling process. The best rounded plan sets the upper bound.

    After each sequence, the box graph gets the constraint Σₑ φₑ ≤ T, over the T + 1 edges e of the
    sequence's path from the source to the target. It holds for every plan with other box states,
    since such a plan leaves the path at some edge, and fails only for plans with exactly these
    states. So the constraint removes only the tried sequence.

    The search stops at the first rounded plan if seconds_after_first_plan is 0, and otherwise
    seconds_after_first_plan after it. It also stops after max_seconds, when the box graph becomes
    infeasible, or when 100 samples give no new sequence. The box graph's first relaxed cost is a
    lower bound on every plan's cost. The later ones are not, when a removed sequence has plans that
    rounding missed.

    Raises NoPathThroughGraphsError if no path from an initial state to a final state of the
    box's graph has, in every segment, a state whose set MOSEK does not report infeasible.
    """
    start = time.time()
    relaxation = _object_graph_relaxation(
        problem,
        num_segments,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        include_corner_states,
        num_mosek_threads,
        None,
    )
    coarse_wall_time = relaxation.build_wall_time
    coarse_mosek_time = fine_mosek_time = fine_wall_time = 0.0
    num_coarse_solves = 0
    edges_by_vertices = {(_vertex_key(edge.u), _vertex_key(edge.v)): edge for edge in relaxation.object_edges}
    rng = np.random.default_rng(0)
    tried: list[TriedObjectSequence] = []
    best: RoundingCandidate | None = None
    best_cost = np.inf
    first_plan_time: float | None = None
    root: ObjectGraphResult | None = None
    program_cache: dict = {}
    pool = (
        contextlib.nullcontext(None) if num_rounding_processes == 1 else ProcessPoolExecutor(num_rounding_processes)
    )
    with pool as rounding_executor:
        while True:
            coarse_start = time.time()
            result = MosekSolver().Solve(relaxation.prog, solver_options=relaxation.options)
            coarse_wall_time += time.time() - coarse_start
            coarse_mosek_time += result.get_solver_details().optimizer_time
            num_coarse_solves += 1
            if root is None:
                root = _object_graph_result(relaxation, result)
            if not result.is_success():
                stop_reason = "object graph infeasible"
                break
            sequence = _new_object_state_sequence(relaxation.object_edges, result, rng, [t.object_states for t in tried])
            if sequence is None:
                stop_reason = "no new sequence"
                break
            fine_start = time.time()
            try:
                finger_plan: PlanResult | None = plan(
                    problem,
                    num_segments,
                    n,
                    initial_pose,
                    initial_finger_positions,
                    target_pose,
                    include_corner_states,
                    couple_contact_faces=problem.num_fingers > 1,
                    num_sampled_paths=num_sampled_paths,
                    num_mosek_threads=num_mosek_threads,
                    object_state_sequence=sequence,
                    program_cache=program_cache,
                    rounding_executor=rounding_executor,
                )
            except (NoPathThroughGraphsError, NoAllowedSequenceError):
                finger_plan = None
            fine_wall_time += time.time() - fine_start
            if finger_plan is not None:
                fine_mosek_time += finger_plan.relaxed_mosek_time + sum(
                    c.restriction.mosek_time for c in finger_plan.candidates
                )
            sequence_tried = TriedObjectSequence(sequence, result.get_optimal_cost(), finger_plan)
            tried.append(sequence_tried)
            _logger.info(
                f"{time.time() - start:.0f}s: box L {result.get_optimal_cost():.4g}, fine L "
                f"{finger_plan.relaxed_cost if finger_plan is not None else None}, rounded U "
                f"{sequence_tried.rounded_cost:.4g} | {[s.name() for s in sequence]}"
            )
            if sequence_tried.rounded_cost < best_cost:
                assert finger_plan is not None
                best = min((c for c in finger_plan.candidates if c.rounded.success), key=lambda c: c.rounded.cost)
                best_cost = best.rounded.cost
                first_plan_time = first_plan_time or time.time()
            if first_plan_time is not None and time.time() - first_plan_time >= seconds_after_first_plan:
                stop_reason = "first plan" if seconds_after_first_plan == 0 else "time after first plan"
                break
            if time.time() - start >= max_seconds:
                stop_reason = "time limit"
                break
            path = [None, *enumerate(sequence), None]
            path_edges = [edges_by_vertices[(u, v)] for u, v in zip(path[:-1], path[1:])]
            relaxation.prog.AddLinearConstraint(sum(edge.phi for edge in path_edges) <= len(path_edges) - 1)
    assert root is not None
    return ObjectStatesThenFingersResult(
        root=root,
        best=best,
        best_cost=best_cost,
        tried=tried,
        stop_reason=stop_reason,
        num_coarse_solves=num_coarse_solves,
        coarse_mosek_time=coarse_mosek_time,
        fine_mosek_time=fine_mosek_time,
        coarse_wall_time=coarse_wall_time,
        fine_wall_time=fine_wall_time,
    )


def _vertex_key(copy: VertexCopy | None) -> tuple[int, ObjectState] | None:
    return None if copy is None else (copy.segment, copy.state)


def _new_object_state_sequence(
    object_edges: list[GraphEdge],
    result: MathematicalProgramResult,
    rng: np.random.Generator,
    tried: list[list[ObjectState]],
) -> list[ObjectState] | None:
    """Returns the sequence of the largest flow if every edge's flow is within 1e-6 of 0 or 1 and
    the sequence is not in tried. Otherwise returns the first of up to 100 sequences of sample_path
    that is not in tried, or None."""
    flows = np.array([result.GetSolution(edge.phi) for edge in object_edges])
    if np.all(np.minimum(np.abs(flows), np.abs(flows - 1)) < 1e-6):
        sequence = [copy.state for copy in follow_largest_flow(object_edges, result)]
        if sequence not in tried:
            return sequence
    for _ in range(100):
        sequence = [copy.state for copy in sample_path(object_edges, result, rng)]
        if sequence not in tried:
            return sequence
    return None


def plan_object_states(
    problem: SpatialManipulationProblem,
    num_segments: int,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    include_corner_states: bool,
    num_mosek_threads: int,
    object_state_sequence: list[ObjectState] | None = None,
) -> ObjectGraphResult:
    """Returns the solution of the box graph's relaxation of _object_graph_relaxation, with only
    the vertex of each state of object_state_sequence in its segment if it is given."""
    relaxation = _object_graph_relaxation(
        problem,
        num_segments,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        include_corner_states,
        num_mosek_threads,
        object_state_sequence,
    )
    return _object_graph_result(relaxation, MosekSolver().Solve(relaxation.prog, solver_options=relaxation.options))


class _ObjectGraphRelaxation(NamedTuple):
    """The box graph's relaxation with its MOSEK options, its edges, its number of sets, and the
    wall time in seconds to build it."""

    prog: MathematicalProgram
    options: SolverOptions
    object_edges: list[GraphEdge]
    num_sets: int
    build_wall_time: float


def _object_graph_relaxation(
    problem: SpatialManipulationProblem,
    num_segments: int,
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    include_corner_states: bool,
    num_mosek_threads: int,
    object_state_sequence: list[ObjectState] | None,
) -> _ObjectGraphRelaxation:
    """Builds the relaxation of the box's graph alone, in which the fingers are replaced by their
    summed force F and torque τ.

    The box's graph is that of plan: its vertex sets are the boxes of the bounds. Each segment has a
    set per edge into it, as plan has a pair per edge and finger state, from
    _object_set_programs_by_segment: the box's program with (F, τ) in the set of
    _wrench_sets_by_segment at every knot point, coupled to the edges as _add_object_sets states.
    If object_state_sequence is given, the graph has only the vertex of that state in each segment.

    Raises NoPathThroughGraphsError if no path from an initial state to a final state of the
    box's graph has, in every segment, a state whose set MOSEK does not report infeasible.

    Argument for the bound. Take a plan of plan. Its box states form a path of the box's graph. In
    each segment s, each finger j is free or touches a face of a contact state of its graph's
    segment s. No finger touches face i while the box is flat on face i and does not overhang, so
    (F, τ) is in the set of _wrench_sets_by_segment for the box's state, and the plan's box point is feasible for the set
    of its edge. The lift of the plan, with weight 1 on these sets and 0 on the others, is then
    feasible for the relaxation. Its cost is the box's cost of the plan plus Σₖ (w / J) ‖Fₖ‖²,
    where w is the force weight and J the number of fingers, and Σⱼ w ‖fⱼₖ‖² ≥ (w / J) ‖Σⱼ fⱼₖ‖²
    by the Cauchy–Schwarz inequality. The fingers' displacement costs are nonnegative. So the
    relaxed cost is at most the plan's cost.
    """
    graph_start = time.time()
    prog = MathematicalProgram()
    object_states = all_object_states(problem, include_corner_states)
    object_initial_states, object_final_states = _object_initial_and_final_states(
        problem, object_states, initial_pose, target_pose, object_state_sequence
    )

    def object_vertices_on_paths(is_vertex: Callable[[int, ObjectState], bool]) -> list[list]:
        return vertices_on_paths(
            object_states,
            num_segments,
            lambda state: object_next_states(state, object_states),
            object_initial_states,
            object_final_states,
            lambda segment, state: is_vertex(segment, state)
            and (object_state_sequence is None or state == object_state_sequence[segment]),
        )

    set_programs, object_vertices = _object_set_programs_by_segment(
        problem,
        object_vertices_on_paths,
        object_states,
        num_segments,
        n,
        _wrench_sets_by_segment(problem, num_segments, n, initial_finger_positions),
        initial_pose,
        target_pose,
        num_mosek_threads,
    )
    if not all(object_vertices):
        raise NoPathThroughGraphsError(
            "No path from an initial state to a final state of the box's graph has, in every "
            "segment, a state whose set MOSEK does not report infeasible."
        )
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        object_states,
        num_segments,
        _object_bounds_programs(problem, object_vertices, n),
        lambda state: object_next_states(state, object_states),
        object_initial_states,
        object_final_states,
        lambda segment, state: state in object_vertices[segment],
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=initial_pose,
        final_values=target_pose,
    )
    num_sets = sum(
        len(_add_object_sets(prog, segment, object_edges, set_programs[segment])) for segment in range(num_segments)
    )
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # As in plan, MOSEK's presolve eliminator can break linear equalities.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    options.SetOption(MosekSolver.id(), "MSK_IPAR_INTPNT_ORDER_METHOD", MOSEK_ORDER_METHOD_TRY_GRAPHPAR)
    return _ObjectGraphRelaxation(prog, options, object_edges, num_sets, time.time() - graph_start)


def _object_graph_result(relaxation: _ObjectGraphRelaxation, result: MathematicalProgramResult) -> ObjectGraphResult:
    edges = relaxation.object_edges
    return ObjectGraphResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=relaxation.build_wall_time,
        num_vertices=len({(e.v.segment, e.v.state) for e in edges if e.v is not None}),
        num_edges=len(edges),
        num_sets=relaxation.num_sets,
        object_state_sequence=(
            [copy.state for copy in follow_largest_flow(edges, result)] if result.is_success() else []
        ),
    )


# A wrench set as one array of points per finger, with a point per row. The set is the sum over the
# fingers of the convex hull of the finger's points and 0.
_WrenchSet = tuple[npt.NDArray[np.float64], ...]


def _wrench_sets_by_segment(
    problem: SpatialManipulationProblem,
    num_segments: int,
    n: int,
    initial_finger_positions: npt.NDArray[np.float64],
) -> list[dict[tuple[int, ...], _WrenchSet]]:
    """Returns, per segment s and for each face i the box can be flat on, keyed (i,), and for no
    face, keyed (), a set that holds every summed force and torque, in B, that the fingers can apply
    in segment s with no finger on face i.

    Finger j can touch in segment s the faces of the contact states in its graph's segment s. The
    set is the sum over the fingers of the convex hull of 0 and the points of _finger_wrench_points
    over those faces without face i. It holds every summed wrench of the fingers, since the wrenches
    of one finger on those faces lie in that hull, as _finger_wrench_points argues. A plan has no
    finger on face i while the box is flat on face i and does not overhang, since plan has no pair
    of these states.
    """
    states_of_finger = finger_states(problem)

    def contact_faces_by_segment(position: npt.NDArray[np.float64]) -> list[set[int]]:
        vertices = vertices_on_paths(
            states_of_finger,
            num_segments,
            partial(finger_next_states, problem),
            _free_states_holding_position(problem, states_of_finger, n, position),
            states_of_finger,
            lambda segment, state: True,
        )
        return [{state.face_idx for state in segment if state.is_contact} for segment in vertices]

    faces = [contact_faces_by_segment(position) for position in initial_finger_positions]

    def wrench_set(segment: int, face_on_table: tuple[int, ...]) -> _WrenchSet:
        return tuple(
            _finger_wrench_points(problem, sorted(faces[j][segment] - set(face_on_table))) for j in range(len(faces))
        )

    return [
        {key: wrench_set(segment, key) for key in [(), *[(i,) for i in range(NUM_FACES)]]}
        for segment in range(num_segments)
    ]


def _finger_wrench_points(problem: SpatialManipulationProblem, faces: list[int]) -> npt.NDArray[np.float64]:
    """Returns points whose convex hull with 0 holds every force f and torque τ, in B, that one
    finger can apply in contact with one of the faces, and 0, with a point per row.

    In contact with face i, the finger's contact point c = x − r nᵢ lies on the face at least
    m = contact_margin_from_face_ends from its edges. This region is a rectangle with corners
    c₀, …, c₃. The finger applies f in the polytope Cᵢ of _friction_pyramid_vertices, with
    τ = c × f. For a fixed f, τ is linear in c, so it lies in the
    hull of cₘ × f over the corners. So the wrenches of face i lie in the convex hull of (g, cₘ × g)
    over the vertices g of Cᵢ and the corners cₘ. The points are these over the faces.
    """
    points = [np.zeros((0, 6))]
    for i in faces:
        normal, offset, tangents = problem.face(i)
        corners = [
            offset * normal
            + a * (tangents[0] @ problem.half_extents - problem.contact_margin_from_face_ends) * tangents[0]
            + b * (tangents[1] @ problem.half_extents - problem.contact_margin_from_face_ends) * tangents[1]
            for a in (-1.0, 1.0)
            for b in (-1.0, 1.0)
        ]
        for g in _friction_pyramid_vertices(problem, i):
            points += [np.concatenate([g, np.cross(c, g)])[None, :] for c in corners]
    return np.vstack(points)


def _friction_pyramid_vertices(problem: SpatialManipulationProblem, face_idx: int) -> list[npt.NDArray[np.float64]]:
    """Returns the vertices of the polytope of forces f of add_contact_force_constraints on face i
    with |f_r| ≤ FORCE_COMPONENT_BOUND for each entry r.

    They are the points where three of the polytope's boundary planes meet and every constraint
    holds, with repeated points kept once.
    """
    normal, _, tangents = problem.face(face_idx)
    mu = problem.finger_object_friction_coeff
    # The constraints aᵀf ≤ β as pairs (a, β).
    halfspaces = [(normal, 0.0)]
    halfspaces += [(sign * tangent + mu * normal, 0.0) for tangent in tangents for sign in (1.0, -1.0)]
    halfspaces += [(sign * np.eye(3)[r], FORCE_COMPONENT_BOUND) for r in range(3) for sign in (1.0, -1.0)]
    vertices: list[npt.NDArray[np.float64]] = []
    for planes in itertools.combinations(halfspaces, 3):
        matrix = np.array([a for a, _ in planes])
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        f = np.linalg.solve(matrix, [beta for _, beta in planes])
        is_feasible = all(a @ f <= beta + 1e-9 for a, beta in halfspaces)
        if is_feasible and not any(np.allclose(f, v) for v in vertices):
            vertices.append(f)
    return vertices


def _object_set_programs_by_segment(
    problem: SpatialManipulationProblem,
    object_vertices_on_paths: Callable[[Callable[[int, ObjectState], bool]], list[list[ObjectState]]],
    object_states: list[ObjectState],
    num_segments: int,
    n: int,
    wrench_sets_by_segment: list[dict[tuple[int, ...], _WrenchSet]],
    initial_pose: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> tuple[list[dict[tuple[ObjectState | None, ObjectState], StateProgram]], list[list[ObjectState]]]:
    """Returns, per segment s, the relaxed programs of _object_set_nonconvex_program whose set MOSEK
    does not report infeasible, and the box graph's vertices per segment.

    Let object_vertices be object_vertices_on_paths with every state allowed in every segment.
    The candidate states are:

    - in segment 0, the states of object_vertices[0]
    - in segment s > 0, the states of object_vertices[s] that are next states of a state o whose
      program (None, o) segment s − 1 has

    Segment s has the program of each candidate state o′, keyed (None, o′). Let Vₛ be the states of
    segment s that object_vertices_on_paths returns when it allows only the states with a program
    (None, o′). Segment s + 1 has the program of each edge o → o′ from a state o of Vₛ to a next
    state o′ ≠ o that can reach the target in segment s + 1, keyed (o, o′). Going from the last
    segment back to the first, a state o of Vₛ can reach the target when:

    - s is the last segment, or
    - o is in Vₛ₊₁ and can reach the target in segment s + 1, or
    - segment s + 1 has the program (o, o′) for a next state o′ ≠ o that can reach the target in
      segment s + 1

    Going forward, a state o′ of Vₛ that can reach the target is reachable from the source when:

    - s = 0, or
    - o′ is reachable from the source in segment s − 1, or
    - segment s has the program (o, o′) for a state o reachable from the source in segment s − 1

    The vertices are the states of Vₛ that can reach the target and are reachable from the source.
    Each other state of Vₛ is on no path of the box graph from the source to the target whose edges
    all have a program.

    For every plan whose box state oₛ in segment s is in object_vertices[s] for every s, the
    program (None, oₛ) is returned, so is (oₛ₋₁, oₛ) when oₛ ≠ oₛ₋₁, and oₛ is a vertex:

    - The plan's values meet the constraints of these programs, so their relaxations are feasible.
    - o₀ is a candidate state. If (None, oₛ₋₁) is returned, then oₛ, a next state of oₛ₋₁, is a
      candidate state, so (None, oₛ) is returned. By induction over s, (None, oₛ) is returned for
      every s, so the plan's path has only allowed states and oₛ is in Vₛ in every segment.
    - Going back from the last segment, oₛ₋₁ can reach the target when oₛ can, since oₛ₋₁ = oₛ or
      the program (oₛ₋₁, oₛ) is built and returned. Going forward from segment 0, oₛ is reachable
      from the source when oₛ₋₁ is, for the same reason.

    The wrench set of a program is the segment's set for face i when o′ is flat on face i and does
    not overhang, and the set for no face otherwise.

    - In the first segment, initial_pose fixes the pose at the first knot point.
    - In the last segment, target_pose fixes the pose at the last knot point.
    - When the linear equalities of every program (None, o′) of a segment fix the pose at the last
      knot point to one value, the next segment's programs fix it at their first knot point to that
      value. A program (o, o′) has the equalities of (None, o′) and more.

    Programs with the same fixed values, states and wrench set are built once. A program for which
    _fixed_poses_violate_equalities is true is not built, and counts as infeasible. The program
    fixes the pose x at its first knot point to first_pose and at its last to last_pose, and holds
    the linear equalities aᵀx = β of add_object_pose_constraints at these poses. If one of these
    equalities is violated by δ > POSE_EQUALITY_TOL at a fixed pose, every x violates the fixing or
    aᵀx = β by at least δ / (1 + ‖a‖₁), so the program has no feasible point.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    cache: dict[tuple, tuple[MathematicalProgram, ObjectSegmentVariables, StateProgram] | None] = {}

    def program(
        segment: int,
        previous_state: ObjectState | None,
        state: ObjectState,
        first_pose: npt.NDArray[np.float64] | None,
        last_pose: npt.NDArray[np.float64] | None,
    ) -> tuple[MathematicalProgram, ObjectSegmentVariables, StateProgram] | None:
        is_flat_on_table = len(state.faces) == 1 and state.overhang_face is None
        wrench_set = wrench_sets_by_segment[segment][state.faces if is_flat_on_table else ()]
        values_key = tuple(None if v is None else tuple(np.round(v, 9)) for v in (first_pose, last_pose))
        wrench_key = tuple(tuple(np.round(points, 9).ravel()) for points in wrench_set)
        key = (previous_state, state, wrench_key) + values_key
        if key not in cache and _fixed_poses_violate_equalities(problem, state, previous_state, first_pose, last_pose):
            cache[key] = None
        if key not in cache:
            prog, variables = _object_set_nonconvex_program(
                problem, state, n, wrench_set, first_pose, last_pose, previous_state
            )
            relaxed = _relaxed_object_program(prog, variables, n)
            cache[key] = None if is_infeasible(relaxed.convex_program, options) else (prog, variables, relaxed)
        return cache[key]

    object_vertices = object_vertices_on_paths(lambda segment, state: True)
    first_pose: npt.NDArray[np.float64] | None = initial_pose
    fixed_poses = []
    by_segment: list[dict[tuple[ObjectState | None, ObjectState], StateProgram]] = []
    states_with_programs: list[ObjectState] = []
    for segment in range(num_segments):
        last_pose = target_pose if segment == num_segments - 1 else None
        fixed_poses.append((first_pose, last_pose))
        states = (
            object_vertices[0]
            if segment == 0
            else _states_following(states_with_programs, object_vertices[segment], object_states)
        )
        programs = {}
        nonconvex = []
        for state in states:
            built = program(segment, None, state, first_pose, last_pose)
            if built is not None:
                prog, variables, relaxed = built
                programs[(None, state)] = relaxed
                nonconvex.append((prog, variables.poses[-1]))
        by_segment.append(programs)
        states_with_programs = [state for _, state in programs]
        first_pose = _value_fixed_in_all(nonconvex)
    candidates = object_vertices_on_paths(lambda segment, state: (None, state) in by_segment[segment])
    can_reach_target = [set(states) for states in candidates]
    for segment in reversed(range(1, num_segments)):
        for o in candidates[segment - 1]:
            for next_o in object_next_states(o, object_states):
                if next_o == o or next_o not in can_reach_target[segment]:
                    continue
                built = program(segment, o, next_o, *fixed_poses[segment])
                if built is not None:
                    by_segment[segment][(o, next_o)] = built[2]
        can_reach_target[segment - 1] = {
            o
            for o in candidates[segment - 1]
            if o in can_reach_target[segment]
            or any((o, next_o) in by_segment[segment] for next_o in can_reach_target[segment])
        }
    reachable = _states_reachable_from_source(can_reach_target, by_segment)
    vertices = [[state for state in states if state in reachable[segment]] for segment, states in enumerate(candidates)]
    return by_segment, vertices


def _states_reachable_from_source(
    states: list[set[ObjectState]], programs: list[dict[tuple[ObjectState | None, ObjectState], StateProgram]]
) -> list[set[ObjectState]]:
    """Returns, per segment s, the states of states[s] reachable from the source:

    - for s = 0, every state of states[0]
    - for s > 0, each state o′ of states[s] that is reachable in segment s − 1, or that has a
      program (o, o′) in programs[s] for a state o reachable in segment s − 1
    """
    reachable = [states[0]]
    for segment in range(1, len(states)):
        reachable.append(
            {
                next_o
                for next_o in states[segment]
                if next_o in reachable[-1] or any((o, next_o) in programs[segment] for o in reachable[-1])
            }
        )
    return reachable


def _fixed_poses_violate_equalities(
    problem: SpatialManipulationProblem,
    state: ObjectState,
    previous_state: ObjectState | None,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> bool:
    """Returns whether a linear equality aᵀx = β of add_object_pose_constraints on the pose x is
    violated by more than POSE_EQUALITY_TOL at one of:

    - first_pose, for state and for previous_state
    - last_pose, for state
    """
    checks = []
    if first_pose is not None:
        checks += [(state, first_pose)] + ([] if previous_state is None else [(previous_state, first_pose)])
    if last_pose is not None:
        checks.append((state, last_pose))
    for checked_state, pose in checks:
        prog = MathematicalProgram()
        pose_variables = np.asarray(prog.NewContinuousVariables(POSE_SIZE, "pose"), dtype=np.object_)
        add_object_pose_constraints(prog, problem, checked_state, pose_variables)
        for binding in prog.linear_equality_constraints():
            evaluator = binding.evaluator()
            values = pose[prog.FindDecisionVariableIndices(binding.variables())]
            if np.abs(evaluator.GetDenseA() @ values - evaluator.lower_bound()).max() > POSE_EQUALITY_TOL:
                return True
    return False


def _states_following(
    previous_states: list[ObjectState], candidates: list[ObjectState], object_states: list[ObjectState]
) -> list[ObjectState]:
    """Returns the states of candidates that are next states of a state of previous_states, as
    object_next_states gives them."""
    following = {next_o for o in previous_states for next_o in object_next_states(o, object_states)}
    return [state for state in candidates if state in following]


def _object_set_nonconvex_program(
    problem: SpatialManipulationProblem,
    state: ObjectState,
    n: int,
    wrench_set: _WrenchSet,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    previous_state: ObjectState | None,
) -> tuple[MathematicalProgram, ObjectSegmentVariables]:
    """Returns the box's program of the state over a segment, _object_segment_program, with, at
    each knot point k with forces (the first n − 1, and also the last when last_pose is given),

    - (Fₖ, τₖ) = Σⱼ Pⱼᵀ λⱼₖ with λⱼₖ ≥ 0 and Σ λⱼₖ ≤ 1, for the points Pⱼ of finger j in
      wrench_set, so that (Fₖ, τₖ) is in the set, or Fₖ = 0 and τₖ = 0 if no finger has points,
    - the cost (w / J) ‖Fₖ‖², where w is the force weight and J the number of fingers,

    and its variables. If given, first_pose fixes the pose at the first knot point and last_pose at
    the last, and the pose at the first knot point also meets the constraints of
    add_object_pose_constraints for previous_state. Forces act at the last knot point when
    _corners_on_table_at_last_knot_point does not return None, with table forces at the corners it
    returns.
    """
    prog, obj = _object_segment_program(
        problem, state, n, _corners_on_table_at_last_knot_point(problem, state, last_pose)
    )
    for k in obj.knot_points_with_forces:
        wrench = np.concatenate([obj.finger_forces[k], obj.finger_torques[k]])
        combination = np.zeros(6, dtype=object)
        for j, points in enumerate(wrench_set):
            if len(points) == 0:
                continue
            weights = prog.NewContinuousVariables(len(points), f"lambda_{j}_{k}")
            prog.AddBoundingBoxConstraint(0, 1, weights)
            prog.AddLinearConstraint(np.ones((1, len(points))), [-np.inf], [1.0], weights)
            combination = combination + points.T @ weights
        for row in wrench - combination:
            prog.AddLinearEqualityConstraint(row == 0)
        F = obj.finger_forces[k]
        prog.AddQuadraticCost(problem.force_weight / problem.num_fingers * (F @ F), is_convex=True)
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(obj.poses[0], first_pose)
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(obj.poses[-1], last_pose)
    if previous_state is not None:
        add_object_pose_constraints(prog, problem, previous_state, obj.poses[0])
    return prog, obj


def _relaxed_object_program(prog: MathematicalProgram, variables: ObjectSegmentVariables, n: int) -> StateProgram:
    """Returns the equality coordinates relaxation of the box's program, with one moment matrix per
    pair of consecutive knot points, with its costs removed and returned."""
    groups = [
        Variables([e for e in _object_entries(variables, k) + _object_entries(variables, k + 1) if isinstance(e, Variable)])
        for k in range(n - 1)
    ]
    relaxation = make_equality_coordinate_relaxation(prog, groups, "pivot")
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    return StateProgram(variables, relaxation, costs)


def _add_object_sets(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    set_programs: dict[tuple[ObjectState | None, ObjectState], StateProgram],
) -> list[VertexCopy]:
    """Adds a weight and a point in the weight times the set, with its costs, for each set of the
    segment: (None, o′) for the edges into the box's vertex (segment, o′) from o′ or the source, and
    (o, o′) for the edge o → o′, o ≠ o′. The weight equals the flows of those edges, and the point's
    entries their copies' scaled entries. An edge without a set has flow 0. Returns the sets'
    copies."""
    copies_by_edge_states: dict[tuple[ObjectState | None, ObjectState], list[VertexCopy]] = {}
    for edge in object_edges:
        if edge.v is None or edge.v.segment != segment:
            continue
        o = None if edge.u is None or edge.u.state == edge.v.state else edge.u.state
        copies_by_edge_states.setdefault((o, edge.v.state), []).append(edge.v)
    sets = []
    for key, copies in copies_by_edge_states.items():
        pairs = [add_pair(prog, segment, key, set_programs[key])] if key in set_programs else []
        add_sum_equalities(prog, pairs, lambda pair: _object_entries(pair.variables), copies, _object_entries_of_copy)
        sets += pairs
    return sets


def _object_entries_of_copy(copy: VertexCopy) -> list[object]:
    return _object_entries(copy.variables)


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
    object_state_sequence: list[ObjectState] | None,
    program_cache: dict,
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState | None, ObjectState, FingerState], VertexCopy]]],
    list[dict[tuple, VertexCopy]],
]:
    """Adds the box's graph, each finger's graph, the pairs and, if couple_contact_faces, the sets
    of _add_contact_face_coupling to prog, and returns the box's edges, each finger's edges, each
    finger's pairs per segment and the contact face sets per segment. If object_state_sequence is
    given, the box's graph has only the vertex of that state in each segment. program_cache holds
    the programs, as plan states."""
    object_states = all_object_states(problem, include_corner_states)
    object_initial_states, object_final_states = _object_initial_and_final_states(
        problem, object_states, initial_pose, target_pose, object_state_sequence
    )
    states_of_finger = finger_states(problem)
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
            lambda segment, state: is_vertex(segment, state)
            and (object_state_sequence is None or state == object_state_sequence[segment]),
        )

    def finger_vertices_on_paths(j: int, is_vertex: Callable[[int, FingerState], bool]) -> list[list]:
        return vertices_on_paths(
            states_of_finger,
            num_segments,
            partial(finger_next_states, problem),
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
            pair_cache=program_cache.setdefault("pairs", {}),
        )
        for j in range(problem.num_fingers)
    ]
    object_vertices, finger_vertices = vertices_with_pairs(
        object_vertices_on_paths,
        finger_vertices_on_paths,
        [[segment_programs.programs for segment_programs in finger_programs] for finger_programs in pair_programs],
    )
    if not all(object_vertices):
        raise NoPathThroughGraphsError(
            "No path through the box's graph has a pair with a path through every finger's graph."
        )
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        object_states,
        num_segments,
        _object_bounds_programs(problem, object_vertices, n),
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
            partial(finger_next_states, problem),
            finger_initial_states[j],
            states_of_finger,
            lambda segment, state, j=j: state in finger_vertices[j][segment],
            lambda variables: (variables.xs[0], variables.xs[-1]),
            initial_values=initial_finger_positions[j],
            final_values=None,
        )
        for j in range(problem.num_fingers)
    ]
    transition_cache: dict[tuple, StateProgram | None] = program_cache.setdefault("transitions", {})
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
            program_cache.setdefault("contact faces", {}),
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


def _add_force_and_torque_coupling_at_last_knot_point(
    prog: MathematicalProgram,
    last_segment_pairs: list[dict[tuple[ObjectState | None, ObjectState, FingerState], VertexCopy]],
) -> None:
    """Adds, for each finger j, that F at the last knot point of the last segment summed over
    finger j's pairs in that segment equals f summed over the fingers and their pairs, and the same
    for τ. last_segment_pairs holds each finger's pairs of the last segment.

    A plan has, per finger, one pair of weight 1, which holds the plan's F and that finger's f, and
    every other pair has weight 0. So both sides equal the plan's F = Σⱼ fⱼ, and likewise for τ.
    """
    # TODO: share this function between the planar and spatial planners. F and τ have 2 entries and
    # 1 entry in the planar planner, and 3 each in the spatial one.

    def summed(pairs: list[VertexCopy], entry_of: Callable[[VertexCopy], object]) -> Any:
        return np.array([pair.scaled(entry_of(pair)) for pair in pairs], dtype=object).sum()

    all_pairs = [pair for pairs in last_segment_pairs for pair in pairs.values()]
    for row in range(3):
        finger_force = summed(all_pairs, lambda p: p.variables.finger_variables.fs[-1][row])
        finger_torque = summed(all_pairs, lambda p: p.variables.finger_variables.taus[-1][row])
        for pairs in last_segment_pairs:
            object_force = summed(list(pairs.values()), lambda p: p.variables.object_variables.finger_forces[-1][row])
            object_torque = summed(list(pairs.values()), lambda p: p.variables.object_variables.finger_torques[-1][row])
            prog.AddLinearEqualityConstraint(object_force - finger_force == 0)
            prog.AddLinearEqualityConstraint(object_torque - finger_torque == 0)


def _restriction_and_rounding(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> tuple[RestrictionSolution, RoundingSolution]:
    """Solves the restriction to the states, then SNOPT from its first moments."""
    arguments = (problem, object_states, finger_states, n, initial_pose, initial_finger_positions, target_pose)
    restriction, _, _ = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, num_mosek_threads
    )
    return restriction, solve_state_sequence_with_snopt(*arguments, restriction.knot_points)


def _finger_states_per_segment(finger_paths: list[list[VertexCopy]]) -> list[tuple[FingerState, ...]]:
    return [tuple(path[s].state for path in finger_paths) for s in range(len(finger_paths[0]))]


def _on_distinct_axes(faces: tuple[int, ...]) -> bool:
    """Returns whether the normals of the faces are on pairwise different axes."""
    axes = [i // 2 for i in faces]
    return len(set(axes)) == len(axes)


def _object_segment_program(
    problem: SpatialManipulationProblem,
    state: ObjectState,
    n: int,
    corners_on_table_at_last_knot_point: list[int] | None,
) -> tuple[MathematicalProgram, ObjectSegmentVariables]:
    """Returns the box's program of the state over a segment, with the bounds on F and τ of
    _add_finger_force_and_torque_bounds, and the program's variables. Forces act at the first
    n − 1 knot points, and also at the last if corners_on_table_at_last_knot_point is given, with
    table forces at those corners."""
    prog = MathematicalProgram()
    variables = add_object_segment_variables(prog, problem, state, n, corners_on_table_at_last_knot_point)
    add_object_segment_constraints(prog, problem, state, variables)
    _add_finger_force_and_torque_bounds(prog, problem, variables)
    return prog, variables


# TODO: share this function with vertical_plane_manipulation_time_expanded, which has the same one
# for its problem type.
def _corners_on_table_at_last_knot_point(
    problem: SpatialManipulationProblem, state: ObjectState, last_pose: npt.NDArray[np.float64] | None
) -> list[int] | None:
    """Returns corners_on_table_at_last_knot_point for the state at last_pose, or None if last_pose
    is not given."""
    return None if last_pose is None else corners_on_table_at_last_knot_point(problem, state, last_pose)


def _add_finger_force_and_torque_bounds(
    prog: MathematicalProgram, problem: SpatialManipulationProblem, variables: ObjectSegmentVariables
) -> None:
    """Adds |Fᵣ| ≤ F̄ and |τᵣ| ≤ 2 w F̄ for each entry r at the knot points of
    variables.knot_points_with_forces, where
    F̄ = num_fingers · FORCE_COMPONENT_BOUND and w is the workspace's half width."""
    force_bound = problem.num_fingers * FORCE_COMPONENT_BOUND
    torque_bound = 2 * problem.workspace_half_width * force_bound
    for k in variables.knot_points_with_forces:
        prog.AddBoundingBoxConstraint(-force_bound, force_bound, variables.finger_forces[k])
        prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, variables.finger_torques[k])


def _object_initial_and_final_states(
    problem: SpatialManipulationProblem,
    object_states: list[ObjectState],
    initial_pose: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    object_state_sequence: list[ObjectState] | None,
) -> tuple[list[ObjectState], list[ObjectState]]:
    """Returns the states of object_states whose constraints on one knot point's pose hold at
    initial_pose, and those whose constraints hold at target_pose. If object_state_sequence is
    given, returns instead its first state if it holds initial_pose, and its last state if it holds
    target_pose."""
    if object_state_sequence is None:
        initial_candidates = final_candidates = object_states
    else:
        initial_candidates, final_candidates = [object_state_sequence[0]], [object_state_sequence[-1]]
    return (
        _object_states_holding_pose(problem, initial_candidates, initial_pose),
        _object_states_holding_pose(problem, final_candidates, target_pose),
    )


def _object_bounds_programs(
    problem: SpatialManipulationProblem, object_vertices: list[list], n: int
) -> dict[Hashable, StateProgram]:
    """Returns the program of _object_segment_bounds_program of each state that is a vertex in some
    segment."""
    states = {state for segment in object_vertices for state in segment}
    return {state: _object_segment_bounds_program(problem, state, n) for state in states}


def _object_segment_bounds_program(problem: SpatialManipulationProblem, state: ObjectState, n: int) -> StateProgram:
    return with_only_bounding_boxes(
        *_object_segment_program(problem, state, n, corners_on_table_at_last_knot_point=None)
    )


def _object_states_holding_pose(
    problem: SpatialManipulationProblem,
    states: list[ObjectState],
    pose: npt.NDArray[np.float64],
) -> list[ObjectState]:
    """Returns the states of states whose constraints of add_object_knot_point_pose_constraints, with
    the redundant equalities, hold at pose."""

    def holds_pose(state: ObjectState) -> bool:
        prog = MathematicalProgram()
        variables = np.asarray(prog.NewContinuousVariables(POSE_SIZE, "pose"), dtype=np.object_)
        add_object_knot_point_pose_constraints(prog, problem, state, variables, omit_redundant_equalities=False)
        return holds_values(prog, variables, pose)

    return [state for state in states if holds_pose(state)]


def add_finger_segment_constraints(
    prog: MathematicalProgram,
    problem: SpatialManipulationProblem,
    state: FingerState,
    n: int,
    with_forces_at_last_knot_point: bool,
) -> FingerSegmentVariables:
    """Adds one finger's variables, constraints and cost over a segment of n knot points.

    Forces act at the first n − 1 knot points, and also at the last if
    with_forces_at_last_knot_point. Let r be the finger radius and nᵢ the outward normal of face i.

    - In contact with face i, x is fixed over the segment and on the face. At each knot point k
      with forces, fₖ is in the face's friction pyramid with |fₖ| ≤ FORCE_COMPONENT_BOUND
      entrywise, τₖ = (x − r nᵢ) × fₖ, and the cost is w_f ‖fₖ‖², where w_f is the force weight.
      At a knot point without forces, f = τ = 0.
    - Free beyond face i, each xₖ is beyond the face and in the workspace, f = τ = 0, and the cost
      is w_x Σₖ ‖xₖ₊₁ − xₖ‖², where w_x is the finger displacement weight.
    """
    if state.is_contact:
        x = prog.NewContinuousVariables(3, "x")
        add_contact_position_constraints(prog, problem, x, state.face_idx)
        normal, _, _ = problem.face(state.face_idx)
        contact_point = x - problem.finger_radius * normal
        torque_bound = 2 * problem.workspace_half_width * FORCE_COMPONENT_BOUND
        num_knot_points_with_forces = n if with_forces_at_last_knot_point else n - 1
        fs, taus = [], []
        for k in range(num_knot_points_with_forces):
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
        no_forces = [np.zeros(3)] * (n - num_knot_points_with_forces)
        return FingerSegmentVariables(
            xs=np.array([x] * n),
            fs=np.array(fs + no_forces, dtype=object),
            taus=np.array(taus + no_forces, dtype=object),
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
        variables = add_finger_segment_constraints(prog, problem, state, n, with_forces_at_last_knot_point=False)
        return holds_values(prog, variables.xs[0], position)

    return [state for state in states if not state.is_contact and holds_position(state)]


def _finger_segment_bounds_program(problem: SpatialManipulationProblem, state: FingerState, n: int) -> StateProgram:
    """Returns the finger's variables over a segment and the box of their bounds, with each entry
    of x in [−w, w], where w is the workspace's half width, and no costs."""
    prog = MathematicalProgram()
    variables = add_finger_segment_constraints(prog, problem, state, n, with_forces_at_last_knot_point=False)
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
    pair_cache: dict[tuple, tuple | None],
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
    pair_cache holds the pairs' programs, as _pair_programs states.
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
                pair_cache,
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
    cache: dict[tuple, tuple | None],
) -> _PairPrograms:
    """Returns the relaxed program of each pair of a box state and a finger state that can occur
    together in a segment, as _pair_program builds it, and the values that the linear equalities of
    every pair's nonconvex program fix at the last knot point.

    A pair is left out when the box is flat on face i and the finger is on or beyond face i, where
    the table is, unless the box overhangs and the finger is beyond the table's edge. A pair is also
    left out when MOSEK reports its relaxed set infeasible. cache holds, per pair and every argument
    the pair's program depends on, its nonconvex program, variables and relaxed program, or None
    when the relaxed set is infeasible. A pair found in cache is not built again.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    values_key = tuple(
        None if values is None else tuple(np.round(values, 9))
        for values in (first_pose, first_finger_position, last_pose)
    )
    programs = {}
    kept = []
    for o in object_states:
        for f in states_of_finger:
            if len(o.faces) == 1 and f.face_idx == o.faces[0] and not (o.overhang_face is not None and f.beyond_table_edge):
                continue
            key = (o, f, n, with_object_cost, with_contact_force_cost, fingers_free) + values_key
            if key not in cache:
                pair_prog, variables = _pair_nonconvex_program(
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
                relaxed = _relaxed_pair_program(pair_prog, variables, n)
                cache[key] = None if is_infeasible(relaxed.convex_program, options) else (pair_prog, variables, relaxed)
            if cache[key] is not None:
                pair_prog, variables, relaxed = cache[key]
                programs[(o, f)] = relaxed
                kept.append((pair_prog, variables))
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
    the finger's constraints, and the finger-table constraint of add_finger_table_constraint at every
    knot point. Let f and τ_f be
    the finger's force and torque.

    - With one finger, F = f and τ = τ_f.
    - With several fingers, F and τ have the bounds of _add_finger_force_and_torque_bounds.
    - If fingers_free, F = 0 and τ = 0.
    - If given, first_pose fixes the box's pose and first_finger_position fixes x at the first
      knot point, and last_pose fixes the box's pose at the last knot point.
    - If given, the box's pose at the first knot point also meets the constraints of
      add_object_pose_constraints for previous_object_state.
    - Forces act at the first n − 1 knot points, and also at the last when
      _corners_on_table_at_last_knot_point does not return None, with table forces at the corners
      it returns.

    Its costs are the box's if with_object_cost, and the finger's, except the force cost of a
    finger in contact when not with_contact_force_cost. A free finger also has the cost of
    add_distance_to_object_cost if problem.distance_to_object_cost is not None.
    """
    prog, obj = _object_segment_program(
        problem, object_state, n, _corners_on_table_at_last_knot_point(problem, object_state, last_pose)
    )
    with_forces_at_last_knot_point = n - 1 in obj.knot_points_with_forces
    if not with_object_cost:
        for cost in prog.GetAllCosts():
            prog.RemoveCost(cost)
    num_costs = len(prog.GetAllCosts())
    finger = add_finger_segment_constraints(prog, problem, finger_state, n, with_forces_at_last_knot_point)
    if finger_state.is_contact and not with_contact_force_cost:
        for cost in prog.GetAllCosts()[num_costs:]:
            prog.RemoveCost(cost)
    if not finger_state.is_contact and problem.distance_to_object_cost is not None:
        add_distance_to_object_cost(
            prog, problem, problem.distance_to_object_cost, finger.xs, finger_state.face_idx
        )
    for pose, x in zip(obj.poses, finger.xs):
        add_finger_table_constraint(prog, problem, pose, x, finger_state.beyond_table_edge)
    if problem.num_fingers == 1:
        for k in obj.knot_points_with_forces:
            prog.AddLinearEqualityConstraint(obj.finger_forces[k] - finger.fs[k], np.zeros(3))
            prog.AddLinearEqualityConstraint(obj.finger_torques[k] - finger.taus[k], np.zeros(3))
    if fingers_free:
        for k in obj.knot_points_with_forces:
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
    program_cache: dict[tuple, StateProgram | None],
) -> list[dict[tuple, StateProgram]]:
    """Returns, per segment, the program of _contact_face_program of each tuple (o, c₀, …, c_{J−1})
    of a box state o of object_states[segment] and, per finger j, the face cⱼ it touches or None
    when it is free.

    The tuple is kept only if:

    - the problem allows the contact faces, as SpatialManipulationProblem.allows_contact_faces
      says,
    - for every finger j some pair (o, σ) of pair_programs has a state σ with contact face cⱼ,
    - MOSEK does not report its set infeasible.

    The box's pose is fixed at the first knot point of a segment to the value that the linear
    equalities of every pair program of finger 0 fix at the last knot point of the previous
    segment, to initial_pose in the first segment, and to final_pose at the last knot point of the
    last segment. program_cache
    holds each tuple's program, or None when its set is infeasible, keyed by the tuple, n and the
    fixed poses. A tuple found in program_cache is not built again.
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
                if problem.allows_contact_faces(faces)
            ]
            values_key = key[:2]
            for states in candidates:
                program_key = (states, n) + values_key
                if program_key not in program_cache:
                    program = _contact_face_program(problem, states[0], states[1:], n, first_pose, last_pose)
                    program_cache[program_key] = None if is_infeasible(program.convex_program, options) else program
            cache[key] = {
                states: program_cache[(states, n) + values_key]
                for states in candidates
                if program_cache[(states, n) + values_key] is not None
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
    each knot point with forces, F = Σⱼ fⱼ and τ = Σⱼ τⱼ in B, with f = 0 and τ = 0 for a free
    finger. It does not hold the finger-table constraints. If given, first_pose fixes the box's pose
    at the first knot point and last_pose at the last. Forces act at the first n − 1 knot points,
    and also at the last when _corners_on_table_at_last_knot_point does not return None, with table
    forces at the corners it returns. The relaxation has one moment matrix per pair of
    consecutive knot points, over the box's entries and those of every finger in contact.
    Its costs are the box's and the force costs of the fingers in contact.

    A plan's box state o and finger states σⱼ in a segment meet every constraint of the joint
    program of (o, contact face of σ₀, …), since the box's and each finger's constraints of the
    plan include these and F, τ are the fingers' summed forces and torques. So the plan's point is
    in the relaxation.
    """
    prog, obj = _object_segment_program(
        problem, object_state, n, _corners_on_table_at_last_knot_point(problem, object_state, last_pose)
    )
    with_forces_at_last_knot_point = n - 1 in obj.knot_points_with_forces
    fingers = [
        add_finger_segment_constraints(prog, problem, FingerState(face, True), n, with_forces_at_last_knot_point)
        for face in contact_faces
        if face is not None
    ]
    for k in obj.knot_points_with_forces:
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
            *variables.edge_values(i),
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
    problem: SpatialManipulationProblem,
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
                    values(object_copy, object_edge_values(problem, obj, k)),
                )
            )
    return knot_points
