"""A time-expanded graph for the object's table states and one per finger, coupled linearly.

The object and each finger have their own time-expanded graph over the same segments. A vertex
set of the object's graph is the semidefinite relaxation of the object's program in one state
over one segment, with one moment matrix per pair of consecutive knot points. Its variables
include the summed finger force F and torque τ, which enter the force balance linearly. A vertex
set of a finger's graph holds only the finger's position x, force f and torque τ, not the
object's pose. So the finger-table constraint, bilinear in the object's pose and x, is not in it.

Coupling. At each knot point k = 0, …, n − 2 of a segment, the object's F, summed over the copies
on the incoming edges of the segment's object vertices, equals the fingers' f, summed over the
fingers and the copies on the incoming edges of their vertices. The same holds for τ. Both sums
are linear in the copies' scaled variables. They only tie averages over each graph's states, so a
fractional flow can pair a finger state with object poses that no object state allows. Without
pairs, for each object state flat on face i and each finger state on or beyond face i, the flows
into their two vertices of a segment sum to at most 1.

Pairs. Optionally, each segment also has a set per pair of an object state and a finger state.
The set holds both programs and the finger-table constraint, and the pairs' weights and variables
sum to those of the two graphs' vertices. The pairs then hold the constraints and the costs, and
a vertex set of either graph is only the box of its variables' bounds. The pairs add these
constraints, and each holds in every plan the graphs allow:

- A pair is left out when the object is flat on face i and the finger is on or beyond face i,
  where the table is, when face i is against the wall and the finger is on or beyond face i,
  where the wall is, or when its set is infeasible. A vertex with no pair is left out of the
  graphs, since its flow can then only be 0.
- When the linear equalities of every pair set of a segment fix the object's pose, or the
  finger's position, at the last knot point to one value, every pair set of the next segment
  fixes it at the first knot point to that value.
- When every finger vertex of a segment that is on a path through the graphs is free, every pair
  set of the segment fixes F = 0 and τ = 0.
- When the object is flat or overhanging on face i, every pair set fixes the orientation at every
  knot point to the one rotation that puts face i down. When face i is against the wall, it fixes
  the orientation to the one rotation that puts face i against the wall.
- The flow of an edge between two different object states is at most the summed weights of the
  pairs whose finger state allows that transition at the segment's first knot point.

Contact face sets. Optionally, with pairs, each segment also has a set per combination of an
object state o and contact faces c = (c₀, …, c_{J−1}), where cⱼ is the face finger j touches, or
None when finger j is free, and J is the number of fingers. The set holds the object's program,
the contact constraints of each finger in contact, and F = Σⱼ fⱼ and τ = Σⱼ τⱼ over the fingers j
in contact, where fⱼ and τⱼ are finger j's force and torque. The weights of the combinations with
object state o sum to the flow into o's vertex, and those with cⱼ = i to the flows into finger j's
vertices in contact with face i, or free when i = None. Their variables sum the same way, except
for free fingers. The combinations carry the object's costs and the force costs of the fingers in
contact, and the pairs carry only the costs of free fingers.

Optionally, only some combinations get a set. The combinations of o left out then share one
relaxation: an object point and, per finger, a point per contact face, whose weights sum like the
sets' weights, with F = Σⱼ fⱼ and τ = Σⱼ τⱼ on the summed points. Constraint generation adds the
combinations that the solution puts weight on, and solves again.
"""

import itertools
import resource
import time
from typing import Callable, Hashable, Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    SemidefiniteRelaxationOptions,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SolutionResult,
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
)
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    FORCE_COMPONENT_BOUND,
    FingerSegmentVariables,
    add_finger_graph_relaxation,
    add_finger_segment_constraints,
    finger_graph_states,
    finger_next_states,
    finger_segment_program,
    summed_finger_force_and_torque,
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
    ObjectSegmentVariables,
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    SnoptSolution,
    TableContact,
    VerticalPlaneProblem,
    WallContact,
    add_finger_table_constraint,
    add_finger_wall_constraint,
    add_object_pose_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    add_orientation_of_faces_in_contact,
    all_object_states,
    knot_point_values,
    object_next_states,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)


class RoundingCandidate(NamedTuple):
    """One sequence of states tried in rounding, and the outcome of rounding it.

    is_largest_flow says whether the sequence follows the largest flow in each graph, or was
    sampled from the flows. relaxed_knot_points are the first moments of the graph's relaxation on
    the sequence's vertices. restriction is the convex restriction to the sequence, and rounded is
    SNOPT from the restriction's first moments. The knot points list one entry per segment and
    knot point, ordered as knot_point_values.
    """

    is_largest_flow: bool
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    relaxed_knot_points: list[npt.NDArray[np.float64]]
    restriction: RestrictionSolution
    rounded: SnoptSolution


class RoundResult(NamedTuple):
    """One solve of the graph's relaxation in plan, and the rounding of its sequences.

    num_vertices counts the vertices of the object's graph and of every finger's graph, and
    num_contact_face_sets the contact face sets. max_left_out_weight is the largest weight r_o of
    the relaxation of the left-out combinations of an object vertex, of _add_contact_face_sets, and
    0 when no combination is left out. best_rounded_cost is the lowest cost of a sequence that
    SNOPT rounds, in this round or an earlier one, or ∞. num_pruned_vertices counts the vertices
    that the pruning of plan drops after this round, in pruning_wall_time. peak_memory is the process's peak
    resident memory in bytes at the end of the round.
    """

    num_vertices: int
    num_contact_face_sets: int
    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    max_left_out_weight: float
    num_rounded: int
    num_candidates: int
    best_rounded_cost: float
    num_pruned_vertices: int
    pruning_wall_time: float
    peak_memory: int


class PlanResult(NamedTuple):
    """The outcome of the graph's relaxation in the last round, with MOSEK's own verdict and time,
    and of rounding each candidate sequence of states in every round.

    relaxed_cost is a lower bound on the cost of every plan through the graphs' states. Without
    pairs, the relaxation leaves out the finger-table constraints. graph_build_wall_time is the
    last round's, and includes the solves that check which sets are infeasible. candidates[0]
    follows the largest flow of the first round.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    candidates: list[RoundingCandidate]
    rounds: list[RoundResult]

    @property
    def best(self) -> RoundingCandidate:
        """Returns the candidate whose SNOPT solve succeeds at the lowest cost, or candidates[0]
        if none succeeds."""
        succeeded = [c for c in self.candidates if c.rounded.success]
        if not succeeded:
            return self.candidates[0]
        return min(succeeded, key=lambda c: c.rounded.cost)


class _PairVariables(NamedTuple):
    """The variables of a pair's program: the object's and the finger's over one segment."""

    object_variables: ObjectSegmentVariables
    finger_variables: FingerSegmentVariables


class _ContactFaceSetVariables(NamedTuple):
    """The variables of the program of an object state and every finger's contact face: the
    object's over one segment, or None, and, per finger, its variables if it is in contact or
    None."""

    object_variables: ObjectSegmentVariables | None
    finger_variables: tuple[FingerSegmentVariables | None, ...]


class _GraphStates(NamedTuple):
    """The states of the object's graph with its initial and final states, and, per finger, the
    states of its graph and its initial states."""

    object_states: list[ObjectState]
    object_initial_states: list[ObjectState]
    object_final_states: list[ObjectState]
    finger_states: list[tuple[list[FingerState], list[FingerState]]]


Combination = tuple[ObjectState, tuple[int | None, ...]]


class _LeftOutCombinations(NamedTuple):
    """The relaxation of the combinations of an object vertex left out of the program, of
    _add_left_out_combinations: the contact faces of each left-out combination, the copy of the
    object's set with weight r_o, and per finger j a copy per contact face i with weight r_oji."""

    faces: list[tuple[int | None, ...]]
    object_copy: VertexCopy
    finger_copies: list[dict[int | None, VertexCopy]]


def plan(
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    relaxation_method: RelaxationMethod,
    pairwise_coupling: bool,
    contact_face_sets: bool,
    num_sampled_paths: int,
    num_mosek_threads: int,
    lazy_contact_face_sets: bool = False,
    prune_with_rounded_cost: bool = False,
    drop_unreachable_object_states: bool = False,
    max_num_rounds: int = 10,
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the flows, and rounds each, in one or
    more rounds.

    The object's table contacts can slide if allow_sliding, and only stick otherwise. Without
    pairwise_coupling, the object's vertex sets use relaxation_method. With it, each segment also
    has a set per pair of an object state and a finger state, made with the equality coordinates
    relaxation. With contact_face_sets, which needs pairwise_coupling, each segment also has a set
    per combination of an object state and every finger's contact face, or free, holding the
    object's program, the contact fingers' programs and F = Σⱼ fⱼ, τ = Σⱼ τⱼ, where F and τ are
    the object's summed finger force and torque and fⱼ and τⱼ finger j's.

    With lazy_contact_face_sets, the first round has no contact face set, and each later round
    adds those of _combinations_to_add for the previous round's solution. The combinations left out
    are relaxed as in _add_contact_face_sets, so every round's cost is a lower bound on the cost of
    every plan. The rounds stop when a round adds no combination. Then no left-out combination has
    weight above _LEFT_OUT_WEIGHT_TOLERANCE.

    With prune_with_rounded_cost, after each round that adds no combination, in which MOSEK
    reports optimal and some sequence has rounded with cost U, the next round leaves out the vertices of
    _vertices_with_bound_above and _vertices_with_forced_flow_bound_above for U. A plan through
    such a vertex costs more than U. So every round's cost, capped at U, is a lower bound on the cost of an optimal plan. The rounds stop when a
    round leaves out no new vertex and adds no combination, or after max_num_rounds.

    With drop_unreachable_object_states, the object's graph has only the vertices of
    _reachable_object_vertices.

    The sequences are a first one of largest flow or pair weight, and up to num_sampled_paths more,
    in each round. If pairwise_coupling, paths_from_pair_weights picks them from the pairs'
    weights. Otherwise, _paths_to_round picks them from each graph's flows. Rounding a sequence
    solves the convex restriction to its states with the equality coordinates relaxation, which
    holds the finger-table constraints. Rounding then runs SNOPT from the restriction's first
    moments.
    """
    if contact_face_sets and not pairwise_coupling:
        raise ValueError("contact_face_sets needs pairwise_coupling. Set pairwise_coupling=True.")
    if lazy_contact_face_sets and not contact_face_sets:
        raise ValueError("lazy_contact_face_sets needs contact_face_sets.")
    start = time.time()
    initial_pose_values, target_pose_values = _pose_values(initial_pose), _pose_values(target_pose)
    states = _graph_states(
        problem, n, initial_pose_values, initial_finger_positions, target_pose_values, allow_sliding
    )
    allowed_object_vertices = (
        _reachable_object_vertices(
            problem,
            states,
            num_segments,
            n,
            initial_pose_values,
            target_pose_values,
            allow_sliding,
            num_mosek_threads,
        )
        if drop_unreachable_object_states
        else [set(states.object_states) for _ in range(num_segments)]
    )
    if pairwise_coupling:
        pair_programs = _pair_programs_of_graphs(
            problem,
            states,
            allowed_object_vertices,
            num_segments,
            n,
            allow_sliding,
            contact_face_sets,
            initial_pose_values,
            initial_finger_positions,
            target_pose_values,
            num_mosek_threads,
        )
    else:
        pair_programs = None
    preparation_time = time.time() - start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve eliminator can return a solution of prog that MOSEK reports optimal but
    # that violates linear equality constraints by up to 1.2e-3.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    contact_face_programs: dict[tuple, StateProgram | None] = {}
    added_combinations: list[set[Combination]] | None = (
        [set() for _ in range(num_segments)] if lazy_contact_face_sets else None
    )
    removed_vertices: set[tuple[int, int, Hashable]] = set()
    transition_verdicts: dict[tuple, bool] = {}
    candidates: list[RoundingCandidate] = []
    rounds: list[RoundResult] = []
    for round_index in range(max_num_rounds):
        round_start = time.time()
        prog = MathematicalProgram()
        object_edges, finger_graphs, pairs, combinations, left_out = _add_graphs(
            prog,
            problem,
            states,
            allowed_object_vertices,
            pair_programs,
            num_segments,
            n,
            initial_pose_values,
            initial_finger_positions,
            target_pose_values,
            allow_sliding,
            relaxation_method,
            contact_face_sets,
            added_combinations,
            removed_vertices,
            contact_face_programs,
            transition_verdicts,
            num_mosek_threads,
        )
        _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
        build_wall_time = time.time() - round_start + (preparation_time if round_index == 0 else 0)
        result = MosekSolver().Solve(prog, solver_options=options)
        if pairwise_coupling:
            paths = paths_from_pair_weights(
                object_edges,
                finger_graphs,
                pairs,
                result,
                num_sampled_paths,
                follows_object_state=lambda pair, previous_object_state: True,
            )
        else:
            paths = _paths_to_round(object_edges, finger_graphs, result, num_sampled_paths)
        round_candidates = [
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
        candidates += round_candidates
        best_rounded_cost = min(
            (c.rounded.cost for c in candidates if c.rounded.success), default=np.inf
        )
        new_combinations = (
            _combinations_to_add(result, left_out, paths)
            if lazy_contact_face_sets
            else [set() for _ in range(num_segments)]
        )
        pruning_start = time.time()
        if (
            prune_with_rounded_cost
            and not any(new_combinations)
            and result.is_success()
            and np.isfinite(best_rounded_cost)
        ):
            best = min((c for c in candidates if c.rounded.success), key=lambda c: c.rounded.cost)
            new_removed_vertices = (
                _vertices_with_bound_above(
                    result, prog, object_edges, finger_graphs, best_rounded_cost
                )
                | _vertices_with_forced_flow_bound_above(
                    prog, object_edges, finger_graphs, best, best_rounded_cost, options
                )
            ) - removed_vertices
        else:
            new_removed_vertices = set()
        rounds.append(
            RoundResult(
                num_vertices=len(
                    {(e.v.segment, e.v.state) for e in object_edges if e.v is not None}
                )
                + sum(
                    len({(e.v.segment, e.v.state) for e in edges if e.v is not None})
                    for edges in finger_graphs
                ),
                num_contact_face_sets=sum(len(c) for c in combinations),
                relaxed_cost=result.get_optimal_cost(),
                relaxed_success=result.is_success(),
                relaxed_mosek_time=result.get_solver_details().optimizer_time,
                graph_build_wall_time=build_wall_time,
                max_left_out_weight=max(
                    (
                        result.GetSolution(l.object_copy.flow)
                        for segment_left_out in left_out
                        for l in segment_left_out.values()
                    ),
                    default=0.0,
                ),
                num_rounded=sum(c.rounded.success for c in round_candidates),
                num_candidates=len(round_candidates),
                best_rounded_cost=best_rounded_cost,
                num_pruned_vertices=len(new_removed_vertices),
                pruning_wall_time=time.time() - pruning_start,
                peak_memory=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        if not any(new_combinations) and not new_removed_vertices:
            break
        if added_combinations is not None:
            for added, new in zip(added_combinations, new_combinations):
                added |= new
        removed_vertices |= new_removed_vertices
    last = rounds[-1]
    return PlanResult(
        relaxed_cost=last.relaxed_cost,
        relaxed_success=last.relaxed_success,
        relaxed_mosek_time=last.relaxed_mosek_time,
        graph_build_wall_time=last.graph_build_wall_time,
        candidates=candidates,
        rounds=rounds,
    )


def _graph_states(
    problem: VerticalPlaneProblem,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
) -> _GraphStates:
    """Returns the object's states of all_object_states, its initial and final states, which hold
    the initial and the target pose, and each finger's states and initial states."""
    object_states = all_object_states(problem, allow_sliding)
    return _GraphStates(
        object_states,
        _object_states_holding_pose(problem, object_states, n, 0, initial_pose_values),
        _object_states_holding_pose(problem, object_states, n, n - 1, target_pose_values),
        [
            _finger_graph_states_with_beyond_table_edge(problem, n, initial_finger_positions[j])
            for j in range(problem.num_fingers)
        ],
    )


def _object_vertices_on_paths(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    num_segments: int,
    allow_sliding: bool,
    is_vertex: Callable[[int, ObjectState], bool],
) -> list[list[ObjectState]]:
    return vertices_on_paths(
        states.object_states,
        num_segments,
        lambda state: object_next_states(problem, state, allow_sliding),
        states.object_initial_states,
        states.object_final_states,
        is_vertex,
    )


def _finger_vertices_on_paths(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    num_segments: int,
    j: int,
    is_vertex: Callable[[int, FingerState], bool],
) -> list[list[FingerState]]:
    finger_states, initial_states = states.finger_states[j]
    return vertices_on_paths(
        finger_states,
        num_segments,
        lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
        initial_states,
        finger_states,
        is_vertex,
    )


def _pair_programs_of_graphs(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    allowed_object_vertices: list[set[ObjectState]],
    num_segments: int,
    n: int,
    allow_sliding: bool,
    contact_face_sets: bool,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> list[list[dict[tuple[ObjectState, FingerState], StateProgram]]]:
    """Returns, per finger and segment, the pair programs of _pair_programs_by_segment for the
    allowed object vertices on paths and the finger's vertices on paths. With contact_face_sets,
    the pairs carry no object cost, and a pair whose finger is in contact carries no cost."""
    object_vertices = _object_vertices_on_paths(
        problem,
        states,
        num_segments,
        allow_sliding,
        lambda segment, state: state in allowed_object_vertices[segment],
    )
    finger_vertices = [
        _finger_vertices_on_paths(problem, states, num_segments, j, lambda segment, state: True)
        for j in range(problem.num_fingers)
    ]
    all_fingers_free = [
        all(not state.is_contact for vertices in finger_vertices for state in vertices[segment])
        for segment in range(num_segments)
    ]
    cache: dict[tuple, StateProgram | None] = {}
    return [
        _pair_programs_by_segment(
            problem,
            object_vertices,
            finger_vertices[j],
            num_segments,
            n,
            with_object_cost=j == 0 and not contact_face_sets,
            without_costs_of_contact_finger=contact_face_sets,
            all_fingers_free=all_fingers_free,
            initial_values=(initial_pose_values, initial_finger_positions[j]),
            final_pose_values=target_pose_values,
            num_mosek_threads=num_mosek_threads,
            cache=cache,
        )
        for j in range(problem.num_fingers)
    ]


def _add_graphs(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    allowed_object_vertices: list[set[ObjectState]],
    pair_programs: list[list[dict[tuple[ObjectState, FingerState], StateProgram]]] | None,
    num_segments: int,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
    relaxation_method: RelaxationMethod,
    contact_face_sets: bool,
    added_combinations: list[set[Combination]] | None,
    removed_vertices: set[tuple[int, int, Hashable]],
    contact_face_programs: dict[tuple, StateProgram | None],
    transition_verdicts: dict[tuple, bool],
    num_mosek_threads: int,
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
    list[dict[Combination, VertexCopy]],
    list[dict[ObjectState, _LeftOutCombinations]],
]:
    """Adds the object's and each finger's graph to prog, without the vertices of
    removed_vertices, given as (0, segment, state) for the object and (1 + j, segment, state) for
    finger j. With pair programs, it adds the pairs, and, if contact_face_sets, the contact face
    sets of added_combinations, or of every combination when it is None. Without pairs, it adds the
    constraints of _exclude_fingers_beyond_the_face_on_the_table.

    Returns the object's edges, each finger's edges, each finger's pairs per segment, the contact
    face sets per segment, and the relaxations of the left-out combinations per segment. The last
    three are empty when not added.
    """

    def is_allowed(graph: int, segment: int, state: Hashable) -> bool:
        return (graph, segment, state) not in removed_vertices

    def object_vertices_on_paths(is_vertex: Callable[[int, ObjectState], bool]) -> list[list]:
        return _object_vertices_on_paths(
            problem,
            states,
            num_segments,
            allow_sliding,
            lambda segment, state: (
                state in allowed_object_vertices[segment]
                and is_allowed(0, segment, state)
                and is_vertex(segment, state)
            ),
        )

    def finger_vertices_on_paths(
        j: int, is_vertex: Callable[[int, FingerState], bool]
    ) -> list[list]:
        return _finger_vertices_on_paths(
            problem,
            states,
            num_segments,
            j,
            lambda segment, state: is_allowed(1 + j, segment, state) and is_vertex(segment, state),
        )

    if pair_programs is not None:
        object_vertices, finger_vertices = vertices_with_pairs(
            object_vertices_on_paths, finger_vertices_on_paths, pair_programs
        )
    else:
        object_vertices = object_vertices_on_paths(lambda segment, state: True)
        finger_vertices = [
            finger_vertices_on_paths(j, lambda segment, state: True)
            for j in range(problem.num_fingers)
        ]
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        states.object_states,
        num_segments,
        {
            state: (
                with_only_bounding_boxes(*_object_segment_program(problem, state, n))
                if pair_programs is not None
                else _object_state_program(problem, state, n, relaxation_method)
            )
            for state in states.object_states
        },
        lambda state: object_next_states(problem, state, allow_sliding),
        states.object_initial_states,
        states.object_final_states,
        lambda segment, state: state in object_vertices[segment],
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=initial_pose_values,
        final_values=target_pose_values,
    )
    finger_graphs = [
        add_finger_graph_relaxation(
            prog,
            *states.finger_states[j],
            lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
            num_segments,
            initial_finger_positions[j],
            (
                (lambda state: _finger_segment_bounds_program(problem, state, n))
                if pair_programs is not None
                else (lambda state: finger_segment_program(problem, state, n))
            ),
            lambda segment, state, j=j: state in finger_vertices[j][segment],
        )
        for j in range(problem.num_fingers)
    ]
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]] = [
        [] for _ in finger_graphs
    ]
    combinations: list[dict[Combination, VertexCopy]] = []
    left_out: list[dict[ObjectState, _LeftOutCombinations]] = []
    if pair_programs is None:
        for segment in range(num_segments):
            for finger_edges in finger_graphs:
                _exclude_fingers_beyond_the_face_on_the_table(
                    prog, segment, object_edges, finger_edges
                )
        return object_edges, finger_graphs, pairs, combinations, left_out
    fingers_free = [
        all(not state.is_contact for vertices in finger_vertices for state in vertices[segment])
        for segment in range(num_segments)
    ]
    for segment in range(num_segments):
        for j, finger_edges in enumerate(finger_graphs):
            pairs[j].append(
                _add_pairwise_coupling(
                    prog, segment, object_edges, finger_edges, pair_programs[j][segment]
                )
            )
            if segment > 0:
                _add_transition_constraints(
                    prog,
                    problem,
                    segment,
                    n,
                    object_edges,
                    pairs[j][segment],
                    fingers_free=fingers_free[segment],
                    last_pose=target_pose_values if segment == num_segments - 1 else None,
                    num_mosek_threads=num_mosek_threads,
                    transition_verdicts=transition_verdicts,
                )
    if contact_face_sets:
        poses = _poses_fixed_by_pair_programs(
            pair_programs[0], initial_pose_values, target_pose_values
        )
        for segment in range(num_segments):
            candidates = _contact_face_combinations(
                object_vertices[segment],
                [vertices[segment] for vertices in finger_vertices],
                [programs[segment] for programs in pair_programs],
            )
            chosen = (
                candidates
                if added_combinations is None
                else [c for c in candidates if c in added_combinations[segment]]
            )
            programs = {
                combination: program
                for combination in chosen
                if (
                    program := _contact_face_program_from_cache(
                        problem,
                        combination,
                        n,
                        *poses[segment],
                        contact_face_programs,
                        num_mosek_threads,
                    )
                )
                is not None
            }
            left_out_combinations = [
                c
                for c in candidates
                if c not in chosen
                and contact_face_programs.get(_contact_face_program_key(c, *poses[segment]), 0)
                is not None
            ]
            segment_sets, segment_left_out = _add_contact_face_sets(
                prog,
                problem,
                segment,
                n,
                object_edges,
                finger_graphs,
                programs,
                left_out_combinations,
                *poses[segment],
            )
            combinations.append(segment_sets)
            left_out.append(segment_left_out)
    return object_edges, finger_graphs, pairs, combinations, left_out


def _add_force_and_torque_coupling(
    prog: MathematicalProgram,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    num_segments: int,
    n: int,
) -> None:
    """Adds, at each knot point k = 0, …, n − 2 of each segment, that F summed over the copies on
    the incoming edges of the segment's object vertices equals f summed over the fingers and the
    copies on the incoming edges of their vertices, and the same for τ."""
    for segment in range(num_segments):
        object_copies = incoming_copies(object_edges, segment)
        for k in range(n - 1):
            finger_force, finger_torque = summed_finger_force_and_torque(finger_graphs, segment, k)
            for row in range(2):
                object_force = sum(
                    c.scaled(c.variables.finger_forces[k][row]) for c in object_copies
                )
                prog.AddLinearEqualityConstraint(object_force - finger_force[row] == 0)
            object_torque = sum(c.scaled(c.variables.finger_torques[k]) for c in object_copies)
            prog.AddLinearEqualityConstraint(object_torque - finger_torque == 0)


def _paths_to_round(
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    result: MathematicalProgramResult,
    num_sampled_paths: int,
) -> list[tuple[list[VertexCopy], list[list[VertexCopy]]]]:
    """Returns the object's path and each finger's path of the sequences to round.

    The first sequence follows the largest flow in each graph. The others come from one walk per
    graph by sample_path, with the random seed 0. Sequences of states already in the list are
    skipped. Sampling stops at num_sampled_paths more sequences or after 10 · num_sampled_paths
    walks per graph, whichever comes first.
    """
    rng = np.random.default_rng(0)
    paths = [
        (
            follow_largest_flow(object_edges, result),
            [follow_largest_flow(edges, result) for edges in finger_graphs],
        )
    ]
    seen = {_state_sequences(*paths[0])}
    for _ in range(10 * num_sampled_paths):
        if len(paths) > num_sampled_paths:
            break
        object_path = sample_path(object_edges, result, rng)
        finger_paths = [sample_path(edges, result, rng) for edges in finger_graphs]
        key = _state_sequences(object_path, finger_paths)
        if key not in seen:
            seen.add(key)
            paths.append((object_path, finger_paths))
    return paths


def _round_path(
    problem: VerticalPlaneProblem,
    result: MathematicalProgramResult,
    object_path: list[VertexCopy],
    finger_paths: list[list[VertexCopy]],
    is_largest_flow: bool,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    num_mosek_threads: int,
) -> RoundingCandidate:
    """Solves the restriction to the paths' states, then SNOPT from its first moments."""
    object_states = [copy.state for copy in object_path]
    finger_states = _finger_states_per_segment(finger_paths)
    restriction = solve_state_sequence_restriction(
        problem,
        object_states,
        finger_states,
        n,
        _pose_values(initial_pose),
        initial_finger_positions,
        _pose_values(target_pose),
        RelaxationMethod.EQUALITY_COORDINATES,
        num_mosek_threads,
    )
    rounded = solve_state_sequence_with_snopt(
        problem,
        object_states,
        finger_states,
        n,
        _pose_values(initial_pose),
        initial_finger_positions,
        _pose_values(target_pose),
        restriction.knot_points,
    )
    return RoundingCandidate(
        is_largest_flow,
        object_states,
        finger_states,
        _relaxed_knot_points(result, object_path, finger_paths, n),
        restriction,
        rounded,
    )


def _finger_states_per_segment(
    finger_paths: list[list[VertexCopy]],
) -> list[tuple[FingerState, ...]]:
    return [tuple(path[s].state for path in finger_paths) for s in range(len(finger_paths[0]))]


def _state_sequences(
    object_path: list[VertexCopy], finger_paths: list[list[VertexCopy]]
) -> tuple[tuple[ObjectState, ...], tuple[tuple[FingerState, ...], ...]]:
    return (
        tuple(copy.state for copy in object_path),
        tuple(_finger_states_per_segment(finger_paths)),
    )


def _finger_graph_states_with_beyond_table_edge(
    problem: VerticalPlaneProblem, n: int, initial_finger_position: npt.NDArray[np.float64]
) -> tuple[list[FingerState], list[FingerState]]:
    """Returns the states of a finger's graph and its initial states, as finger_graph_states gives
    them, and, when the table has a finite edge, a copy of each with beyond_table_edge = True.
    """
    states, initial_states = finger_graph_states(problem, n, initial_finger_position)
    if not np.isfinite(problem.table_edge_x):
        return states, initial_states

    def with_beyond_table_edge(states: list[FingerState]) -> list[FingerState]:
        return states + [state._replace(beyond_table_edge=True) for state in states]

    return with_beyond_table_edge(states), with_beyond_table_edge(initial_states)


def _finger_next_states_with_beyond_table_edge(
    problem: VerticalPlaneProblem, state: FingerState
) -> list[FingerState]:
    """Returns the next states of finger_next_states with the beyond_table_edge of state, and, when
    the table has a finite edge, state with beyond_table_edge flipped.
    """
    next_states = [
        next_state._replace(beyond_table_edge=state.beyond_table_edge)
        for next_state in finger_next_states(problem, state)
    ]
    if np.isfinite(problem.table_edge_x):
        next_states.append(state._replace(beyond_table_edge=not state.beyond_table_edge))
    return next_states


def _object_state_program(
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    relaxation_method: RelaxationMethod,
) -> StateProgram:
    """Returns the object's variables over a segment and the semidefinite relaxation of its program
    of _object_segment_program, made with relaxation_method, with the costs removed and returned."""
    prog, variables = _object_segment_program(problem, state, n)
    return _relaxed_state_program(
        prog,
        variables,
        _consecutive_knot_point_variables(lambda k: _object_entries(variables, k), n),
        relaxation_method,
    )


def _object_segment_program(
    problem: VerticalPlaneProblem, state: ObjectState, n: int
) -> tuple[MathematicalProgram, ObjectSegmentVariables]:
    """Returns the object's program of the state over a segment, with the bounds on F and τ of
    _add_finger_force_and_torque_bounds, and the program's variables."""
    prog = MathematicalProgram()
    variables = add_object_segment_variables(prog, problem, state, n)
    add_object_segment_constraints(prog, problem, state, variables)
    _add_finger_force_and_torque_bounds(prog, problem, variables)
    return prog, variables


def _add_finger_force_and_torque_bounds(
    prog: MathematicalProgram, problem: VerticalPlaneProblem, variables: ObjectSegmentVariables
) -> None:
    """Adds |Fᵣ| ≤ F̄ for each entry r of F and |τ| ≤ 2 w F̄ at knot points k = 0, …, n − 2, where
    F̄ = num_fingers · FORCE_COMPONENT_BOUND and w is the workspace's half width."""
    force_bound = problem.num_fingers * FORCE_COMPONENT_BOUND
    torque_bound = 2 * problem.workspace_half_width * force_bound
    for k in range(len(variables.poses) - 1):
        prog.AddBoundingBoxConstraint(-force_bound, force_bound, variables.finger_forces[k])
        prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, variables.finger_torques[k])


def _object_states_holding_pose(
    problem: VerticalPlaneProblem,
    states: list[ObjectState],
    n: int,
    k: int,
    pose_values: npt.NDArray[np.float64],
) -> list[ObjectState]:
    """Returns the states whose constraints on the pose at knot point k hold at pose_values."""

    def holds_pose(state: ObjectState) -> bool:
        prog, variables = _object_segment_program(problem, state, n)
        return holds_values(prog, variables.poses[k], pose_values)

    return [state for state in states if holds_pose(state)]


def _finger_segment_bounds_program(
    problem: VerticalPlaneProblem, state: FingerState, n: int
) -> StateProgram:
    """Returns the finger's variables over a segment and the box of their bounds, with each entry
    of x in [−w, w], where w is the workspace's half width, and no costs."""
    prog = MathematicalProgram()
    variables = add_finger_segment_constraints(prog, problem, state, n)
    bound = problem.workspace_half_width
    for x in variables.xs:
        prog.AddBoundingBoxConstraint(-bound, bound, x)
    return with_only_bounding_boxes(prog, variables)


def _exclude_fingers_beyond_the_face_on_the_table(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_edges: list[GraphEdge],
) -> None:
    """Adds, for each object state flat on face i or with face i against the wall, and each finger
    state on or beyond face i, that the flows into the two vertices of the segment sum to at most 1.

    Flat on face i, the space beyond face i is the table, and with face i against the wall, it is
    the wall. So no plan has both states in one segment. For flows in {0, 1}, the constraint removes exactly the plans with both states in the
    segment.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = incoming_copies_by_state(finger_edges, segment)
    for object_state, copies in object_copies.items():
        faces = _faces_on_table_or_wall(object_state)
        if not faces:
            continue
        object_flow = sum(copy.flow for copy in copies)
        for finger_state, finger_state_copies in finger_copies.items():
            if finger_state.face_idx in faces:
                finger_flow = sum(copy.flow for copy in finger_state_copies)
                prog.AddLinearConstraint(object_flow + finger_flow <= 1)


def _add_pairwise_coupling(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_edges: list[GraphEdge],
    pair_programs: dict[tuple[ObjectState, FingerState], StateProgram],
) -> dict[tuple[ObjectState, FingerState], VertexCopy]:
    """Couples the object's and one finger's vertices of a segment through a set per pair of states,
    and returns, for each pair (o, σ), the copy that holds its weight and scaled point.

    Let P_oσ be the set of the pair (o, σ) of pair_programs, for each pair whose two vertices are
    in the segment.

    - The pair has a weight y_oσ ≥ 0 and a point z_oσ ∈ y_oσ P_oσ.
    - The sum of y_oσ over σ equals the flow into the object's vertex (segment, o), and the sum
      over o equals the flow into the finger's vertex (segment, σ).
    - The sum of the object variables of z_oσ over σ equals the object's scaled variables summed
      over the copies on the incoming edges of (segment, o). The same holds for the finger
      variables, summed over o.
    - Each pair carries the costs of its program, in perspective form.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = incoming_copies_by_state(finger_edges, segment)
    pairs = {
        (o, f): add_pair(prog, segment, (o, f), pair_programs[(o, f)])
        for o in object_copies
        for f in finger_copies
        if (o, f) in pair_programs
    }
    for o, copies in object_copies.items():
        add_sum_equalities(
            prog,
            [pair for (pair_o, _), pair in pairs.items() if pair_o == o],
            lambda pair: _object_entries(pair.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for f, copies in finger_copies.items():
        add_sum_equalities(
            prog,
            [pair for (_, pair_f), pair in pairs.items() if pair_f == f],
            lambda pair: _finger_entries(pair.variables.finger_variables),
            copies,
            lambda copy: _finger_entries(copy.variables),
        )
    return pairs


def _pair_programs_by_segment(
    problem: VerticalPlaneProblem,
    object_vertices: list[list[ObjectState]],
    finger_vertices: list[list[FingerState]],
    num_segments: int,
    n: int,
    with_object_cost: bool,
    without_costs_of_contact_finger: bool,
    all_fingers_free: list[bool],
    initial_values: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    final_pose_values: npt.NDArray[np.float64],
    num_mosek_threads: int,
    cache: dict[tuple, StateProgram | None],
) -> list[dict[tuple[ObjectState, FingerState], StateProgram]]:
    """Returns, per segment, the program of _pair_program of each pair of an object vertex and a
    finger vertex of the segment that can occur together, with no cost if
    without_costs_of_contact_finger and the finger is in contact.

    A pair cannot occur when the object is flat on face i and the finger is on or beyond face i,
    where the table is, when face i is against the wall and the finger is on or beyond face i,
    where the wall is, or when MOSEK reports the pair's set infeasible.

    - In the first segment, initial_values fixes the object's pose and the finger's position at
      the first knot point.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of a segment fix the object's pose, or the
      finger's position, at the last knot point to one value, the next segment's pair programs
      fix it at their first knot point to that value. Every plan's states in a segment are
      vertices, so the plan's pair program is one of them.
    - In a segment where all_fingers_free is true, the pair programs fix F = 0 and τ = 0.

    cache holds the programs built so far, or None for an infeasible one, by their fixed values,
    settings and pair, and gets each new one.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    first_pose, first_finger_position = initial_values
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose_values if segment == num_segments - 1 else None
        key = tuple(
            None if values is None else tuple(np.round(values, 9))
            for values in (first_pose, first_finger_position, last_pose)
        ) + (all_fingers_free[segment], with_object_cost, without_costs_of_contact_finger)
        pair_programs = {}
        for o in object_vertices[segment]:
            for f in finger_vertices[segment]:
                if f.face_idx in _faces_on_table_or_wall(o):
                    continue
                if key + (o, f) not in cache:
                    program = _pair_program(
                        problem,
                        o,
                        f,
                        n,
                        with_object_cost,
                        all_fingers_free[segment],
                        first_pose,
                        first_finger_position,
                        last_pose,
                    )
                    if without_costs_of_contact_finger and f.is_contact:
                        program = program._replace(costs=[])
                    is_feasible = not is_infeasible(program.convex_program, options)
                    cache[key + (o, f)] = program if is_feasible else None
                if cache[key + (o, f)] is not None:
                    pair_programs[(o, f)] = cache[key + (o, f)]
        by_segment.append(pair_programs)
        first_pose = _value_fixed_in_all(
            pair_programs.values(), lambda variables: variables.object_variables.poses[-1]
        )
        first_finger_position = _value_fixed_in_all(
            pair_programs.values(), lambda variables: variables.finger_variables.xs[-1]
        )
    return by_segment


def _value_fixed_in_all(
    state_programs: Iterable[StateProgram],
    entries_of: Callable[[_PairVariables], npt.NDArray[np.object_]],
) -> npt.NDArray[np.float64] | None:
    """Returns the value to which the linear equalities of every program fix its entries, or None
    if some program leaves them free or two fix them to different values."""
    values = [
        value_fixed_by_linear_equalities(p.convex_program, entries_of(p.variables))
        for p in state_programs
    ]
    fixed_values = [v for v in values if v is not None]
    if not values or len(fixed_values) < len(values):
        return None
    if not all(np.allclose(v, fixed_values[0], atol=1e-9) for v in fixed_values):
        return None
    return fixed_values[0]


def _faces_on_table_or_wall(state: ObjectState) -> list[int]:
    """Returns the face that lies on the table when the state is flat, and the face against the
    wall."""
    faces = []
    if state.contact == TableContact.FLAT:
        faces.append(state.index)
    if state.wall_contact == WallContact.FACE:
        faces.append(state.wall_index)
    return faces


def _pair_program(
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    finger_state: FingerState,
    n: int,
    with_object_cost: bool,
    fingers_free: bool,
    first_pose: npt.NDArray[np.float64] | None,
    first_finger_position: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    previous_object_state: ObjectState | None = None,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the joint program of an object state and a
    finger state over a segment, with its costs removed and returned.

    The joint program holds the object's and the finger's constraints, and the finger-table
    constraint between the object's pose and the finger's position x, and, with a wall, the
    finger-wall constraint. Let f and τ_f be the
    finger's force and torque.

    - With one finger, F = f and τ = τ_f.
    - With several fingers, F and τ have the bounds of _add_finger_force_and_torque_bounds.
    - If fingers_free, F = 0 and τ = 0.
    - If given, first_pose fixes the object's pose and first_finger_position fixes x at the first
      knot point, and last_pose fixes the object's pose at the last knot point.
    - If given, the object's pose at the first knot point also meets the constraints of
      add_object_pose_constraints and add_orientation_of_faces_in_contact for
      previous_object_state.
    - Every pose meets add_orientation_of_faces_in_contact for the object state.

    Its costs are the finger's, and the object's if with_object_cost.

    NOTE: The equality coordinates relaxation eliminates the coordinates that the linear
    equalities fix, so its moment matrices can be positive definite.
    """
    pair_prog = MathematicalProgram()
    obj = add_object_segment_variables(pair_prog, problem, object_state, n)
    add_object_segment_constraints(pair_prog, problem, object_state, obj)
    if not with_object_cost:
        for cost in pair_prog.GetAllCosts():
            pair_prog.RemoveCost(cost)
    finger = add_finger_segment_constraints(pair_prog, problem, finger_state, n)
    for pose, x in zip(obj.poses, finger.xs):
        add_finger_table_constraint(pair_prog, problem, pose, x, finger_state.beyond_table_edge)
        if problem.wall is not None:
            add_finger_wall_constraint(pair_prog, problem, pose, x)
    if problem.num_fingers == 1:
        for k in range(n - 1):
            for row in range(2):
                pair_prog.AddLinearEqualityConstraint(
                    obj.finger_forces[k][row] - finger.fs[k][row] == 0
                )
            pair_prog.AddConstraint(obj.finger_torques[k] - finger.taus[k] == 0)
    else:
        _add_finger_force_and_torque_bounds(pair_prog, problem, obj)
    if fingers_free:
        for k in range(n - 1):
            pair_prog.AddLinearEqualityConstraint(np.eye(2), np.zeros(2), obj.finger_forces[k])
            pair_prog.AddLinearEqualityConstraint(np.eye(1), np.zeros(1), [obj.finger_torques[k]])
    if first_pose is not None:
        pair_prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if first_finger_position is not None:
        pair_prog.AddLinearEqualityConstraint(np.eye(2), first_finger_position, finger.xs[0])
    if last_pose is not None:
        pair_prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    if previous_object_state is not None:
        add_object_pose_constraints(pair_prog, problem, previous_object_state, obj.poses[0])
        add_orientation_of_faces_in_contact(
            pair_prog, problem, previous_object_state, obj.poses[:1]
        )
    add_orientation_of_faces_in_contact(pair_prog, problem, object_state, obj.poses)
    return _relaxed_state_program(
        pair_prog,
        _PairVariables(obj, finger),
        _consecutive_knot_point_variables(
            lambda k: _object_entries(obj, k) + _finger_entries(finger, k), n
        ),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _contact_face(state: FingerState) -> int | None:
    """Returns the face the finger touches, or None when it is free."""
    return state.face_idx if state.is_contact else None


def _poses_fixed_by_pair_programs(
    pair_programs: list[dict[tuple[ObjectState, FingerState], StateProgram]],
    initial_pose_values: npt.NDArray[np.float64],
    final_pose_values: npt.NDArray[np.float64],
) -> list[tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]]:
    """Returns, per segment, the object's poses that the contact face programs fix at the first and
    the last knot point, or None.

    - In the first segment, initial_pose_values fixes the pose at the first knot point.
    - In the last segment, final_pose_values fixes the pose at the last knot point.
    - When the linear equalities of every pair program of one finger in a segment fix the object's
      pose at the last knot point to one value, the next segment fixes it at the first knot point
      to that value.
    """
    first_pose: npt.NDArray[np.float64] | None = initial_pose_values
    poses = []
    for segment, programs in enumerate(pair_programs):
        last_pose = final_pose_values if segment == len(pair_programs) - 1 else None
        poses.append((first_pose, last_pose))
        first_pose = _value_fixed_in_all(
            programs.values(), lambda variables: variables.object_variables.poses[-1]
        )
    return poses


def _contact_face_combinations(
    object_vertices: list[ObjectState],
    finger_vertices: list[list[FingerState]],
    pair_programs: list[dict[tuple[ObjectState, FingerState], StateProgram]],
) -> list[Combination]:
    """Returns the combinations (o, c) of a segment, with o an object vertex and c = (c₀, …, c_{J−1})
    the contact faces of fingers' vertices σ₀, …, σ_{J−1} of the segment such that each pair (o, σⱼ)
    has a program in pair_programs[j]. A plan's states in the segment are vertices and their
    pairs are feasible, so the plan's combination is one of them."""
    return [
        (o, faces)
        for o in object_vertices
        for faces in itertools.product(
            *[
                sorted(
                    {_contact_face(f) for f in vertices if (o, f) in programs},
                    key=lambda face: -1 if face is None else face,
                )
                for vertices, programs in zip(finger_vertices, pair_programs)
            ]
        )
    ]


def _contact_face_program_key(
    combination: Combination,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> tuple:
    return (combination,) + tuple(
        None if values is None else tuple(np.round(values, 9)) for values in (first_pose, last_pose)
    )


def _contact_face_program_from_cache(
    problem: VerticalPlaneProblem,
    combination: Combination,
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    cache: dict[tuple, StateProgram | None],
    num_mosek_threads: int,
) -> StateProgram | None:
    """Returns the program of _contact_face_program for the combination, or None when MOSEK
    reports its set infeasible. cache holds the programs built so far, and gets each new one."""
    key = _contact_face_program_key(combination, first_pose, last_pose)
    if key not in cache:
        options = SolverOptions()
        options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
        program = _contact_face_program(problem, *combination, n, first_pose, last_pose)
        cache[key] = None if is_infeasible(program.convex_program, options) else program
    return cache[key]


def _contact_face_program(
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    contact_faces: tuple[int | None, ...],
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the joint program of an object state and, per
    finger j, contact with face contact_faces[j], or free when it is None, over a segment, with its
    costs removed and returned.

    Let F and τ be the object's summed finger force and torque, and fⱼ and τⱼ the force and torque
    of finger j, all in the object's frame. The joint program holds:

    - the object's constraints and costs
    - for each finger in contact with face i, its position x on face i, its force in the friction
      cone, its torque τⱼ = (x − r nᵢ) × fⱼ, where r is the finger's radius and nᵢ the face's
      outward normal, and its force cost
    - at each knot point k = 0, …, n − 2, F = Σⱼ fⱼ and τ = Σⱼ τⱼ over the fingers in contact
    - first_pose and last_pose, if given, fixing the object's pose at the first and the last knot
      point
    - the orientation of add_orientation_of_faces_in_contact at every knot point

    It does not hold the finger-table constraints. The relaxation has one moment matrix per pair of
    consecutive knot points, over the object's entries and those of every finger in contact.

    Argument. Take a plan with object state o and finger states σⱼ in the segment, and let cⱼ be the
    contact face of σⱼ. The plan meets the object's constraints and each contact finger's
    constraints. The coupling of the graphs gives F = Σⱼ fⱼ and τ = Σⱼ τⱼ over all fingers, and a
    free finger has fⱼ = 0 and τⱼ = 0, so the sums over the fingers in contact hold. The plan meets
    the orientation, as the arguments of add_orientation_of_face_on_table and
    add_orientation_of_face_against_wall show, and the fixed
    poses, since every plan does. So the plan's point is feasible for the joint program of o and c,
    and its lift, the moment matrices of the point, is in the relaxation.
    """
    prog = MathematicalProgram()
    obj = add_object_segment_variables(prog, problem, object_state, n)
    add_object_segment_constraints(prog, problem, object_state, obj)
    fingers = [
        add_finger_segment_constraints(prog, problem, FingerState(face, True), n)
        for face in contact_faces
        if face is not None
    ]
    for k in range(n - 1):
        for row in range(2):
            prog.AddLinearEqualityConstraint(
                obj.finger_forces[k][row] - sum(finger.fs[k][row] for finger in fingers) == 0
            )
        prog.AddConstraint(obj.finger_torques[k] - sum(finger.taus[k] for finger in fingers) == 0)
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    add_orientation_of_faces_in_contact(prog, problem, object_state, obj.poses)
    contact_fingers = iter(fingers)
    variables = _ContactFaceSetVariables(
        obj, tuple(None if face is None else next(contact_fingers) for face in contact_faces)
    )
    return _relaxed_state_program(
        prog,
        variables,
        _consecutive_knot_point_variables(
            lambda k: (
                _object_entries(obj, k)
                + [e for finger in fingers for e in _finger_entries(finger, k)]
            ),
            n,
        ),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _add_contact_face_sets(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    contact_face_programs: dict[Combination, StateProgram],
    left_out_combinations: list[Combination],
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> tuple[dict[Combination, VertexCopy], dict[ObjectState, _LeftOutCombinations]]:
    """Couples the object's and every finger's vertices of a segment through a set per
    combination of an object state and every finger's contact face, and a relaxation of the
    left-out combinations of each object state. Returns the copies of the sets, and the
    relaxations of the left-out combinations by object state.

    Let c = (c₀, …, c_{J−1}) give, per finger j, the face it touches, or None when it is free. Let
    P_oc be the set of (o, c) in contact_face_programs. A set is added only when the segment has a
    vertex of o and, for every finger j, a vertex with contact face cⱼ. The same holds for the
    combinations of left_out_combinations, whose relaxation _add_left_out_combinations adds per
    object state.

    - The combination has a weight y_oc ≥ 0 and a point z_oc ∈ y_oc P_oc.
    - The sum of y_oc over c, and the weight r_o of the left-out combinations of o, equals the flow
      into the object's vertex (segment, o). The object variables of the z_oc and of the left-out
      combinations' object point sum to the object's scaled variables summed over the copies on
      the incoming edges of (segment, o).
    - For each finger j and face i, the sum of y_oc over the combinations with cⱼ = i, and of the
      weights r_oji of the left-out combinations' points of finger j on face i, equals the flow
      into finger j's vertices of the segment in contact with face i, and the sum of the finger j
      variables of those points equals those vertices' scaled variables. The same weights with
      i = None sum to the flow into finger j's free vertices.
    - Each combination carries the costs of its program, in perspective form.

    Argument. In a plan, let (o, c) be the plan's object state and contact faces. If (o, c) is in
    contact_face_programs, its set is feasible by the argument of _contact_face_program, and the
    segment has the plan's vertices, so the combination is added. It gets weight 1 and the lift of
    the plan's point, and every other combination and relaxation gets weight 0 and point 0. If
    (o, c) is left out, the relaxation of o's left-out combinations takes the plan's point, by the
    argument of _add_left_out_combinations, and every combination gets weight 0. So each sum
    equals the plan's flows and variables, and the perspective costs at weight 1 are the plan's
    costs.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = [incoming_copies_by_state(edges, segment) for edges in finger_graphs]

    def has_vertices(o: ObjectState, faces: tuple[int | None, ...]) -> bool:
        return o in object_copies and all(
            any(_contact_face(f) == face for f in copies)
            for face, copies in zip(faces, finger_copies)
        )

    sets = {
        (o, faces): add_pair(prog, segment, (o, faces), program)
        for (o, faces), program in contact_face_programs.items()
        if has_vertices(o, faces)
    }
    left_out_faces: dict[ObjectState, list[tuple[int | None, ...]]] = {}
    for o, faces in left_out_combinations:
        if has_vertices(o, faces):
            left_out_faces.setdefault(o, []).append(faces)
    left_out = {
        o: _add_left_out_combinations(prog, problem, segment, n, o, faces, first_pose, last_pose)
        for o, faces in left_out_faces.items()
    }
    for o, copies in object_copies.items():
        add_sum_equalities(
            prog,
            [s for (set_o, _), s in sets.items() if set_o == o]
            + ([left_out[o].object_copy] if o in left_out else []),
            lambda s: _object_entries(s.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for j, copies_by_state in enumerate(finger_copies):
        for face in {_contact_face(f) for f in copies_by_state}:
            copies = [
                copy
                for f, state_copies in copies_by_state.items()
                if _contact_face(f) == face
                for copy in state_copies
            ]
            add_sum_equalities(
                prog,
                [s for (_, faces), s in sets.items() if faces[j] == face]
                + [
                    l.finger_copies[j][face]
                    for l in left_out.values()
                    if face in l.finger_copies[j]
                ],
                lambda s, j=j: (
                    [] if face is None else _finger_entries(s.variables.finger_variables[j])
                ),
                copies,
                lambda copy: [] if face is None else _finger_entries(copy.variables),
            )
    return sets, left_out


def _add_left_out_combinations(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    o: ObjectState,
    left_out_faces: list[tuple[int | None, ...]],
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> _LeftOutCombinations:
    """Adds a relaxation of the combinations (o, c), c ∈ left_out_faces, of a segment, and returns
    its copies.

    Let O be the set of _object_program_of_combinations for o, and Gᵢ the set of
    _finger_program_in_contact for face i.

    - A weight r_o ≥ 0 and an object point in r_o O.
    - Per finger j and each contact face i that some c ∈ left_out_faces has as cⱼ, a weight
      r_oji ≥ 0, with Σᵢ r_oji = r_o, and, when i is a face, a point of finger j in r_oji Gᵢ.
    - At each knot point k = 0, …, n − 2, the object point's F equals the sum of the points' fⱼ
      over the fingers j and contact faces i, and the same holds for τ.
    - Each point carries its program's costs, in perspective form.

    Argument. In a plan with object state o and contact faces c ∈ left_out_faces, set r_o = 1 and
    r_ojcⱼ = 1, with the lifts of the plan's object variables and of each contact finger's
    variables as points, and every other weight and point to 0. The plan meets the object's
    constraints, the bounds on F and τ of _add_finger_force_and_torque_bounds, the fixed poses
    and the orientation, by the argument of _contact_face_program, so its lift is in O. Each
    contact finger meets its own constraints, so its lift is in G_cⱼ. The plan has F = Σⱼ fⱼ and
    τ = Σⱼ τⱼ over the fingers in contact, by the argument of _contact_face_program. The costs at
    weight 1 are the object's costs and the contact fingers' force costs at the plan's point.
    """
    num_fingers = problem.num_fingers
    object_copy = add_pair(
        prog,
        segment,
        (o, "left out"),
        _object_program_of_combinations(problem, o, n, first_pose, last_pose),
    )
    finger_copies: list[dict[int | None, VertexCopy]] = []
    for j in range(num_fingers):
        copies: dict[int | None, VertexCopy] = {}
        for face in sorted(
            {faces[j] for faces in left_out_faces}, key=lambda f: -1 if f is None else f
        ):
            if face is None:
                weight = prog.NewContinuousVariables(1, "r")[0]
                prog.AddBoundingBoxConstraint(0, np.inf, weight)
                empty = StateProgram(
                    _ContactFaceSetVariables(None, (None,) * num_fingers), MathematicalProgram(), []
                )
                copies[face] = VertexCopy(segment, (o, j, face), empty, np.array([]), weight)
            else:
                copies[face] = add_pair(
                    prog, segment, (o, j, face), _finger_program_in_contact(problem, face, j, n)
                )
        prog.AddLinearEqualityConstraint(
            sum(copy.flow for copy in copies.values()) - object_copy.flow == 0
        )
        finger_copies.append(copies)
    object_variables = object_copy.variables.object_variables
    contact_copies = [
        (j, copy)
        for j, copies in enumerate(finger_copies)
        for face, copy in copies.items()
        if face is not None
    ]
    for k in range(n - 1):
        for row in range(2):
            prog.AddLinearEqualityConstraint(
                object_copy.scaled(object_variables.finger_forces[k][row])
                - sum(
                    copy.scaled(copy.variables.finger_variables[j].fs[k][row])
                    for j, copy in contact_copies
                )
                == 0
            )
        prog.AddLinearEqualityConstraint(
            object_copy.scaled(object_variables.finger_torques[k])
            - sum(
                copy.scaled(copy.variables.finger_variables[j].taus[k])
                for j, copy in contact_copies
            )
            == 0
        )
    return _LeftOutCombinations(left_out_faces, object_copy, finger_copies)


def _object_program_of_combinations(
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the object's program of _object_segment_program
    with the fixed poses and the orientation of _contact_face_program, with its costs removed and
    returned. Its variables are _ContactFaceSetVariables with every finger None."""
    prog, obj = _object_segment_program(problem, state, n)
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    add_orientation_of_faces_in_contact(prog, problem, state, obj.poses)
    return _relaxed_state_program(
        prog,
        _ContactFaceSetVariables(obj, (None,) * problem.num_fingers),
        _consecutive_knot_point_variables(lambda k: _object_entries(obj, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _finger_program_in_contact(
    problem: VerticalPlaneProblem, face: int, j: int, n: int
) -> StateProgram:
    """Returns the equality coordinates relaxation of finger j's program in contact with the face
    over a segment, of add_finger_segment_constraints, with its force cost removed and returned.
    Its variables are _ContactFaceSetVariables with only finger j's."""
    prog = MathematicalProgram()
    finger = add_finger_segment_constraints(prog, problem, FingerState(face, True), n)
    return _relaxed_state_program(
        prog,
        _ContactFaceSetVariables(
            None, tuple(finger if i == j else None for i in range(problem.num_fingers))
        ),
        _consecutive_knot_point_variables(lambda k: _finger_entries(finger, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


_LEFT_OUT_WEIGHT_TOLERANCE = 1e-3


def _combinations_to_add(
    result: MathematicalProgramResult,
    left_out: list[dict[ObjectState, _LeftOutCombinations]],
    paths: list[tuple[list[VertexCopy], list[list[VertexCopy]]]],
) -> list[set[Combination]]:
    """Returns, per segment, the left-out combinations that the solution supports.

    - For each object state o whose left-out combinations have weight r_o above
      _LEFT_OUT_WEIGHT_TOLERANCE, the left-out combinations (o, c) whose weights r_ojcⱼ are above
      it for every finger j, or, if there is none, every left-out combination of o. The weights
      r_oji only fix each finger's share of each face, so the solution can put weight on a mix of
      faces that is no left-out combination.
    - The left-out combination of each sequence in paths in each segment.
    """
    to_add: list[set[Combination]] = [set() for _ in left_out]
    for segment, segment_left_out in enumerate(left_out):
        for o, relaxation in segment_left_out.items():
            if result.GetSolution(relaxation.object_copy.flow) <= _LEFT_OUT_WEIGHT_TOLERANCE:
                continue

            def smallest_weight(faces: tuple[int | None, ...]) -> float:
                return min(
                    result.GetSolution(copies[face].flow)
                    for copies, face in zip(relaxation.finger_copies, faces)
                )

            supported = {
                (o, faces)
                for faces in relaxation.faces
                if smallest_weight(faces) > _LEFT_OUT_WEIGHT_TOLERANCE
            }
            to_add[segment] |= supported or {(o, faces) for faces in relaxation.faces}
    for object_path, finger_paths in paths:
        for segment, object_copy in enumerate(object_path):
            relaxation = left_out[segment].get(object_copy.state)
            faces = tuple(_contact_face(path[segment].state) for path in finger_paths)
            if relaxation is not None and faces in relaxation.faces:
                to_add[segment].add((object_copy.state, faces))
    return to_add


_PRUNING_MARGIN = 1e-3


def _vertices_with_bound_above(
    result: MathematicalProgramResult,
    prog: MathematicalProgram,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    cost: float,
) -> set[tuple[int, int, Hashable]]:
    """Returns the vertices (g, segment, state), of the object's graph for g = 0 and of finger j's
    graph for g = 1 + j, whose lower bound L + minₑ rₑ, over the vertex's incoming edges e, exceeds
    cost by more than _PRUNING_MARGIN · max(1, |cost|). L is the relaxation's cost, and rₑ ≥ 0 is
    the dual of the bound φₑ ≥ 0, MOSEK's reduced cost of φₑ.

    Argument. Let (y, s) be an exact optimal dual solution of prog, with dual cost L. For every
    feasible point of prog, its cost minus L is the sum, over the constraints, of each dual times
    the constraint's slack, and each term is at least 0. One term is rₑ φₑ. A plan through the
    vertex is a feasible point with φₑ = 1 on one incoming edge e, so its cost is at least L + rₑ.
    MOSEK's dual meets its constraints and the duality gap only up to its tolerances, which the
    margin covers. Drake reports the reduced cost on each bound of φₑ, so rₑ is the largest of
    them, not their sum.
    """
    reduced_costs: dict[int, float] = {}
    for binding in prog.bounding_box_constraints():
        duals = result.GetDualSolution(binding)
        for variable, lower, dual in zip(
            binding.variables(), binding.evaluator().lower_bound(), duals
        ):
            if lower == 0:
                key = variable.get_id()
                reduced_costs[key] = max(reduced_costs.get(key, 0.0), dual)
    margin = _PRUNING_MARGIN * max(1.0, abs(cost))
    lower_bound = result.get_optimal_cost()
    above = set()
    for g, edges in enumerate([object_edges] + finger_graphs):
        incoming: dict[tuple[int, Hashable], list[float]] = {}
        for edge in edges:
            if edge.v is not None:
                incoming.setdefault((edge.v.segment, edge.v.state), []).append(
                    reduced_costs.get(edge.phi.get_id(), 0.0)
                )
        above |= {
            (g, segment, state)
            for (segment, state), costs in incoming.items()
            if lower_bound + min(costs) > cost + margin
        }
    return above


PoseBox = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _reachable_object_vertices(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    num_segments: int,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
    num_mosek_threads: int,
) -> list[set[ObjectState]]:
    """Returns, per segment, the object states that a plan can be in, from boxes that hold the
    object's pose (x, z, cos θ, sin θ) at the first and the last knot point of each segment.

    Let Q_s(o) be the relaxation of _object_program_with_free_fingers for state o, with F = 0 and
    τ = 0 when every finger vertex on a path in segment s is free. For boxes A and B, let
    Q_s(o, A, B) be Q_s(o) with the first pose in A and the last pose in B.

    - Forward. A₀(o) is the initial pose, for each initial state o. In segment s, o is kept if
      Q_s(o, A_s(o), B) is feasible, where B is the target pose in the last segment and the
      workspace otherwise, and E_s(o) is the box of the smallest and the largest value of each
      entry of the last pose over it. A_{s+1}(o′) is the smallest box that holds E_s(o) for every
      kept o with o′ among its next states.
    - Backward. B_{T−1}(o) is the target pose, for each state o kept in the last segment. Going
      back from the last segment, o is kept if it was kept forward and Q_s(o, A_s(o), B_s(o)) is
      feasible, and S_s(o) is the box of the first pose over it. B_{s−1}(o′) is the smallest box
      that holds S_s(o) for every kept o among the next states of o′.

    Argument. Take a plan, with state oₛ in segment s. In segment s the plan meets the object's
    constraints, the bounds on F and τ, and the orientation, as in the argument of
    _contact_face_program. When every finger vertex of the segment is free, each finger has
    f = 0 and τ = 0, and the coupling of the graphs gives F = Σⱼ fⱼ and τ = Σⱼ τⱼ, so F = 0 and
    τ = 0. So the lift of the plan's point is in Q_s(oₛ). Its first pose in segment 0 is the
    initial pose, which is in A₀(o₀). If its first pose is in A_s(oₛ), its last pose is in
    E_s(oₛ). Consecutive segments share that pose, so it is the first pose of segment s + 1, in
    A_{s+1}(oₛ₊₁). By induction, the plan is in every Q_s(oₛ, A_s(oₛ), B), so oₛ is kept
    forward. The backward pass holds the same way from the target pose.

    MOSEK's smallest and largest values hold only up to its tolerances, so each box is widened by
    _POSE_BOX_MARGIN on every side. Without the margin, an entry that every plan fixes, such as the
    height of a flat object, can get a lower bound above its upper bound, and the box is empty.
    """
    finger_vertices = [
        _finger_vertices_on_paths(problem, states, num_segments, j, lambda segment, state: True)
        for j in range(problem.num_fingers)
    ]
    fingers_free = [
        all(not state.is_contact for vertices in finger_vertices for state in vertices[segment])
        for segment in range(num_segments)
    ]
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    programs: dict[tuple[ObjectState, bool], StateProgram] = {}

    def pose_box(
        o: ObjectState, segment: int, first: PoseBox, last: PoseBox, k: int
    ) -> PoseBox | None:
        key = (o, fingers_free[segment])
        if key not in programs:
            programs[key] = _object_program_with_free_fingers(problem, o, n, fingers_free[segment])
        program = programs[key]
        prog, poses = program.convex_program, program.variables.poses
        boxes = [
            prog.AddBoundingBoxConstraint(*box, poses[i])
            for box, i in ((first, 0), (last, -1))
            if _is_variable_row(poses[i])
        ]
        bounds = []
        for entry in poses[k]:
            for sign in (1, -1):
                if not isinstance(entry, Variable):
                    bounds.append(sign * float(entry))
                    continue
                cost = prog.AddLinearCost(sign * entry)
                result = MosekSolver().Solve(prog, solver_options=options)
                prog.RemoveCost(cost)
                if not result.is_success():
                    for binding in boxes:
                        prog.RemoveConstraint(binding)
                    if result.get_solution_result() in (
                        SolutionResult.kInfeasibleConstraints,
                        SolutionResult.kInfeasibleOrUnbounded,
                    ):
                        return None
                    return _WHOLE_POSE_BOX
                bounds.append(sign * result.get_optimal_cost())
        for binding in boxes:
            prog.RemoveConstraint(binding)
        lower, upper = np.array(bounds[0::2]), np.array(bounds[1::2])
        return lower - _POSE_BOX_MARGIN, upper + _POSE_BOX_MARGIN

    def next_boxes(
        boxes: dict[ObjectState, PoseBox], follows: Callable[[ObjectState], list[ObjectState]]
    ) -> dict[ObjectState, PoseBox]:
        hulls: dict[ObjectState, PoseBox] = {}
        for o, (lower, upper) in boxes.items():
            for next_o in follows(o):
                if next_o in hulls:
                    lower_hull, upper_hull = hulls[next_o]
                    hulls[next_o] = (np.minimum(lower_hull, lower), np.maximum(upper_hull, upper))
                else:
                    hulls[next_o] = (lower, upper)
        return hulls

    def next_states(o: ObjectState) -> list[ObjectState]:
        return object_next_states(problem, o, allow_sliding)

    target_box = (target_pose_values, target_pose_values)
    first_boxes = [
        {o: (initial_pose_values, initial_pose_values) for o in states.object_initial_states}
    ]
    kept_forward = []
    for segment in range(num_segments):
        last = target_box if segment == num_segments - 1 else _WHOLE_POSE_BOX
        last_boxes = {
            o: box
            for o, first in first_boxes[segment].items()
            if (box := pose_box(o, segment, first, last, -1)) is not None
        }
        if segment == num_segments - 1:
            last_boxes = {o: b for o, b in last_boxes.items() if o in states.object_final_states}
        kept_forward.append(set(last_boxes))
        first_boxes.append(next_boxes(last_boxes, next_states))
    kept = [set() for _ in range(num_segments)]
    last_boxes = {o: target_box for o in kept_forward[-1]}
    for segment in reversed(range(num_segments)):
        start_boxes = {
            o: box
            for o, last in last_boxes.items()
            if o in kept_forward[segment]
            and (box := pose_box(o, segment, first_boxes[segment][o], last, 0)) is not None
        }
        kept[segment] = set(start_boxes)
        if segment > 0:
            last_boxes = next_boxes(
                start_boxes,
                lambda o: [p for p in kept_forward[segment - 1] if o in next_states(p)],
            )
    return kept


_POSE_BOX_MARGIN = 1e-6

_WHOLE_POSE_BOX = (np.array([-np.inf, -np.inf, -1.0, -1.0]), np.array([np.inf, np.inf, 1.0, 1.0]))


def _is_variable_row(entries: npt.NDArray[np.object_]) -> bool:
    return all(isinstance(e, Variable) for e in entries)


def _object_program_with_free_fingers(
    problem: VerticalPlaneProblem, state: ObjectState, n: int, fingers_free: bool
) -> StateProgram:
    """Returns the equality coordinates relaxation of the object's program of
    _object_segment_program with the orientation of add_orientation_of_faces_in_contact, and F = 0
    and τ = 0 at every knot point if fingers_free, without costs."""
    prog, obj = _object_segment_program(problem, state, n)
    if fingers_free:
        for k in range(n - 1):
            prog.AddLinearEqualityConstraint(np.eye(2), np.zeros(2), obj.finger_forces[k])
            prog.AddLinearEqualityConstraint(np.eye(1), np.zeros(1), [obj.finger_torques[k]])
    add_orientation_of_faces_in_contact(prog, problem, state, obj.poses)
    return _relaxed_state_program(
        prog,
        obj,
        _consecutive_knot_point_variables(lambda k: _object_entries(obj, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _vertices_with_forced_flow_bound_above(
    prog: MathematicalProgram,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    best: RoundingCandidate,
    cost: float,
    options: SolverOptions,
) -> set[tuple[int, int, Hashable]]:
    """Returns the vertices (g, segment, state), as in _vertices_with_bound_above, whose lower bound
    with their flow forced to 1 exceeds cost by more than _PRUNING_MARGIN · max(1, |cost|).

    For each graph and segment, let S be the segment's vertices that the sequence of best does not
    use. It solves prog with the flows into the vertices of S summing to 1. If MOSEK reports this
    infeasible, or optimal at a cost above the threshold, it returns S. Otherwise, it solves once
    more for each half of S, ordered by the vertices' states, in the same way.

    Argument. A plan passes through exactly one vertex of each graph in each segment. A plan
    through a vertex of S is then a feasible point of prog with the flows into S summing to 1,
    whose cost is at least the forced solve's cost. MOSEK's cost meets the dual cost only up to
    its tolerances, which the margin covers.
    """
    margin = _PRUNING_MARGIN * max(1.0, abs(cost))
    sequences = [best.object_states] + [
        [states[j] for states in best.finger_states] for j in range(len(finger_graphs))
    ]

    def bound_is_above(edges: list[GraphEdge], segment: int, group: list[Hashable]) -> bool:
        flows = [
            e.phi
            for e in edges
            if e.v is not None and e.v.segment == segment and e.v.state in group
        ]
        binding = prog.AddLinearEqualityConstraint(sum(flows) == 1)
        result = MosekSolver().Solve(prog, solver_options=options)
        prog.RemoveConstraint(binding)
        if result.get_solution_result() == SolutionResult.kInfeasibleConstraints:
            return True
        return result.is_success() and result.get_optimal_cost() > cost + margin

    above = set()
    for g, edges in enumerate([object_edges] + finger_graphs):
        segments = sorted({e.v.segment for e in edges if e.v is not None})
        for segment in segments:
            group = sorted(
                {e.v.state for e in edges if e.v is not None and e.v.segment == segment}
                - {sequences[g][segment]},
                key=str,
            )
            if not group:
                continue
            halves = (
                [group]
                if bound_is_above(edges, segment, group)
                else (
                    [group[: len(group) // 2], group[len(group) // 2 :]] if len(group) > 1 else []
                )
            )
            for half in halves:
                if half is group or bound_is_above(edges, segment, half):
                    above |= {(g, segment, state) for state in half}
    return above


def _add_transition_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    object_edges: list[GraphEdge],
    segment_pairs: dict[tuple[ObjectState, FingerState], VertexCopy],
    fingers_free: bool,
    last_pose: npt.NDArray[np.float64] | None,
    num_mosek_threads: int,
    transition_verdicts: dict[tuple, bool],
) -> None:
    """Adds, for each edge from an object state o in segment − 1 to an object state o′ ≠ o in the
    segment, that the flows of the edges into o′ whose allowed finger states lie in A(o, o′) sum to
    at most the summed weights of the pairs (o′, σ), σ ∈ A(o, o′), of the segment.

    A(o, o′) is the set of finger states σ that allow the transition from o to o′. σ allows it when
    MOSEK does not report infeasible the set of _pair_program for (o′, σ), without costs, with the
    pose at the first knot point also meeting o's pose constraints and the orientation of
    add_orientation_of_faces_in_contact for o.
    transition_verdicts holds MOSEK's earlier answers for this problem, and gets each new answer.

    Argument. Take a plan with object state o in segment − 1, o′ in the segment, and finger state σ
    in the segment. Consecutive segments share the boundary pose. So the first pose of the segment
    meets o's pose constraints and, by the arguments of add_orientation_of_face_on_table and
    add_orientation_of_face_against_wall, the orientation of o's faces in contact. The forces of o′ act at that pose. So the plan's point in the segment
    is feasible for the program of the check, its lift is in that program's relaxation, and
    σ ∈ A(o, o′). The plan uses one edge into o′, the one from o, with flow 1, and its pair (o′, σ)
    has weight 1. For a constraint whose set A contains A(o, o′), the plan's σ is in A, so the right
    side is 1 and the left side is at most 1. For any other constraint, the plan's edge is not on
    the left side, so the left side is 0 and the right side is at least 0.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    finger_states = {f for (_, f) in segment_pairs}

    def allowed_finger_states(o: ObjectState, next_o: ObjectState) -> frozenset[FingerState]:
        return frozenset(
            f
            for f in finger_states
            if (next_o, f) in segment_pairs
            and _allows_transition(
                problem,
                o,
                next_o,
                f,
                n,
                fingers_free,
                last_pose,
                options,
                transition_verdicts,
            )
        )

    edges_by_allowed: dict[tuple[ObjectState, frozenset[FingerState]], list[GraphEdge]] = {}
    for edge in object_edges:
        if edge.u is None or edge.v is None or edge.v.segment != segment:
            continue
        o, next_o = edge.u.state, edge.v.state
        if o == next_o:
            continue
        key = (next_o, allowed_finger_states(o, next_o))
        edges_by_allowed.setdefault(key, []).append(edge)
    for next_o, allowed in edges_by_allowed:
        covered_edges = [
            edge
            for (other_o, other_allowed), edges in edges_by_allowed.items()
            if other_o == next_o and other_allowed <= allowed
            for edge in edges
        ]
        prog.AddLinearConstraint(
            sum(edge.phi for edge in covered_edges)
            - sum(segment_pairs[(next_o, f)].flow for f in allowed)
            <= 0
        )


def _allows_transition(
    problem: VerticalPlaneProblem,
    o: ObjectState,
    next_o: ObjectState,
    finger_state: FingerState,
    n: int,
    fingers_free: bool,
    last_pose: npt.NDArray[np.float64] | None,
    options: SolverOptions,
    verdicts: dict[tuple, bool],
) -> bool:
    """Returns whether MOSEK does not report infeasible _pair_program for (next_o, finger_state),
    without costs, with the first pose meeting o's pose constraints and the orientation of
    add_orientation_of_faces_in_contact for o.

    verdicts holds the answers of earlier calls with the same problem, keyed by the other arguments,
    and gets this call's answer.
    """
    key = (
        o,
        next_o,
        finger_state,
        n,
        fingers_free,
        None if last_pose is None else tuple(last_pose),
    )
    if key not in verdicts:
        program = _pair_program(
            problem,
            next_o,
            finger_state,
            n,
            False,
            fingers_free,
            None,
            None,
            last_pose,
            previous_object_state=o,
        )
        verdicts[key] = not is_infeasible(program.convex_program, options)
    return verdicts[key]


def _consecutive_knot_point_variables(
    knot_point_entries: Callable[[int], list[object]], n: int
) -> list[Variables]:
    """Returns, for each k = 0, …, n − 2, the decision variables among the entries of knot points
    k and k + 1."""
    return [
        Variables(
            [
                e
                for e in knot_point_entries(k) + knot_point_entries(k + 1)
                if isinstance(e, Variable)
            ]
        )
        for k in range(n - 1)
    ]


def _relaxed_state_program(
    prog: MathematicalProgram,
    variables: ObjectSegmentVariables | _PairVariables,
    variable_groups: list[Variables],
    relaxation_method: RelaxationMethod,
) -> StateProgram:
    """Returns the variables and the semidefinite relaxation of prog made with relaxation_method,
    with one moment matrix per group of variable_groups, with its costs removed and returned."""
    if relaxation_method == RelaxationMethod.EQUALITY_COORDINATES:
        relaxation = make_equality_coordinate_relaxation(prog, variable_groups, "pivot")
    else:
        options = SemidefiniteRelaxationOptions()
        if relaxation_method == RelaxationMethod.NO_PRODUCTS:
            options.set_to_weakest()
        relaxation = MakeSemidefiniteRelaxation(prog, variable_groups, options)
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    return StateProgram(variables, relaxation, costs)


def _object_entries(variables: ObjectSegmentVariables, k: int | None = None) -> list[object]:
    """Returns the object's entries of knot point k, or of all knot points, in a fixed order."""
    knots = range(len(variables.poses)) if k is None else [k]
    return [
        entry
        for i in knots
        for entry in [
            *variables.poses[i],
            *variables.table_forces[i].flatten(),
            *variables.edge_forces[i],
            *variables.wall_forces[i].flatten(),
            *variables.finger_forces[i],
            variables.finger_torques[i],
        ]
    ]


def _finger_entries(variables: FingerSegmentVariables, k: int | None = None) -> list[object]:
    """Returns the finger's entries of knot point k, or of all knot points, in a fixed order, with
    a variable that several knot points share, such as x in contact, listed once."""
    knots = range(len(variables.xs)) if k is None else [k]
    entries = [e for i in knots for e in [*variables.xs[i], *variables.fs[i], variables.taus[i]]]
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
        for k in range(n):
            pose = [object_copy.unscaled_value(result, e) for e in obj.poses[k]]
            table_forces = [
                [object_copy.unscaled_value(result, e) for e in force]
                for force in obj.table_forces[k]
            ]
            edge_force = [object_copy.unscaled_value(result, e) for e in obj.edge_forces[k]]
            wall_forces = [
                [object_copy.unscaled_value(result, e) for e in force]
                for force in obj.wall_forces[k]
            ]
            xs = [[c.unscaled_value(result, e) for e in c.variables.xs[k]] for c in finger_copies]
            fs = [[c.unscaled_value(result, e) for e in c.variables.fs[k]] for c in finger_copies]
            knot_points.append(
                knot_point_values(
                    np.array(pose),
                    np.array(xs),
                    np.array(fs),
                    np.array(table_forces),
                    np.array(edge_force),
                    np.array(wall_forces).reshape(-1, 2),
                )
            )
    return knot_points


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])
