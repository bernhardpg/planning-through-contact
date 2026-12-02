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
  where the table is, or when its set is infeasible. A vertex with no pair is left out of the
  graphs, since its flow can then only be 0.
- When the linear equalities of every pair set of a segment fix the object's pose, or the
  finger's position, at the last knot point to one value, every pair set of the next segment
  fixes it at the first knot point to that value.
- When every finger vertex of a segment that is on a path through the graphs is free, every pair
  set of the segment fixes F = 0 and τ = 0.
- When the object is flat or overhanging on face i, every pair set fixes the orientation at every
  knot point to the one rotation that puts face i down.
- The flow of an edge between two different object states is at most the summed weights of the
  pairs whose finger state allows that transition at the segment's first knot point.

Per-edge pairs. Optionally, with pairs, each edge from an object state o to an object state o′ ≠ o
into a segment has its own pairs instead, and its own contact face sets. The pair (o → o′, σ) has
the set of the pair (o′, σ) whose program also holds o's pose constraints at the first knot point,
where the two segments meet. Its weights summed over σ equal the edge's flow, and its object
variables summed over σ equal the edge's copy. The pairs (o′, σ) then sum only to the copies on
the edge o′ → o′ and the source edge. The contact face sets split the same way. A plan's edge into
its object vertex is one of these, and the plan's point is in that edge's set, so every plan meets
the sums. The flow constraints of the transitions above are then left out, since an edge's flow
is then carried only by pairs whose finger state allows the transition.

Contact face sets. Optionally, with pairs, each segment also has a set per combination of an
object state o and contact faces c = (c₀, …, c_{J−1}), where cⱼ is the face finger j touches, or
None when finger j is free, and J is the number of fingers. The set holds the object's program,
the contact constraints of each finger in contact, and F = Σⱼ fⱼ and τ = Σⱼ τⱼ over the fingers j
in contact, where fⱼ and τⱼ are finger j's force and torque. The weights of the combinations with
object state o sum to the flow into o's vertex, and those with cⱼ = i to the flows into finger j's
vertices in contact with face i, or free when i = None. Their variables sum the same way, except
for free fingers. The combinations carry the object's costs and the force costs of the fingers in
contact, and the pairs carry only the costs of free fingers.
"""

import itertools
import time
from typing import Callable, Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    SemidefiniteRelaxationOptions,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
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
    add_finger_table_constraint,
    add_object_pose_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    add_orientation_of_face_on_table,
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


class PlanResult(NamedTuple):
    """The outcome of the graph's relaxation, with MOSEK's own verdict and time, and of rounding
    each candidate sequence of states.

    relaxed_cost is a lower bound on the cost of every plan through the graphs' states. Without
    pairs, the relaxation leaves out the finger-table constraints. graph_build_wall_time includes
    the solves that check which pair sets are infeasible. candidates[0] follows the largest flow.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    candidates: list[RoundingCandidate]
    relaxed_solution_result: str = ""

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
    object's over one segment, and, per finger, its variables if it is in contact or None."""

    object_variables: ObjectSegmentVariables
    finger_variables: tuple[FingerSegmentVariables | None, ...]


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
    per_edge_pairs: bool = False,
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the flows, and rounds each.

    The object's table contacts can slide if allow_sliding, and only stick otherwise. Without
    pairwise_coupling, the object's vertex sets use relaxation_method. With it, each segment also
    has a set per pair of an object state and a finger state, made with the equality coordinates
    relaxation. With contact_face_sets, which needs pairwise_coupling, each segment also has a set
    per combination of an object state and every finger's contact face, or free, holding the
    object's program, the contact fingers' programs and F = Σⱼ fⱼ, τ = Σⱼ τⱼ, where F and τ are
    the object's summed finger force and torque and fⱼ and τⱼ finger j's.

    The sequences are a first one of largest flow or pair weight, and up to num_sampled_paths more.
    If pairwise_coupling, paths_from_pair_weights picks them from the pairs' weights. Otherwise,
    _paths_to_round picks them from each graph's flows. Rounding a sequence solves the convex
    restriction to its states with the equality coordinates relaxation, which holds the finger-table
    constraints. Rounding then runs SNOPT from the restriction's first moments.

    With per_edge_pairs, which needs pairwise_coupling, each edge from an object state o to an
    object state o′ ≠ o into a segment has its own pairs, and its own contact face sets with
    contact_face_sets, as _add_per_edge_pairwise_coupling and _add_per_edge_contact_face_sets add
    them. The pairs and contact face sets of o′ then sum only to the copies on the edge o′ → o′
    and the source edge, and the constraints of _add_transition_constraints are left out.
    """
    if per_edge_pairs and not pairwise_coupling:
        raise ValueError("per_edge_pairs needs pairwise_coupling. Set pairwise_coupling=True.")
    if contact_face_sets and not pairwise_coupling:
        raise ValueError("contact_face_sets needs pairwise_coupling. Set pairwise_coupling=True.")
    graph_start = time.time()
    prog = MathematicalProgram()
    object_edges, finger_graphs, pairs = _add_graphs(
        prog,
        problem,
        num_segments,
        n,
        _pose_values(initial_pose),
        initial_finger_positions,
        _pose_values(target_pose),
        allow_sliding,
        relaxation_method,
        pairwise_coupling,
        contact_face_sets,
        num_mosek_threads,
        per_edge_pairs,
    )
    _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
    build_wall_time = time.time() - graph_start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve eliminator can return a solution of prog that MOSEK reports optimal but
    # that violates linear equality constraints by up to 1.2e-3.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    result = MosekSolver().Solve(prog, solver_options=options)
    if pairwise_coupling:
        paths = paths_from_pair_weights(
            object_edges,
            finger_graphs,
            pairs,
            result,
            num_sampled_paths,
            follows_object_state=(
                _follows_object_state
                if per_edge_pairs
                else lambda pair, previous_object_state: True
            ),
        )
    else:
        paths = _paths_to_round(object_edges, finger_graphs, result, num_sampled_paths)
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
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=build_wall_time,
        candidates=candidates,
        relaxed_solution_result=result.get_solution_result().name,
    )


def _add_graphs(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
    relaxation_method: RelaxationMethod,
    pairwise_coupling: bool,
    contact_face_sets: bool,
    num_mosek_threads: int,
    per_edge_pairs: bool,
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
]:
    """Adds the object's and each finger's graph to prog. With pairwise_coupling, it adds the
    pairs, and also the contact face sets if contact_face_sets. Without it, it adds the constraints
    of _exclude_fingers_beyond_the_face_on_the_table. Returns the object's edges, each finger's
    edges, and each finger's pairs per segment, which are empty lists without pairs. With
    per_edge_pairs, the pairs are keyed (o, o′, σ) as _add_per_edge_pairwise_coupling keys them.
    """
    object_states = all_object_states(problem, allow_sliding)
    object_initial_states = _object_states_holding_pose(
        problem, object_states, n, 0, initial_pose_values
    )
    object_final_states = _object_states_holding_pose(
        problem, object_states, n, n - 1, target_pose_values
    )
    finger_states = [
        _finger_graph_states_with_beyond_table_edge(
            problem, n, initial_finger_positions[j]
        )
        for j in range(problem.num_fingers)
    ]

    def object_vertices_on_paths(is_vertex: Callable[[int, ObjectState], bool]) -> list[list]:
        return vertices_on_paths(
            object_states,
            num_segments,
            lambda state: object_next_states(problem, state, allow_sliding),
            object_initial_states,
            object_final_states,
            is_vertex,
        )

    def finger_vertices_on_paths(
        j: int, is_vertex: Callable[[int, FingerState], bool]
    ) -> list[list]:
        states, initial_states = finger_states[j]
        return vertices_on_paths(
            states,
            num_segments,
            lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
            initial_states,
            states,
            is_vertex,
        )

    if pairwise_coupling:
        all_fingers_free = [
            all(
                not state.is_contact
                for j in range(problem.num_fingers)
                for state in finger_vertices_on_paths(j, lambda segment, state: True)[segment]
            )
            for segment in range(num_segments)
        ]
        pair_programs = [
            _pair_programs_by_segment(
                problem,
                object_states,
                finger_states[j][0],
                num_segments,
                n,
                with_object_cost=j == 0 and not contact_face_sets,
                all_fingers_free=all_fingers_free,
                initial_values=(initial_pose_values, initial_finger_positions[j]),
                final_pose_values=target_pose_values,
                num_mosek_threads=num_mosek_threads,
            )
            for j in range(problem.num_fingers)
        ]
        object_vertices, finger_vertices = vertices_with_pairs(
            object_vertices_on_paths, finger_vertices_on_paths, pair_programs
        )
        if contact_face_sets:
            pair_programs = _without_costs_of_contact_fingers(pair_programs)
            contact_face_programs = _contact_face_programs_by_segment(
                problem,
                object_states,
                pair_programs,
                num_segments,
                n,
                initial_pose_values,
                target_pose_values,
                num_mosek_threads,
            )
    else:
        pair_programs = None
        object_vertices = object_vertices_on_paths(lambda segment, state: True)
        finger_vertices = [
            finger_vertices_on_paths(j, lambda segment, state: True)
            for j in range(problem.num_fingers)
        ]
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        object_states,
        num_segments,
        {
            state: (
                with_only_bounding_boxes(*_object_segment_program(problem, state, n))
                if pairwise_coupling
                else _object_state_program(problem, state, n, relaxation_method)
            )
            for state in object_states
        },
        lambda state: object_next_states(problem, state, allow_sliding),
        object_initial_states,
        object_final_states,
        lambda segment, state: state in object_vertices[segment],
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=initial_pose_values,
        final_values=target_pose_values,
    )
    finger_graphs = [
        add_finger_graph_relaxation(
            prog,
            *finger_states[j],
            lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
            num_segments,
            initial_finger_positions[j],
            (
                (lambda state: _finger_segment_bounds_program(problem, state, n))
                if pairwise_coupling
                else (lambda state: finger_segment_program(problem, state, n))
            ),
            lambda segment, state, j=j: state in finger_vertices[j][segment],
        )
        for j in range(problem.num_fingers)
    ]
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]] = [
        [] for _ in finger_graphs
    ]
    transition_verdicts: dict[tuple, bool] = {}
    transition_cache: dict[tuple, StateProgram | None] = {}
    for segment in range(num_segments):
        if contact_face_sets and per_edge_pairs:
            _add_per_edge_contact_face_sets(
                prog,
                segment,
                object_edges,
                finger_graphs,
                contact_face_programs[segment],
                _contact_face_transition_programs(
                    problem,
                    segment,
                    n,
                    object_edges,
                    contact_face_programs[segment],
                    first_pose=(
                        initial_pose_values
                        if segment == 0
                        else _value_fixed_in_all(
                            pair_programs[0][segment - 1].values(),
                            lambda variables: variables.object_variables.poses[-1],
                        )
                    ),
                    last_pose=target_pose_values if segment == num_segments - 1 else None,
                    num_mosek_threads=num_mosek_threads,
                    cache=transition_cache,
                ),
            )
        elif contact_face_sets:
            _add_contact_face_sets(
                prog, segment, object_edges, finger_graphs, contact_face_programs[segment]
            )
        for j, finger_edges in enumerate(finger_graphs):
            if pair_programs is not None and per_edge_pairs:
                pairs[j].append(
                    _add_per_edge_pairwise_coupling(
                        prog,
                        segment,
                        object_edges,
                        finger_edges,
                        pair_programs[j][segment],
                        _transition_programs(
                            problem,
                            segment,
                            n,
                            object_edges,
                            pair_programs[j][segment],
                            with_object_cost=j == 0 and not contact_face_sets,
                            without_contact_finger_costs=contact_face_sets,
                            fingers_free=all_fingers_free[segment],
                            first_values=(
                                (initial_pose_values, initial_finger_positions[j])
                                if segment == 0
                                else (
                                    _value_fixed_in_all(
                                        pair_programs[j][segment - 1].values(),
                                        lambda variables: variables.object_variables.poses[-1],
                                    ),
                                    _value_fixed_in_all(
                                        pair_programs[j][segment - 1].values(),
                                        lambda variables: variables.finger_variables.xs[-1],
                                    ),
                                )
                            ),
                            last_pose=target_pose_values if segment == num_segments - 1 else None,
                            num_mosek_threads=num_mosek_threads,
                            cache=transition_cache,
                        ),
                    )
                )
            elif pair_programs is not None:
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
                        fingers_free=all_fingers_free[segment],
                        last_pose=target_pose_values if segment == num_segments - 1 else None,
                        num_mosek_threads=num_mosek_threads,
                        transition_verdicts=transition_verdicts,
                    )
            else:
                _exclude_fingers_beyond_the_face_on_the_table(
                    prog, segment, object_edges, finger_edges
                )
    return object_edges, finger_graphs, pairs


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
                object_force = sum(c.scaled(c.variables.finger_forces[k][row]) for c in object_copies)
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
    """Adds, for each object state flat on face i and each finger state on or beyond face i, that
    the flows into the two vertices of the segment sum to at most 1.

    Flat on face i, the space beyond face i is the table, so no plan has both states in one
    segment. For flows in {0, 1}, the constraint removes exactly the plans with both states in the
    segment.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = incoming_copies_by_state(finger_edges, segment)
    for object_state, copies in object_copies.items():
        if object_state.contact != TableContact.FLAT:
            continue
        object_flow = sum(copy.flow for copy in copies)
        for finger_state, finger_state_copies in finger_copies.items():
            if finger_state.face_idx == object_state.index:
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


def _follows_object_state(pair: tuple, previous_object_state: ObjectState | None) -> bool:
    """Returns whether the pair or contact face set (o, o′, …) can follow the object state of the
    previous segment, which is None in the first segment.

    One with o ≠ None belongs to the edge o → o′ and follows only o. One with o = None belongs to
    the source edge or the edge o′ → o′, and follows only None or o′.
    """
    o, next_o = pair[0], pair[1]
    if o is not None:
        return previous_object_state == o
    return previous_object_state in (None, next_o)


def _copies_by_edge_states(
    object_edges: list[GraphEdge], segment: int
) -> dict[tuple[ObjectState | None, ObjectState], list[VertexCopy]]:
    """Returns the copies on the incoming edges of the segment's object vertices, keyed (o, o′) for
    the edge o → o′ with o ≠ o′, and (None, o′) for the edge o′ → o′ and the source edge."""
    copies: dict[tuple[ObjectState | None, ObjectState], list[VertexCopy]] = {}
    for edge in object_edges:
        if edge.v is None or edge.v.segment != segment:
            continue
        o = None if edge.u is None or edge.u.state == edge.v.state else edge.u.state
        copies.setdefault((o, edge.v.state), []).append(edge.v)
    return copies


def _add_per_edge_pairwise_coupling(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_edges: list[GraphEdge],
    pair_programs: dict[tuple[ObjectState, FingerState], StateProgram],
    transition_programs: dict[tuple[ObjectState, ObjectState, FingerState], StateProgram],
) -> dict[tuple[ObjectState | None, ObjectState, FingerState], VertexCopy]:
    """Couples the object's and one finger's vertices of a segment through a set per pair of states
    and per pair of an edge between two object states and a finger state, and returns the pairs'
    weights and scaled points as copies, keyed (o, o′, σ) for the edge o → o′ and (None, o′, σ)
    otherwise.

    Let P_o′σ be the set of the pair (o′, σ) of pair_programs, and P_oo′σ the set of the edge
    o → o′, o ≠ o′, and σ of transition_programs, for the vertices in the segment.

    - Each pair has a weight y ≥ 0 and a point z ∈ y P.
    - The weights of the pairs (None, o′, σ) summed over σ equal the flows of the edges into the
      object's vertex (segment, o′) from o′ or the source. The weights of the pairs (o, o′, σ)
      summed over σ equal the flow of the edge o → o′. The object variables of z sum the same way
      to the scaled variables of the copies on those edges.
    - The weights of all pairs with finger state σ equal the flow into the finger's vertex
      (segment, σ), and their finger variables sum to the copies' scaled variables.
    - Each pair carries the costs of its program, in perspective form.

    Argument. A plan has one edge into its object vertex and one finger state σ. If the edge comes
    from o ≠ o′, the plan's point is in P_oo′σ by the argument of _transition_programs. Otherwise it
    is in P_o′σ. The pair of that edge and σ has weight 1 and the lift of the plan's point, and
    every other pair has weight 0 and point 0. So every sum holds.
    """
    copies_by_edge_states = _copies_by_edge_states(object_edges, segment)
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
            [pair for key, pair in pairs.items() if key[:2] == (o, next_o)],
            lambda pair: _object_entries(pair.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for f, copies in finger_copies.items():
        add_sum_equalities(
            prog,
            [pair for key, pair in pairs.items() if key[2] == f],
            lambda pair: _finger_entries(pair.variables.finger_variables),
            copies,
            lambda copy: _finger_entries(copy.variables),
        )
    return pairs


def _transition_programs(
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    object_edges: list[GraphEdge],
    pair_programs: dict[tuple[ObjectState, FingerState], StateProgram],
    with_object_cost: bool,
    without_contact_finger_costs: bool,
    fingers_free: bool,
    first_values: tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None],
    last_pose: npt.NDArray[np.float64] | None,
    num_mosek_threads: int,
    cache: dict[tuple, StateProgram | None],
) -> dict[tuple[ObjectState, ObjectState, FingerState], StateProgram]:
    """Returns, for each edge from an object state o to an object state o′ ≠ o into the segment and
    each finger state σ with a pair (o′, σ) in pair_programs, the program of _pair_program for
    (o′, σ) with previous_object_state o.

    The program takes with_object_cost, fingers_free, first_values (the object's pose and the
    finger's position at the first knot point, where not None) and last_pose as the segment's pair
    programs do. If without_contact_finger_costs and σ is in contact, its costs are removed. An
    entry is left out when MOSEK reports its set infeasible. cache holds the results of earlier
    calls for this problem, keyed by the arguments, with None for an infeasible set.

    Argument. In a plan with object state o in segment − 1, o′ in the segment, and finger state σ,
    the segments share the boundary pose. So the first pose of the segment meets o's pose
    constraints and, by the argument of add_orientation_of_face_on_table, the orientation of o's
    face when o is flat or overhanging. The plan's point in the segment meets every other
    constraint of the program as it meets those of the pair (o′, σ). So its lift is in the
    program's relaxation.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    first_pose, first_finger_position = first_values
    values_key = tuple(
        None if values is None else tuple(np.round(values, 9))
        for values in (first_pose, first_finger_position, last_pose)
    )
    transitions = {
        key for key in _copies_by_edge_states(object_edges, segment) if key[0] is not None
    }
    programs = {}
    for o, next_o in transitions:
        for next_o_of_pair, f in pair_programs:
            if next_o_of_pair != next_o:
                continue
            key = (o, next_o, f, n, with_object_cost, without_contact_finger_costs, fingers_free)
            key += values_key
            if key not in cache:
                relaxed = _pair_program(
                    problem,
                    next_o,
                    f,
                    n,
                    with_object_cost,
                    fingers_free,
                    first_pose,
                    first_finger_position,
                    last_pose,
                    previous_object_state=o,
                )
                if without_contact_finger_costs and f.is_contact:
                    relaxed = relaxed._replace(costs=[])
                cache[key] = None if is_infeasible(relaxed.convex_program, options) else relaxed
            if cache[key] is not None:
                programs[(o, next_o, f)] = cache[key]
    return programs


def _pair_programs_by_segment(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[FingerState],
    num_segments: int,
    n: int,
    with_object_cost: bool,
    all_fingers_free: list[bool],
    initial_values: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    final_pose_values: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> list[dict[tuple[ObjectState, FingerState], StateProgram]]:
    """Returns, per segment, the program of each pair of an object state and a finger state that
    can occur together, as _pair_programs builds them.

    - In the first segment, initial_values fixes the object's pose and the finger's position at
      the first knot point.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of a segment fix the object's pose, or the
      finger's position, at the last knot point to one value, the next segment's pair programs
      fix it at their first knot point to that value.
    - In a segment where all_fingers_free is true, the pair programs fix F = 0 and τ = 0.

    Segments with the same fixed values and the same entry of all_fingers_free share one dict.
    """
    first_pose, first_finger_position = initial_values
    cache: dict[tuple, dict[tuple[ObjectState, FingerState], StateProgram]] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose_values if segment == num_segments - 1 else None
        key = tuple(
            None if values is None else tuple(np.round(values, 9))
            for values in (first_pose, first_finger_position, last_pose)
        ) + (all_fingers_free[segment],)
        if key not in cache:
            cache[key] = _pair_programs(
                problem,
                object_states,
                finger_states,
                n,
                with_object_cost,
                all_fingers_free[segment],
                first_pose,
                first_finger_position,
                last_pose,
                num_mosek_threads,
            )
        pair_programs = cache[key]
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


def _pair_programs(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[FingerState],
    n: int,
    with_object_cost: bool,
    fingers_free: bool,
    first_pose: npt.NDArray[np.float64] | None,
    first_finger_position: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    num_mosek_threads: int,
) -> dict[tuple[ObjectState, FingerState], StateProgram]:
    """Returns the program of each pair of an object state and a finger state that can occur
    together in a segment, as _pair_program builds it.

    A pair cannot occur when the object is flat on face i and the finger is on or beyond face i,
    where the table is, or when MOSEK reports the pair's set infeasible.
    """
    pair_programs = {
        (o, f): _pair_program(
            problem,
            o,
            f,
            n,
            with_object_cost,
            fingers_free,
            first_pose,
            first_finger_position,
            last_pose,
        )
        for o in object_states
        for f in finger_states
        if not (o.contact == TableContact.FLAT and f.face_idx == o.index)
    }
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    return {
        pair: pair_program
        for pair, pair_program in pair_programs.items()
        if not is_infeasible(pair_program.convex_program, options)
    }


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
    constraint between the object's pose and the finger's position x. Let f and τ_f be the
    finger's force and torque.

    - With one finger, F = f and τ = τ_f.
    - With several fingers, F and τ have the bounds of _add_finger_force_and_torque_bounds.
    - If fingers_free, F = 0 and τ = 0.
    - If given, first_pose fixes the object's pose and first_finger_position fixes x at the first
      knot point, and last_pose fixes the object's pose at the last knot point.
    - If given, the object's pose at the first knot point also meets the constraints of
      add_object_pose_constraints for previous_object_state, and add_orientation_of_face_on_table
      when previous_object_state is flat or overhanging.
    - If the object is flat or overhanging on face i, every pose meets
      add_orientation_of_face_on_table for face i.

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
        if previous_object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
            add_orientation_of_face_on_table(
                pair_prog, problem, previous_object_state.index, obj.poses[:1]
            )
    if object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        add_orientation_of_face_on_table(pair_prog, problem, object_state.index, obj.poses)
    return _relaxed_state_program(
        pair_prog,
        _PairVariables(obj, finger),
        _consecutive_knot_point_variables(
            lambda k: _object_entries(obj, k) + _finger_entries(finger, k), n
        ),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _without_costs_of_contact_fingers(
    pair_programs: list[list[dict[tuple[ObjectState, FingerState], StateProgram]]],
) -> list[list[dict[tuple[ObjectState, FingerState], StateProgram]]]:
    """Returns pair_programs with the costs removed from every pair whose finger is in contact.

    Segments that share one dict of pair programs share one dict in the result.
    """
    without_costs: dict[int, dict[tuple[ObjectState, FingerState], StateProgram]] = {}
    for finger_pair_programs in pair_programs:
        for programs in finger_pair_programs:
            without_costs.setdefault(
                id(programs),
                {
                    (o, f): program._replace(costs=[]) if f.is_contact else program
                    for (o, f), program in programs.items()
                },
            )
    return [
        [without_costs[id(programs)] for programs in finger_pair_programs]
        for finger_pair_programs in pair_programs
    ]


def _contact_face(state: FingerState) -> int | None:
    """Returns the face the finger touches, or None when it is free."""
    return state.face_idx if state.is_contact else None


def _contact_face_programs_by_segment(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    pair_programs: list[list[dict[tuple[ObjectState, FingerState], StateProgram]]],
    num_segments: int,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    final_pose_values: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> list[dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram]]:
    """Returns, per segment, the program of _contact_face_program of each combination (o, c) of an
    object state o and contact faces c = (c₀, …, c_{J−1}), where cⱼ is the face finger j touches or
    None when it is free, and J is the number of fingers.

    A combination is kept only if, for every finger j, some pair (o, σ) of pair_programs has a
    state σ with contact face cⱼ, and MOSEK does not report its set infeasible.

    - In the first segment, initial_pose_values fixes the object's pose at the first knot point.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of finger 0 in a segment fix the object's
      pose at the last knot point to one value, the next segment's programs fix it at their first
      knot point to that value.

    Segments with the same fixed values and the same pair programs share one dict.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    first_pose: npt.NDArray[np.float64] | None = initial_pose_values
    cache: dict[tuple, dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram]] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose_values if segment == num_segments - 1 else None
        segment_pairs = [finger_pair_programs[segment] for finger_pair_programs in pair_programs]
        key = tuple(
            None if values is None else tuple(np.round(values, 9))
            for values in (first_pose, last_pose)
        ) + tuple(id(pairs) for pairs in segment_pairs)
        if key not in cache:
            combinations = [
                (o, faces)
                for o in object_states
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
                (o, faces): _contact_face_program(problem, o, faces, n, first_pose, last_pose)
                for o, faces in combinations
            }
            cache[key] = {
                combination: program
                for combination, program in programs.items()
                if not is_infeasible(program.convex_program, options)
            }
        by_segment.append(cache[key])
        first_pose = _value_fixed_in_all(
            segment_pairs[0].values(), lambda variables: variables.object_variables.poses[-1]
        )
    return by_segment


def _contact_face_program(
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    contact_faces: tuple[int | None, ...],
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    previous_object_state: ObjectState | None = None,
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
    - if the object is flat or overhanging on face i, the orientation at every knot point fixed to
      the one rotation that puts face i down
    - if previous_object_state is given, its constraints of add_object_pose_constraints on the
      pose at the first knot point, and, when it is flat or overhanging on face i, the orientation
      of add_orientation_of_face_on_table for face i there

    It does not hold the finger-table constraints. The relaxation has one moment matrix per pair of
    consecutive knot points, over the object's entries and those of every finger in contact.

    Argument. Take a plan with object state o and finger states σⱼ in the segment, and let cⱼ be the
    contact face of σⱼ. The plan meets the object's constraints and each contact finger's
    constraints. The coupling of the graphs gives F = Σⱼ fⱼ and τ = Σⱼ τⱼ over all fingers, and a
    free finger has fⱼ = 0 and τⱼ = 0, so the sums over the fingers in contact hold. The plan meets
    the orientation, as the argument of add_orientation_of_face_on_table shows, and the fixed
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
    if object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        add_orientation_of_face_on_table(prog, problem, object_state.index, obj.poses)
    if previous_object_state is not None:
        add_object_pose_constraints(prog, problem, previous_object_state, obj.poses[0])
        if previous_object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
            add_orientation_of_face_on_table(
                prog, problem, previous_object_state.index, obj.poses[:1]
            )
    contact_fingers = iter(fingers)
    variables = _ContactFaceSetVariables(
        obj, tuple(None if face is None else next(contact_fingers) for face in contact_faces)
    )
    return _relaxed_state_program(
        prog,
        variables,
        _consecutive_knot_point_variables(
            lambda k: _object_entries(obj, k)
            + [e for finger in fingers for e in _finger_entries(finger, k)],
            n,
        ),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _add_contact_face_sets(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    contact_face_programs: dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram],
) -> None:
    """Couples the object's and every finger's vertices of a segment through a set per
    combination of an object state and every finger's contact face.

    Let c = (c₀, …, c_{J−1}) give, per finger j, the face it touches, or None when it is free. Let
    P_oc be the set of (o, c) in contact_face_programs. A set is added only when the segment has a
    vertex of o and, for every finger j, a vertex with contact face cⱼ.

    - The combination has a weight y_oc ≥ 0 and a point z_oc ∈ y_oc P_oc.
    - The sum of y_oc over c equals the flow into the object's vertex (segment, o), and the sum over
      c of the object variables of z_oc equals the object's scaled variables summed over the copies
      on the incoming edges of (segment, o).
    - For each finger j and face i, the sum of y_oc over the combinations with cⱼ = i equals the
      flow into finger j's vertices of the segment in contact with face i, and the sum of the finger
      j variables of those z_oc equals those vertices' scaled variables. The weights of the
      combinations with cⱼ = None sum to the flow into finger j's free vertices.
    - Each combination carries the costs of its program, in perspective form.

    Argument. In a plan, the combination (o, c) of the plan's object state and contact faces has a
    feasible set, by the argument of _contact_face_program, and the segment has the plan's vertices,
    so the combination is added. It gets weight 1 and the lift of the plan's point, and every other
    combination gets weight 0 and point 0. So each sum equals the plan's flows and variables, and
    the perspective cost at weight 1 is the program's cost at the plan's point.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = [incoming_copies_by_state(edges, segment) for edges in finger_graphs]
    sets = {
        (o, faces): add_pair(prog, segment, (o, faces), program)
        for (o, faces), program in contact_face_programs.items()
        if o in object_copies
        and all(
            any(_contact_face(f) == face for f in copies)
            for face, copies in zip(faces, finger_copies)
        )
    }
    for o, copies in object_copies.items():
        add_sum_equalities(
            prog,
            [s for (set_o, _), s in sets.items() if set_o == o],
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
                [s for (_, faces), s in sets.items() if faces[j] == face],
                lambda s, j=j: (
                    [] if face is None else _finger_entries(s.variables.finger_variables[j])
                ),
                copies,
                lambda copy: [] if face is None else _finger_entries(copy.variables),
            )


def _contact_face_transition_programs(
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    object_edges: list[GraphEdge],
    contact_face_programs: dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram],
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    num_mosek_threads: int,
    cache: dict[tuple, StateProgram | None],
) -> dict[tuple[ObjectState, ObjectState, tuple[int | None, ...]], StateProgram]:
    """Returns, for each edge from an object state o to an object state o′ ≠ o into the segment and
    each contact faces c with a combination (o′, c) in contact_face_programs, the program of
    _contact_face_program for (o′, c) with previous_object_state o.

    first_pose and last_pose are those of the segment's combinations. An entry is left out when
    MOSEK reports its set infeasible. cache holds the results of earlier calls for this problem,
    with None for an infeasible set.

    Argument. In a plan with object state o in segment − 1 and o′ in the segment, the first pose of
    the segment meets o's pose constraints and orientation, as in the argument of
    _transition_programs, and the plan's point meets every other constraint as in the argument of
    _contact_face_program. So its lift is in the program's relaxation.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    values_key = tuple(
        None if values is None else tuple(np.round(values, 9)) for values in (first_pose, last_pose)
    )
    transitions = {
        key for key in _copies_by_edge_states(object_edges, segment) if key[0] is not None
    }
    programs = {}
    for o, next_o in transitions:
        for next_o_of_set, faces in contact_face_programs:
            if next_o_of_set != next_o:
                continue
            key = ("contact faces", o, next_o, faces, n) + values_key
            if key not in cache:
                relaxed = _contact_face_program(
                    problem, next_o, faces, n, first_pose, last_pose, previous_object_state=o
                )
                cache[key] = None if is_infeasible(relaxed.convex_program, options) else relaxed
            if cache[key] is not None:
                programs[(o, next_o, faces)] = cache[key]
    return programs


def _add_per_edge_contact_face_sets(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    contact_face_programs: dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram],
    transition_programs: dict[tuple[ObjectState, ObjectState, tuple[int | None, ...]], StateProgram],
) -> None:
    """Couples the object's and every finger's vertices of a segment as _add_contact_face_sets
    does, but with a set per combination of an incoming edge of an object vertex and contact faces.

    The combination (None, o′, c) has the set of (o′, c) in contact_face_programs, and its weights
    and object variables sum over c to the copies on the edge o′ → o′ and the source edge. The
    combination (o, o′, c) has the set of transition_programs, and its weights and object variables
    sum over c to the copy on the edge o → o′. The finger sums are those of _add_contact_face_sets,
    over all combinations.

    Argument. In a plan, the combination of the plan's edge into its object vertex and its contact
    faces has the plan's point, by the argument of _contact_face_program or of
    _contact_face_transition_programs. It gets weight 1 and the lift of the plan's point, and every
    other combination weight 0 and point 0. So each sum equals the plan's flows and variables.
    """
    copies_by_edge_states = _copies_by_edge_states(object_edges, segment)
    finger_copies = [incoming_copies_by_state(edges, segment) for edges in finger_graphs]

    def program(o: ObjectState | None, next_o: ObjectState, faces: tuple) -> StateProgram | None:
        if o is None:
            return contact_face_programs.get((next_o, faces))
        return transition_programs.get((o, next_o, faces))

    all_faces = {faces for (_, faces) in contact_face_programs}
    sets = {}
    for o, next_o in copies_by_edge_states:
        for faces in all_faces:
            set_program = program(o, next_o, faces)
            if set_program is None or not all(
                any(_contact_face(f) == face for f in copies)
                for face, copies in zip(faces, finger_copies)
            ):
                continue
            sets[(o, next_o, faces)] = add_pair(prog, segment, (o, next_o, faces), set_program)
    for (o, next_o), copies in copies_by_edge_states.items():
        add_sum_equalities(
            prog,
            [s for key, s in sets.items() if key[:2] == (o, next_o)],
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
                [s for key, s in sets.items() if key[2][j] == face],
                lambda s, j=j, face=face: (
                    [] if face is None else _finger_entries(s.variables.finger_variables[j])
                ),
                copies,
                lambda copy, face=face: [] if face is None else _finger_entries(copy.variables),
            )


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
    pose at the first knot point also meeting o's pose constraints and, when o is flat or
    overhanging on face i, the orientation of add_orientation_of_face_on_table for face i.
    transition_verdicts holds MOSEK's earlier answers for this problem, and gets each new answer.

    Argument. Take a plan with object state o in segment − 1, o′ in the segment, and finger state σ
    in the segment. Consecutive segments share the boundary pose. So the first pose of the segment
    meets o's pose constraints and, by the argument of add_orientation_of_face_on_table, the
    orientation of o's face. The forces of o′ act at that pose. So the plan's point in the segment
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
    without costs, with the first pose meeting o's pose constraints and, when o is flat or
    overhanging, the orientation of o's face.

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
            [e for e in knot_point_entries(k) + knot_point_entries(k + 1) if isinstance(e, Variable)]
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
            xs = [[c.unscaled_value(result, e) for e in c.variables.xs[k]] for c in finger_copies]
            fs = [[c.unscaled_value(result, e) for e in c.variables.fs[k]] for c in finger_copies]
            knot_points.append(
                knot_point_values(
                    np.array(pose),
                    np.array(xs),
                    np.array(fs),
                    np.array(table_forces),
                    np.array(edge_force),
                )
            )
    return knot_points


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])
