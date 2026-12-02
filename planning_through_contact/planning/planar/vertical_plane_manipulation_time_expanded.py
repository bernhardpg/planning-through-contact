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
from enum import Enum
from typing import Any, Callable, Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
import scipy.linalg
from pydrake.geometry.optimization import Spectrahedron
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
    add_scaled_cost,
    add_time_expanded_graph_relaxation,
    follow_largest_flow,
    holds_values,
    incoming_copies,
    sample_path,
    vertices_on_paths,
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


class CandidateSource(Enum):
    """How rounding picked a sequence of states: by the largest flow or pair weight, by sampling
    from them, or by the largest pair weight of the relaxation solved again with the object's
    states fixed."""

    LARGEST_FLOW = "largest flow"
    SAMPLED = "sampled"
    OBJECT_STATES_FIXED = "object states fixed"


class RoundingCandidate(NamedTuple):
    """One sequence of states tried in rounding, and the outcome of rounding it.

    relaxed_knot_points are the first moments of the relaxation the sequence was picked from, on
    the sequence's vertices. restriction is the convex restriction to the sequence, and rounded is
    SNOPT from the restriction's first moments. The knot points list one entry per segment and
    knot point, ordered as knot_point_values.
    """

    source: CandidateSource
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
    rounding_wall_time includes the solves of the relaxation with the object's states fixed.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    rounding_wall_time: float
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
    If pairwise_coupling, _paths_from_pair_weights picks them from the pairs' weights, and
    _round_with_fixed_object_states adds the sequences of further solves of the relaxation, each
    with the object's states fixed. Otherwise, _paths_to_round picks them from each graph's flows.
    Rounding a sequence solves the convex restriction to its states with the equality coordinates
    relaxation, which holds the finger-table constraints. Rounding then runs SNOPT from the
    restriction's first moments.
    """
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
    )
    _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
    build_wall_time = time.time() - graph_start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    result = MosekSolver().Solve(prog, solver_options=options)
    rounding_start = time.time()
    if pairwise_coupling:
        paths = _paths_from_pair_weights(
            object_edges, finger_graphs, pairs, result, num_sampled_paths
        )
    else:
        paths = _paths_to_round(object_edges, finger_graphs, result, num_sampled_paths)
    candidates = [
        _round_path(
            problem,
            result,
            object_path,
            finger_paths,
            CandidateSource.LARGEST_FLOW if i == 0 else CandidateSource.SAMPLED,
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
        )
        for i, (object_path, finger_paths) in enumerate(paths)
    ]
    if pairwise_coupling:
        candidates += _round_with_fixed_object_states(
            prog,
            options,
            problem,
            object_edges,
            finger_graphs,
            pairs,
            candidates,
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
        )
    return PlanResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=build_wall_time,
        rounding_wall_time=time.time() - rounding_start,
        candidates=candidates,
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
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
]:
    """Adds the object's and each finger's graph to prog. With pairwise_coupling, it adds the
    pairs, and also the contact face sets if contact_face_sets. Without it, it adds the constraints
    of _exclude_fingers_beyond_the_face_on_the_table. Returns the object's edges, each finger's
    edges, and each finger's pairs per segment, which are empty lists without pairs.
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
        object_vertices, finger_vertices = _vertices_with_pairs(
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
                _with_only_bounding_boxes(*_object_segment_program(problem, state, n))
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
    for segment in range(num_segments):
        if contact_face_sets:
            _add_contact_face_sets(
                prog, segment, object_edges, finger_graphs, contact_face_programs[segment]
            )
        for j, finger_edges in enumerate(finger_graphs):
            if pair_programs is not None:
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


def _round_with_fixed_object_states(
    prog: MathematicalProgram,
    options: SolverOptions,
    problem: VerticalPlaneProblem,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
    candidates: list[RoundingCandidate],
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    num_mosek_threads: int,
) -> list[RoundingCandidate]:
    """Returns the candidates of solving prog again with the object's states fixed to one sequence
    at a time.

    The sequences are the distinct object sequences of candidates, in order. If no candidate rounds,
    they also include every sequence through the object graph's edges that differs from that of
    candidates[0] in one segment. For each sequence, the flow of every object edge off the sequence
    is fixed to 0, and MOSEK solves prog with options. Unless MOSEK reports infeasible, the
    sequence of largest pair weight of that solution is rounded by _round_path. The added
    constraints are removed again, so prog is unchanged.

    NOTE: In the relaxation, a small flow through a sliding state can carry a long slide, and the
    sums of the copies at the next vertex mix it into the flow of other states. The relaxation can
    then move the object's x without a segment spent sliding, at a small cost. With the object's
    states fixed, every flow is 0 or 1, so the finger states are picked for the fixed sequence.
    """

    def round_fixed(sequence: tuple[ObjectState, ...]) -> RoundingCandidate | None:
        return _round_fixed_object_states(
            prog,
            options,
            problem,
            object_edges,
            finger_graphs,
            pairs,
            sequence,
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
        )

    object_sequences = list(dict.fromkeys(tuple(c.object_states) for c in candidates))
    found = [c for c in map(round_fixed, object_sequences) if c is not None]
    if candidates and not any(c.rounded.success for c in candidates + found):
        neighbors = _object_sequences_one_segment_apart(object_edges, candidates[0].object_states)
        found += [
            c
            for c in map(round_fixed, [s for s in neighbors if s not in object_sequences])
            if c is not None
        ]
    return found


def _round_fixed_object_states(
    prog: MathematicalProgram,
    options: SolverOptions,
    problem: VerticalPlaneProblem,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
    object_states: tuple[ObjectState, ...],
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    num_mosek_threads: int,
) -> RoundingCandidate | None:
    """Returns the rounded sequence of largest pair weight of prog solved with the object's states
    fixed to object_states, or None if MOSEK reports that program infeasible or no sequence
    follows the weights. prog is unchanged afterwards."""

    def is_on_sequence(copy: VertexCopy | None) -> bool:
        return copy is None or copy.state == object_states[copy.segment]

    fixed_flows = [
        prog.AddBoundingBoxConstraint(0, 0, edge.phi)
        for edge in object_edges
        if not (is_on_sequence(edge.u) and is_on_sequence(edge.v))
    ]
    result = MosekSolver().Solve(prog, solver_options=options)
    for binding in fixed_flows:
        prog.RemoveConstraint(binding)
    if result.get_solution_result() in (
        SolutionResult.kInfeasibleConstraints,
        SolutionResult.kInfeasibleOrUnbounded,
    ):
        return None
    paths = _paths_from_pair_weights(object_edges, finger_graphs, pairs, result, 0)
    if not paths:
        return None
    object_path, finger_paths = paths[0]
    return _round_path(
        problem,
        result,
        object_path,
        finger_paths,
        CandidateSource.OBJECT_STATES_FIXED,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        num_mosek_threads,
    )


def _object_sequences_one_segment_apart(
    object_edges: list[GraphEdge], object_states: list[ObjectState]
) -> list[tuple[ObjectState, ...]]:
    """Returns the sequences of object states, from a source edge to a target edge along the object
    graph's edges, that differ from object_states in exactly one segment."""
    edges = {
        (
            None if edge.u is None else (edge.u.segment, edge.u.state),
            None if edge.v is None else (edge.v.segment, edge.v.state),
        )
        for edge in object_edges
    }
    num_segments = len(object_states)

    def follows_edges(sequence: tuple[ObjectState, ...]) -> bool:
        vertices = [None] + list(enumerate(sequence)) + [None]
        return all((u, v) in edges for u, v in zip(vertices[:-1], vertices[1:]))

    states_by_segment = [
        list(dict.fromkeys(e.v.state for e in object_edges if e.v is not None and e.v.segment == s))
        for s in range(num_segments)
    ]
    sequences = [
        tuple(object_states[:s]) + (state,) + tuple(object_states[s + 1 :])
        for s in range(num_segments)
        for state in states_by_segment[s]
        if state != object_states[s]
    ]
    return [sequence for sequence in sequences if follows_edges(sequence)]


def _round_path(
    problem: VerticalPlaneProblem,
    result: MathematicalProgramResult,
    object_path: list[VertexCopy],
    finger_paths: list[list[VertexCopy]],
    source: CandidateSource,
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
        source,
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
    return _with_only_bounding_boxes(prog, variables)


def _with_only_bounding_boxes(
    prog: MathematicalProgram, variables: ObjectSegmentVariables | FingerSegmentVariables
) -> StateProgram:
    """Returns the variables and a program over prog's variables with only its bounding box
    constraints, and no costs."""
    box_program = MathematicalProgram()
    box_program.AddDecisionVariables(prog.decision_variables())
    for binding in prog.bounding_box_constraints():
        box_program.AddBoundingBoxConstraint(
            binding.evaluator().lower_bound(), binding.evaluator().upper_bound(), binding.variables()
        )
    return StateProgram(variables, box_program, [])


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
    object_copies = _incoming_copies_by_state(object_edges, segment)
    finger_copies = _incoming_copies_by_state(finger_edges, segment)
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
    object_copies = _incoming_copies_by_state(object_edges, segment)
    finger_copies = _incoming_copies_by_state(finger_edges, segment)
    pairs = {
        (o, f): _add_pair(prog, segment, (o, f), pair_programs[(o, f)])
        for o in object_copies
        for f in finger_copies
        if (o, f) in pair_programs
    }
    for o, copies in object_copies.items():
        _add_sum_equalities(
            prog,
            [pair for (pair_o, _), pair in pairs.items() if pair_o == o],
            lambda pair: _object_entries(pair.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for f, copies in finger_copies.items():
        _add_sum_equalities(
            prog,
            [pair for (_, pair_f), pair in pairs.items() if pair_f == f],
            lambda pair: _finger_entries(pair.variables.finger_variables),
            copies,
            lambda copy: _finger_entries(copy.variables),
        )
    return pairs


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
        _value_fixed_by_linear_equalities(p.convex_program, entries_of(p.variables))
        for p in state_programs
    ]
    fixed_values = [v for v in values if v is not None]
    if not values or len(fixed_values) < len(values):
        return None
    if not all(np.allclose(v, fixed_values[0], atol=1e-9) for v in fixed_values):
        return None
    return fixed_values[0]


def _value_fixed_by_linear_equalities(
    prog: MathematicalProgram, entries: npt.NDArray[np.object_]
) -> npt.NDArray[np.float64] | None:
    """Returns the value of entries on the affine set A x = b of prog's linear equalities, or None
    if that set does not fix them."""
    rows, rhs = [], []
    for binding in prog.linear_equality_constraints():
        A = np.zeros((binding.evaluator().num_constraints(), prog.num_vars()))
        A[:, prog.FindDecisionVariableIndices(binding.variables())] = binding.evaluator().GetDenseA()
        rows.append(A)
        rhs.append(binding.evaluator().lower_bound())
    if not rows:
        return None
    A, b = np.vstack(rows), np.concatenate(rhs)
    indices = [prog.FindDecisionVariableIndex(e) for e in entries]
    null_space = scipy.linalg.null_space(A)
    if np.abs(null_space[indices]).max(initial=0.0) > 1e-9:
        return None
    return np.linalg.lstsq(A, b, rcond=None)[0][indices]


def _vertices_with_pairs(
    object_vertices_on_paths: Callable[[Callable[[int, ObjectState], bool]], list[list]],
    finger_vertices_on_paths: Callable[[int, Callable[[int, FingerState], bool]], list[list]],
    pair_programs: list[list[dict[tuple[ObjectState, FingerState], StateProgram]]],
) -> tuple[list[list[ObjectState]], list[list[list[FingerState]]]]:
    """Returns the largest sets of vertices of the object's graph and of each finger's graph such
    that each vertex is on a path through vertices of the sets, each object vertex has a pair with
    a vertex of every finger's graph in its segment, and each finger vertex has a pair with an
    object vertex.

    A vertex without a pair can only have flow 0.

    NOTE: Leaving such a vertex out of the graph keeps the program strictly feasible.
    """
    object_vertices = object_vertices_on_paths(lambda segment, state: True)
    finger_vertices = [
        finger_vertices_on_paths(j, lambda segment, state: True) for j in range(len(pair_programs))
    ]
    while True:
        next_finger_vertices = [
            finger_vertices_on_paths(
                j,
                lambda s, f, j=j: f in finger_vertices[j][s]
                and any((o, f) in pair_programs[j][s] for o in object_vertices[s]),
            )
            for j in range(len(pair_programs))
        ]
        next_object_vertices = object_vertices_on_paths(
            lambda s, o: o in object_vertices[s]
            and all(
                any((o, f) in pair_programs[j][s] for f in next_finger_vertices[j][s])
                for j in range(len(pair_programs))
            )
        )
        if next_object_vertices == object_vertices and next_finger_vertices == finger_vertices:
            return object_vertices, finger_vertices
        object_vertices, finger_vertices = next_object_vertices, next_finger_vertices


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
        if not _is_infeasible(pair_program.convex_program, options)
    }


def _is_infeasible(prog: MathematicalProgram, options: SolverOptions) -> bool:
    """Returns whether MOSEK reports prog infeasible."""
    solution_result = MosekSolver().Solve(prog, solver_options=options).get_solution_result()
    return solution_result in (
        SolutionResult.kInfeasibleConstraints,
        SolutionResult.kInfeasibleOrUnbounded,
    )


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
                pair_prog, problem, previous_object_state.index, obj.poses[0]
            )
    if object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        for pose in obj.poses:
            add_orientation_of_face_on_table(pair_prog, problem, object_state.index, pose)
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
                if not _is_infeasible(program.convex_program, options)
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
        for pose in obj.poses:
            add_orientation_of_face_on_table(prog, problem, object_state.index, pose)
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
    object_copies = _incoming_copies_by_state(object_edges, segment)
    finger_copies = [_incoming_copies_by_state(edges, segment) for edges in finger_graphs]
    sets = {
        (o, faces): _add_pair(prog, segment, (o, faces), program)
        for (o, faces), program in contact_face_programs.items()
        if o in object_copies
        and all(
            any(_contact_face(f) == face for f in copies)
            for face, copies in zip(faces, finger_copies)
        )
    }
    for o, copies in object_copies.items():
        _add_sum_equalities(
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
            _add_sum_equalities(
                prog,
                [s for (_, faces), s in sets.items() if faces[j] == face],
                lambda s, j=j: (
                    [] if face is None else _finger_entries(s.variables.finger_variables[j])
                ),
                copies,
                lambda copy: [] if face is None else _finger_entries(copy.variables),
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
        verdicts[key] = not _is_infeasible(program.convex_program, options)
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


def _add_pair(
    prog: MathematicalProgram,
    segment: int,
    pair: tuple[ObjectState, FingerState],
    pair_program: StateProgram,
) -> VertexCopy:
    """Adds a weight y ≥ 0 and a point z ∈ y P of the pair's set P, with the pair's costs in
    perspective form, and returns them as a copy with flow y."""
    weight = prog.NewContinuousVariables(1, "y")[0]
    scaled = prog.NewContinuousVariables(pair_program.convex_program.num_vars(), "z_pair")
    Spectrahedron(pair_program.convex_program).AddPointInNonnegativeScalingConstraints(
        prog, scaled, weight
    )
    pair_copy = VertexCopy(segment, pair, pair_program, scaled, weight)
    for cost in pair_program.costs:
        add_scaled_cost(prog, cost, [pair_copy])
    return pair_copy


def _add_sum_equalities(
    prog: MathematicalProgram,
    pairs: list[VertexCopy],
    pair_entries: Callable[[VertexCopy], list[object]],
    copies: list[VertexCopy],
    copy_entries: Callable[[VertexCopy], list[object]],
) -> None:
    """Adds Σᵢ yᵢ = Σₑ φₑ, and Σᵢ zᵢ = Σₑ zₑ for each entry that is a decision variable.

    Here yᵢ and zᵢ are the weight and the scaled entry of pair i, and φₑ and zₑ are the flow and
    the scaled entry of copy e. pair_entries and copy_entries list the entries in the same order.
    """
    prog.AddLinearEqualityConstraint(
        sum(pair.flow for pair in pairs) - sum(copy.flow for copy in copies) == 0
    )
    for i, entry in enumerate(copy_entries(copies[0])):
        if not isinstance(entry, Variable):
            continue
        pair_sum = sum(pair.scaled(pair_entries(pair)[i]) for pair in pairs)
        copy_sum = sum(copy.scaled(copy_entries(copy)[i]) for copy in copies)
        prog.AddLinearEqualityConstraint(pair_sum - copy_sum == 0)


def _paths_from_pair_weights(
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
    result: MathematicalProgramResult,
    num_sampled_paths: int,
) -> list[tuple[list[VertexCopy], list[list[VertexCopy]]]]:
    """Returns the object's path and each finger's path of the sequences to round, picked jointly
    from the pairs' weights.

    A walk goes segment by segment. In each segment:

    - It picks a pair of the first finger among those whose object state and finger state follow the
      previous segment's states through an edge of each graph, a source edge in the first segment,
      and a vertex with a target edge in the last.
    - It then picks, for each other finger, a pair with that object state whose finger state follows
      that finger's previous state in the same way.

    The first sequence picks the pair of largest weight. Each other walk picks a pair with
    probability proportional to its weight, or uniformly when every weight is at most 0, with the
    random seed 0. Walks that repeat a sequence or reach a segment with no pair to pick are skipped. Sampling
    stops at num_sampled_paths more sequences or after 10 · num_sampled_paths walks.
    """
    rng = np.random.default_rng(0)
    graphs = [object_edges] + finger_graphs
    incoming = [
        {
            (e.v.segment, None if e.u is None else e.u.state, e.v.state): e.v
            for e in edges
            if e.v is not None
        }
        for edges in graphs
    ]
    num_segments = len(pairs[0])
    with_target = [
        {e.u.state for e in edges if e.v is None and e.u.segment == num_segments - 1}
        for edges in graphs
    ]

    def walk(pick: Callable[[list[VertexCopy]], int]) -> list[list[VertexCopy]] | None:
        paths: list[list[VertexCopy]] = [[] for _ in graphs]
        previous: list[object] = [None] * len(graphs)
        for segment in range(num_segments):

            def follows(g: int, state: object) -> bool:
                if (segment, previous[g], state) not in incoming[g]:
                    return False
                return segment < num_segments - 1 or state in with_target[g]

            object_state = None
            for j, finger_pairs in enumerate(pairs):
                candidates = [
                    pair
                    for (o, f), pair in finger_pairs[segment].items()
                    if follows(0, o)
                    and follows(1 + j, f)
                    and (object_state is None or o == object_state)
                ]
                if not candidates:
                    return None
                o, f = candidates[pick(candidates)].state
                object_state = o
                previous[1 + j] = f
            previous[0] = object_state
            for g in range(len(graphs)):
                previous_state = paths[g][-1].state if paths[g] else None
                paths[g].append(incoming[g][(segment, previous_state, previous[g])])
        return paths

    def weights(candidates: list[VertexCopy]) -> npt.NDArray[np.float64]:
        return np.array([max(result.GetSolution(pair.flow), 0.0) for pair in candidates])

    def sample(candidates: list[VertexCopy]) -> int:
        w = weights(candidates)
        if w.sum() <= 0:
            return int(rng.integers(len(candidates)))
        return int(rng.choice(len(candidates), p=w / w.sum()))

    found = []
    largest = walk(lambda candidates: int(np.argmax(weights(candidates))))
    if largest is not None:
        found.append((largest[0], largest[1:]))
    seen = {_state_sequences(*path) for path in found}
    for _ in range(10 * num_sampled_paths):
        if len(found) > num_sampled_paths:
            break
        paths = walk(sample)
        if paths is None:
            continue
        key = _state_sequences(paths[0], paths[1:])
        if key not in seen:
            seen.add(key)
            found.append((paths[0], paths[1:]))
    return found


def _incoming_copies_by_state(
    edges: list[GraphEdge], segment: int
) -> dict[Any, list[VertexCopy]]:
    """Returns the copies on the incoming edges of each vertex of the segment, by the vertex's state."""
    copies: dict[Any, list[VertexCopy]] = {}
    for copy in incoming_copies(edges, segment):
        copies.setdefault(copy.state, []).append(copy)
    return copies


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
