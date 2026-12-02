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
contact, and the pairs carry only the costs of free fingers. There is no combination whose contact
faces the problem does not allow, as VerticalPlaneProblem.allows_contact_faces says.
"""

import itertools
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
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation as make_equality_coordinate_relaxation,
    make_relaxation_and_second_moments,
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
    contact_faces,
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
    the solves that check which pair sets are infeasible. rounding_wall_time is the wall time in
    seconds to pick the sequences, then to solve the restriction and run SNOPT on each.
    candidates[0] follows the largest flow, unless the problem does not allow that sequence's
    contact faces.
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


class _SecondMoment(NamedTuple):
    """The second moment of a product of two variables as the linear form
    coefficients · variables over a relaxation's variables."""

    coefficients: npt.NDArray[np.float64]
    variables: npt.NDArray[np.object_]


class _FirstAndLastSecondMoments(NamedTuple):
    """The second moments of the products eₐ e_b, a ≤ b, of a program's variables e at the first
    and at the last knot point of a segment.

    - first holds them at the first knot point, in the order of _products.
    - last holds them at the last knot point, in the order of _products.

    An element of first or last is None when the relaxation does not hold that product."""

    first: list[_SecondMoment | None]
    last: list[_SecondMoment | None]


class _PairVariables(NamedTuple):
    """The variables of a pair's program:

    - the object's and the finger's over one segment
    - the second moments of the products of the entries of the pose and the finger's position at
      the first and the last knot point, or None when the program does not hold them
    """

    object_variables: ObjectSegmentVariables
    finger_variables: FingerSegmentVariables
    first_and_last_second_moments: _FirstAndLastSecondMoments | None = None


class _ContactFaceSetVariables(NamedTuple):
    """The variables of the program of an object state and every finger's contact face:

    - the object's over one segment
    - per finger, its variables if it is in contact, or None
    - the second moments of the products of the pose's entries at the first and the last knot
      point, or None when the program does not hold them
    """

    object_variables: ObjectSegmentVariables
    finger_variables: tuple[FingerSegmentVariables | None, ...]
    first_and_last_second_moments: _FirstAndLastSecondMoments | None = None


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
    tie_second_moments_across_segments: bool = True,
    cut_paths_without_sliding_or_lifting: bool = True,
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the flows, and rounds each.

    The object's table contacts can slide if allow_sliding, and only stick otherwise. Without
    pairwise_coupling, the object's vertex sets use relaxation_method. With it, each segment also
    has a set per pair of an object state and a finger state, made with the equality coordinates
    relaxation. With contact_face_sets, which needs pairwise_coupling, each segment also has a set
    per combination of an object state and every finger's contact face, or free, holding the
    object's program, the contact fingers' programs and F = Σⱼ fⱼ, τ = Σⱼ τⱼ, where F and τ are
    the object's summed finger force and torque and fⱼ and τⱼ finger j's.

    With tie_second_moments_across_segments, which needs pairwise_coupling, the relaxation also
    requires, for every two consecutive segments and every product of two entries they share, that
    the weighted second moments of the product summed over the sets of each segment are equal, as
    _tie_second_moments_across_segments states. Every plan meets these constraints.

    With cut_paths_without_sliding_or_lifting, when _every_plan_slides_or_lifts shows that every
    plan has a segment in which the object slides or does not touch the table, the relaxation also
    requires that every path of the object's flow passes a vertex whose state slides or does not
    touch the table, as _add_cut_on_paths_without_sliding_or_lifting states. Every plan meets this
    constraint.

    The sequences are a first one of largest flow or pair weight, and up to num_sampled_paths more.
    If pairwise_coupling, paths_from_pair_weights picks them from the pairs' weights. Otherwise,
    _paths_to_round picks them from each graph's flows. A sequence is rounded only if the problem
    allows the contact faces of its fingers in every segment, as
    VerticalPlaneProblem.allows_contact_faces says. Without contact_face_sets, the relaxation does
    not hold this rule. Rounding a sequence solves the convex restriction to its states with the
    equality coordinates relaxation, which holds the finger-table constraints. Rounding then runs
    SNOPT from the restriction's first moments.

    Raises RuntimeError if the problem allows no sequence picked from the relaxation.
    """
    if contact_face_sets and not pairwise_coupling:
        raise ValueError("contact_face_sets needs pairwise_coupling. Set pairwise_coupling=True.")
    if tie_second_moments_across_segments and not pairwise_coupling:
        raise ValueError(
            "tie_second_moments_across_segments needs pairwise_coupling. Set pairwise_coupling=True "
            "or tie_second_moments_across_segments=False."
        )
    graph_start = time.time()
    prog = MathematicalProgram()
    object_edges, finger_graphs, pairs, contact_face_sets_by_segment = _add_graphs(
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
        tie_second_moments_across_segments,
        num_mosek_threads,
    )
    _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
    if cut_paths_without_sliding_or_lifting and _every_plan_slides_or_lifts(
        problem, num_segments, _pose_values(initial_pose), _pose_values(target_pose)
    ):
        _add_cut_on_paths_without_sliding_or_lifting(prog, object_edges)
    if tie_second_moments_across_segments:
        for finger_pairs in pairs:
            _tie_second_moments_across_segments(
                prog, [list(segment_pairs.values()) for segment_pairs in finger_pairs]
            )
        if contact_face_sets:
            _tie_second_moments_across_segments(
                prog, [list(sets.values()) for sets in contact_face_sets_by_segment]
            )
    build_wall_time = time.time() - graph_start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve eliminator can return a solution of prog that MOSEK reports optimal but
    # that violates linear equality constraints by up to 1.2e-3.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    result = MosekSolver().Solve(prog, solver_options=options)
    rounding_start = time.time()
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
        if all(
            problem.allows_contact_faces(contact_faces(fingers))
            for fingers in _finger_states_per_segment(finger_paths)
        )
    ]
    if not candidates:
        raise RuntimeError(
            "Every sequence picked from the relaxation has contact faces that the problem does not "
            "allow, so none is rounded."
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
    with_first_and_last_second_moments: bool,
    num_mosek_threads: int,
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
    list[dict[tuple[ObjectState, tuple[int | None, ...]], VertexCopy]],
]:
    """Adds the object's and each finger's graph to prog. With pairwise_coupling, it adds the pairs,
    and also the contact face sets if contact_face_sets. Without it, it adds the constraints of
    _exclude_fingers_beyond_a_face_on_the_table_or_wall. With with_first_and_last_second_moments,
    the variables of the pairs and of the contact face sets hold the second moments of the products
    of their shared entries at the first and the last knot point.

    Returns:

    - the object's edges
    - each finger's edges
    - each finger's pairs per segment, which are empty lists without pairs
    - the contact face sets per segment, an empty list without them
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
        programs_by_arguments: dict[tuple, StateProgram | None] = {}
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
                with_first_and_last_second_moments=with_first_and_last_second_moments,
                num_mosek_threads=num_mosek_threads,
                programs_by_arguments=programs_by_arguments,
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
                with_first_and_last_second_moments,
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
                else (
                    lambda state: finger_segment_program(
                        problem,
                        state,
                        n,
                        contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
                    )
                )
            ),
            lambda segment, state, j=j: state in finger_vertices[j][segment],
        )
        for j in range(problem.num_fingers)
    ]
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]] = [
        [] for _ in finger_graphs
    ]
    contact_face_sets_by_segment = []
    transition_verdicts: dict[tuple, bool] = {}
    for segment in range(num_segments):
        if contact_face_sets:
            contact_face_sets_by_segment.append(
                _add_contact_face_sets(
                    prog, segment, object_edges, finger_graphs, contact_face_programs[segment]
                )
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
                _exclude_fingers_beyond_a_face_on_the_table_or_wall(
                    prog, segment, object_edges, finger_edges
                )
    return object_edges, finger_graphs, pairs, contact_face_sets_by_segment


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


# The tolerance below which a corner's height counts as 0 and two x values count as equal.
_CORNER_COORDINATE_TOL = 1e-7


def _every_plan_slides_or_lifts(
    problem: VerticalPlaneProblem,
    num_segments: int,
    initial_pose_values: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
) -> bool:
    """Returns True only if every plan has a segment in which the object slides or does not touch
    the table.

    Let X₀ and X_T be the sets of x coordinates of the corners within _CORNER_COORDINATE_TOL of
    height 0 at the initial and the target pose. Let l_i be the length of face i, which joins
    corners i and i + 1, and S the number of segments. It returns True if X₀ or X_T is empty, or if
    there is x ∈ X_T that differs by more than _CORNER_COORDINATE_TOL from

        x₀ + Σᵢ k_i l_i      for every x₀ ∈ X₀ and all integers k_i with Σᵢ |k_i| ≤ S.

    It assumes that no three of the object's vertices lie on a line.

    Argument. Every state that touches the table puts a corner at height 0 at every knot point. So
    if X₀ is empty, the plan's first state does not touch the table, and if X_T is empty, its last
    state does not. Otherwise, take a plan whose states all stick and touch the table. For
    s = 1, …, S, let D_s be the set of x coordinates of the corners at height 0 at the last knot
    point of segment s, and let D₀ = X₀. A segment's state holds at its first knot point, which is
    the last knot point of the segment before. In segment s:

    - Flat or overhanging on face i, corners i and i + 1 are at height 0 at every knot point, corner
      i keeps its x, and the other corners are at height ≥ 0. So the pose does not change.
    - Pivoting on corner j, corner j keeps its x. At the last knot point, the other corners at
      height 0 are neighbours of corner j, since the object is convex and no three vertices lie on
      a line. They lie a face length from corner j.

    So each x in D_s is in D_{s−1} or a face length from an element of D_{s−1}. By induction, each
    x in D_S = X_T is x₀ + Σᵢ k_i l_i as above. The argument does not use where the table ends.
    So it holds when the table has an edge, and X₀, X_T and D_s include an overhanging corner past
    the edge.
    """
    initial_x = _x_of_corners_at_zero_height(problem, initial_pose_values)
    target_x = _x_of_corners_at_zero_height(problem, target_pose_values)
    if initial_x.size == 0 or target_x.size == 0:
        return True
    reachable_x = (initial_x[:, None] + _sums_of_face_lengths(problem, num_segments)).ravel()
    return any(np.min(np.abs(reachable_x - x)) > _CORNER_COORDINATE_TOL for x in target_x)


def _x_of_corners_at_zero_height(
    problem: VerticalPlaneProblem, pose_values: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Returns the x coordinates of the corners within _CORNER_COORDINATE_TOL of height 0 at the
    pose (p, cos θ, sin θ), where corner c is at p + R c and R is the rotation by θ."""
    p, cos_th, sin_th = pose_values[:2], pose_values[2], pose_values[3]
    R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
    corners = p + problem.object_vertices @ R.T
    return corners[np.abs(corners[:, 1]) < _CORNER_COORDINATE_TOL, 0]


def _sums_of_face_lengths(problem: VerticalPlaneProblem, num_terms: int) -> npt.NDArray[np.float64]:
    """Returns the distinct values Σᵢ k_i l_i over integers k_i with Σᵢ |k_i| ≤ num_terms, where
    l_i is the length of face i.

    The sums are rounded to 12 decimals, so sums that differ only by rounding errors appear once.
    """
    faces = [problem.face(i) for i in range(problem.num_faces)]
    lengths = [np.linalg.norm(end - start) for start, end, _ in faces]
    steps = np.concatenate([lengths, np.negative(lengths)])
    sums = np.zeros(1)
    for _ in range(num_terms):
        sums = np.unique(np.round(np.concatenate([sums, (sums[:, None] + steps).ravel()]), 12))
    return sums


def _add_cut_on_paths_without_sliding_or_lifting(
    prog: MathematicalProgram, object_edges: list[GraphEdge]
) -> None:
    """Adds the constraint that every path of the object's flow passes a vertex whose state slides
    or does not touch the table. If every plan passes such a vertex, every plan meets the
    constraint.

    Let S be the object's states that slide or do not touch the table. The constraint splits each
    object edge e's flow as φₑ = φₑ⁰ + φₑ¹ with φₑ⁰, φₑ¹ ≥ 0. φₑ¹ is the flow of paths that have
    passed a vertex with a state in S at e's first vertex or before. φₑ⁰ is the flow of the other
    paths. The constraint is

        φₑ¹ = 0                            for every source edge e
        φₑ⁰ = 0                            for every edge e out of a vertex with a state in S
        Σ_{e in} φₑᵇ = Σ_{e out} φₑᵇ       for b = 0, 1, at every other vertex
        φₑ⁰ = 0                            for every target edge e

    Since φ is conserved at every vertex, a vertex with a state in S sends on all its flow as φ¹.

    Argument. Take a plan whose path passes a vertex with a state in S. Each edge of the path has
    flow 1, and every other edge has φ⁰ = φ¹ = 0.

    - A source edge has no first vertex, so its flow is on φ⁰.
    - An edge with a first vertex has its flow on φ¹ if the path has passed a vertex with a state
      in S at that vertex or before, and on φ⁰ otherwise. So the path comes into a vertex whose
      state is not in S and goes out of it on the same φᵇ.
    - The target edge leaves the path's last vertex, after the path has passed a vertex with a
      state in S, so its flow is on φ¹.

    So the plan meets the constraint.
    """

    def slides_or_lifts(state: ObjectState) -> bool:
        return state.sliding != 0 or state.contact == TableContact.NONE

    # split_flows[i] = (φₑ⁰, φₑ¹) for e = object_edges[i]
    split_flows = prog.NewContinuousVariables(len(object_edges), 2, "phi_split")
    prog.AddBoundingBoxConstraint(0, np.inf, split_flows)
    for i, edge in enumerate(object_edges):
        prog.AddLinearEqualityConstraint(split_flows[i, 0] + split_flows[i, 1] - edge.phi == 0)
    for i, edge in enumerate(object_edges):
        if edge.u is None:
            prog.AddBoundingBoxConstraint(0, 0, split_flows[i, 1])
        if edge.v is None:
            prog.AddBoundingBoxConstraint(0, 0, split_flows[i, 0])
    incoming: dict[tuple[int, Hashable], list[int]] = {}
    outgoing: dict[tuple[int, Hashable], list[int]] = {}
    for i, edge in enumerate(object_edges):
        if edge.v is not None:
            incoming.setdefault((edge.v.segment, edge.v.state), []).append(i)
        if edge.u is not None:
            outgoing.setdefault((edge.u.segment, edge.u.state), []).append(i)
    for vertex, edges_in in incoming.items():
        edges_out = outgoing.get(vertex, [])
        # GraphEdge holds a vertex's state as Hashable, and the object's graph has ObjectState.
        if slides_or_lifts(vertex[1]):  # pyright: ignore[reportArgumentType]
            prog.AddBoundingBoxConstraint(0, 0, split_flows[edges_out, 0])
            continue
        for b in range(2):
            prog.AddLinearEqualityConstraint(
                split_flows[edges_in, b].sum() - split_flows[edges_out, b].sum() == 0
            )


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
    variables = add_finger_segment_constraints(
        prog,
        problem,
        state,
        n,
        contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
    )
    bound = problem.workspace_half_width
    for x in variables.xs:
        prog.AddBoundingBoxConstraint(-bound, bound, x)
    return with_only_bounding_boxes(prog, variables)


def _exclude_fingers_beyond_a_face_on_the_table_or_wall(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_edges: list[GraphEdge],
) -> None:
    """Adds, for each object state flat on face i or with face i against the wall, and each finger
    state on or beyond face i, that the flows into the two vertices of the segment sum to at most 1.

    Flat on face i, the space beyond face i is the table, and with face i against the wall, it is
    the wall. So no plan has both states in one segment. For flows in {0, 1}, the constraint
    removes exactly the plans with both states in the segment.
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
    object_states: list[ObjectState],
    finger_states: list[FingerState],
    num_segments: int,
    n: int,
    with_object_cost: bool,
    all_fingers_free: list[bool],
    initial_values: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    final_pose_values: npt.NDArray[np.float64],
    with_first_and_last_second_moments: bool,
    num_mosek_threads: int,
    programs_by_arguments: dict[tuple, StateProgram | None],
) -> list[dict[tuple[ObjectState, FingerState], StateProgram]]:
    """Returns, per segment, the program of each pair of an object state and a finger state that
    can occur together, as _pair_programs builds them. With with_first_and_last_second_moments,
    the programs hold the second moments of the products of the
    entries of the pose and the finger's position at the first and the last knot point.
    programs_by_arguments holds the programs built so far, as in _pair_programs.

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
        key = _round_values((first_pose, first_finger_position, last_pose)) + (
            all_fingers_free[segment],
        )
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
                with_first_and_last_second_moments,
                num_mosek_threads,
                programs_by_arguments,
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


def _round_values(
    values: tuple[npt.NDArray[np.float64] | None, ...],
) -> tuple[tuple[float, ...] | None, ...]:
    """Returns each array in values rounded to 9 decimals as a tuple, or None where the array is
    None."""
    return tuple(None if array is None else tuple(np.round(array, 9)) for array in values)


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
    with_first_and_last_second_moments: bool,
    num_mosek_threads: int,
    programs_by_arguments: dict[tuple, StateProgram | None],
) -> dict[tuple[ObjectState, FingerState], StateProgram]:
    """Returns the program of each pair of an object state and a finger state that can occur
    together in a segment, as _pair_program builds it.

    A pair cannot occur when the object is flat on face i and the finger is on or beyond face i,
    where the table is, when face i is against the wall and the finger is on or beyond face i,
    where the wall is, or when MOSEK reports the pair's set infeasible.

    programs_by_arguments maps the arguments of a call of _pair_program, with the poses and the
    finger position rounded to 9 decimals, to the program that call returns, or to None when MOSEK
    reports the program's set infeasible. _pair_programs reuses the programs found there and adds
    each program it builds. All calls that share programs_by_arguments must pass the same problem.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    fixed_values = _round_values((first_pose, first_finger_position, last_pose))

    def feasible_program(o: ObjectState, f: FingerState) -> StateProgram | None:
        key = (
            o,
            f,
            n,
            with_object_cost,
            fingers_free,
            fixed_values,
            with_first_and_last_second_moments,
        )
        if key not in programs_by_arguments:
            pair_program = _pair_program(
                problem,
                o,
                f,
                n,
                with_object_cost,
                fingers_free,
                first_pose,
                first_finger_position,
                last_pose,
                with_first_and_last_second_moments=with_first_and_last_second_moments,
            )
            programs_by_arguments[key] = (
                None if is_infeasible(pair_program.convex_program, options) else pair_program
            )
        return programs_by_arguments[key]

    pair_programs = {
        (o, f): feasible_program(o, f)
        for o in object_states
        for f in finger_states
        if f.face_idx not in _faces_on_table_or_wall(o)
    }
    return {pair: program for pair, program in pair_programs.items() if program is not None}


def _faces_on_table_or_wall(state: ObjectState) -> list[int]:
    """Returns the face on the table when the state is flat and the face against the wall, each
    only if there is one."""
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
    with_first_and_last_second_moments: bool = False,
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

    Its costs are the finger's, and the object's if with_object_cost. With
    with_first_and_last_second_moments, its variables hold the second moments of the products of the
    entries of the pose and x at the first and the last knot point.

    NOTE: The equality coordinates relaxation eliminates the coordinates that the linear
    equalities fix, so its moment matrices can be positive definite.
    """
    pair_prog = MathematicalProgram()
    obj = add_object_segment_variables(pair_prog, problem, object_state, n)
    add_object_segment_constraints(pair_prog, problem, object_state, obj)
    if not with_object_cost:
        for cost in pair_prog.GetAllCosts():
            pair_prog.RemoveCost(cost)
    finger = add_finger_segment_constraints(
        pair_prog,
        problem,
        finger_state,
        n,
        contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
    )
    for pose, x in zip(obj.poses, finger.xs):
        add_finger_table_constraint(pair_prog, problem, pose, x, finger_state.beyond_table_edge)
        if problem.wall is not None:
            add_finger_wall_constraint(pair_prog, problem.wall, problem.finger_radius, pose, x)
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
        (
            [np.concatenate([obj.poses[k], finger.xs[k]]) for k in (0, n - 1)]
            if with_first_and_last_second_moments
            else None
        ),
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
    with_first_and_last_second_moments: bool,
    num_mosek_threads: int,
) -> list[dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram]]:
    """Returns, per segment, the program of _contact_face_program of each combination (o, c) of an
    object state o and contact faces c = (c₀, …, c_{J−1}), where cⱼ is the face finger j touches or
    None when it is free, and J is the number of fingers.

    A combination is kept only if, for every finger j, some pair (o, σ) of pair_programs has a
    state σ with contact face cⱼ, MOSEK does not report its set infeasible, and the problem allows
    the contact faces c, as VerticalPlaneProblem.allows_contact_faces says.

    - In the first segment, initial_pose_values fixes the object's pose at the first knot point.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of finger 0 in a segment fix the object's
      pose at the last knot point to one value, the next segment's programs fix it at their first
      knot point to that value.

    With with_first_and_last_second_moments, the programs hold the second moments of the products
    of the pose's entries at the first and the last knot point.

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
                if problem.allows_contact_faces(faces)
            ]
            programs = {
                (o, faces): _contact_face_program(
                    problem, o, faces, n, first_pose, last_pose, with_first_and_last_second_moments
                )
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
    with_first_and_last_second_moments: bool,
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
    consecutive knot points, over the object's entries and those of every finger in contact. With
    with_first_and_last_second_moments, its variables hold the second moments of the products of the
    pose's entries at the first and the last knot point.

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
        add_finger_segment_constraints(
            prog,
            problem,
            FingerState(face, True),
            n,
            contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
        )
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
            lambda k: _object_entries(obj, k)
            + [e for finger in fingers for e in _finger_entries(finger, k)],
            n,
        ),
        RelaxationMethod.EQUALITY_COORDINATES,
        [obj.poses[k] for k in (0, n - 1)] if with_first_and_last_second_moments else None,
    )


def _add_contact_face_sets(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    contact_face_programs: dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram],
) -> dict[tuple[ObjectState, tuple[int | None, ...]], VertexCopy]:
    """Couples the object's and every finger's vertices of a segment through a set per
    combination of an object state and every finger's contact face, and returns, for each
    combination, the copy that holds the set's weight and scaled point.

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
    return sets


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
    add_orientation_of_face_against_wall, the orientation of o's faces in contact. The forces of o′
    act at that pose. So the plan's point in the segment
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
            with_first_and_last_second_moments=False,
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
    variables: ObjectSegmentVariables | _PairVariables | _ContactFaceSetVariables,
    variable_groups: list[Variables],
    relaxation_method: RelaxationMethod,
    first_and_last_entries: list[npt.NDArray[np.object_]] | None = None,
) -> StateProgram:
    """Returns the variables and the semidefinite relaxation of prog made with relaxation_method,
    with one moment matrix per group of variable_groups, with its costs removed and returned.

    first_and_last_entries = [e_first, e_last], two arrays of variables of prog, needs the
    equality coordinates relaxation and variables with a first_and_last_second_moments field. When
    it is given, the relaxation holds the second moments of e_first and e_last, and the returned
    variables hold the second moments of the products eₐ e_b, a ≤ b, of e_first and of e_last."""
    if first_and_last_entries is not None:
        if relaxation_method != RelaxationMethod.EQUALITY_COORDINATES:
            raise ValueError("first_and_last_entries needs RelaxationMethod.EQUALITY_COORDINATES.")
        first_pairs, last_pairs = [_products(entries) for entries in first_and_last_entries]
        relaxation, second_moments = make_relaxation_and_second_moments(
            prog, variable_groups, "pivot", first_pairs + last_pairs
        )
        forms = [
            (
                None
                if second_moments is None or not second_moments.is_held[t]
                else _SecondMoment(second_moments.coefficients[t], second_moments.variables)
            )
            for t in range(len(first_pairs) + len(last_pairs))
        ]
        variables = variables._replace(
            first_and_last_second_moments=_FirstAndLastSecondMoments(
                forms[: len(first_pairs)], forms[len(first_pairs) :]
            )
        )
    elif relaxation_method == RelaxationMethod.EQUALITY_COORDINATES:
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


def _products(entries: npt.NDArray[np.object_]) -> list[tuple[Variable, Variable]]:
    """Returns the pairs (eₐ, e_b), a ≤ b, where e = entries."""
    return [(entries[a], entries[b]) for a in range(len(entries)) for b in range(a, len(entries))]


def _tie_second_moments_across_segments(
    prog: MathematicalProgram, sets_by_segment: list[list[VertexCopy]]
) -> None:
    """Adds, for each segment s and each product eₐ e_b of the entries that s shares with s + 1,
    that the scaled second moments of eₐ e_b at the last knot point, summed over the sets of s,
    equal the scaled second moments at the first knot point summed over the sets of s + 1.

    sets_by_segment holds, per segment, sets whose variables hold the second moments of the products
    of the shared entries at the first and the last knot point. Let a second moment be cᵀw, where
    c = coefficients and w = variables. A set's scaled second moment is cᵀw̃, where w̃ is the set's
    scaled w.

    A product is tied only when every set of s holds it at the last knot point and every set of
    s + 1 at the first. Two consecutive segments are skipped when either has no sets.

    Argument. Take a plan. In each segment, one set has weight 1 and holds the lift of the plan's
    point, whose second moments are the products of the plan's entries, and every other set has
    weight 0 and point 0. So the sum over the sets of s is the product of the plan's entries at
    the last knot point of s, and the sum over the sets of s + 1 is the product at the first knot
    point of s + 1. Consecutive segments share these entries, so the two products are equal.
    """

    def scaled(copy: VertexCopy, form: _SecondMoment) -> object:
        return sum(c * copy.scaled(v) for c, v in zip(form.coefficients, form.variables))

    for sets, next_sets in zip(sets_by_segment[:-1], sets_by_segment[1:]):
        if not sets or not next_sets:
            continue
        lasts = [copy.variables.first_and_last_second_moments.last for copy in sets]
        firsts = [copy.variables.first_and_last_second_moments.first for copy in next_sets]
        for t in range(len(lasts[0])):
            if any(last[t] is None for last in lasts) or any(first[t] is None for first in firsts):
                continue
            prog.AddLinearEqualityConstraint(
                sum(scaled(copy, last[t]) for copy, last in zip(sets, lasts))
                - sum(scaled(copy, first[t]) for copy, first in zip(next_sets, firsts))
                == 0
            )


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
