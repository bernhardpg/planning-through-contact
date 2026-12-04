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
The set holds both programs and the finger-table constraint. When the finger has an arm, the set
also holds the arm's constraints. The pairs' weights and variables sum to those of the two graphs'
vertices. The pairs then hold the constraints and the costs, and a vertex set of either graph is
only the box of its variables' bounds. With a hand, the hand's pose is among the object's
variables. So every finger's pairs and the object's vertices hold the hand's pose, and the edges
make it equal at the shared instant of consecutive segments. With a parallel-jaw gripper, the
gripper's configuration is among the object's variables. So every finger's pairs and the object's
vertices hold it, and the edges make it equal at the shared instant of consecutive segments.
Finger j's pairs also hold the constraints of add_jaw_constraints for jaw j. The pairs also add
the constraints below, and each holds in every plan the graphs allow:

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

import contextlib
import dataclasses
import itertools
import logging
import time
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any, Callable, Hashable, Iterable, NamedTuple

import numpy as np
import numpy.typing as npt
import scipy.spatial
from pydrake.solvers import (
    Binding,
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
    RoundingOptions,
    RoundingSolution,
    TableContact,
    TwoLinkArm,
    VerticalPlaneProblem,
    WallContact,
    add_arm_constraints,
    add_displacement_cost,
    add_finger_positions_in_world,
    add_finger_table_constraint,
    add_finger_wall_constraint,
    add_jaw_constraints,
    add_object_pose_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    add_orientation_of_faces_in_contact,
    all_object_states,
    contact_faces,
    corners_on_table_at_pose,
    knot_point_values,
    object_next_states,
    point_in_world,
    pose_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)

_logger = logging.getLogger(__name__)


class RoundingCandidate(NamedTuple):
    """One sequence of states tried in rounding, and the outcome of rounding it.

    is_largest_flow says whether the sequence follows the largest flow in each graph, or was
    sampled from the flows. relaxed_knot_points are the first moments of the graph's relaxation on
    the sequence's vertices, without the cosines and sines of the arms' angles. restriction is the
    convex restriction to the sequence, and rounded is SNOPT from the restriction's first moments.
    The knot points list one entry per segment and knot point, ordered as knot_point_values.
    """

    is_largest_flow: bool
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    relaxed_knot_points: list[npt.NDArray[np.float64]]
    restriction: RestrictionSolution
    rounded: RoundingSolution


class PlanResult(NamedTuple):
    """The outcome of the graph's relaxation, with MOSEK's own verdict and time, and of rounding
    each candidate sequence of states.

    relaxed_cost is a lower bound on the cost of every plan through the graphs' states. Without
    pairs, the relaxation leaves out the finger-table constraints. graph_build_wall_time includes
    the solves that check which pair sets are infeasible. rounding_wall_time is the wall time in
    seconds to pick the sequences, then to solve the restriction and run SNOPT on each.
    candidates[0] follows the largest flow, unless the problem does not allow that sequence's
    contact faces. num_edges counts the edges of every graph, and num_sets the pairs and the
    contact face sets.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    rounding_wall_time: float
    candidates: list[RoundingCandidate]
    num_edges: int
    num_sets: int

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
    - the finger's positions in W of add_finger_positions_in_world, one row per knot point, or
      None when the problem's finger displacement is in B
    """

    object_variables: ObjectSegmentVariables
    finger_variables: FingerSegmentVariables
    first_and_last_second_moments: _FirstAndLastSecondMoments | None = None
    finger_positions_W: npt.NDArray[np.object_] | None = None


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
    object_state_sequence: list[ObjectState] | None = None,
    program_cache: dict | None = None,
    rounding_executor: Executor | None = None,
    build_executor: Executor | None = None,
    separate_kinematics_and_force_groups: bool = False,
    rounding_options: RoundingOptions = RoundingOptions(),
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the flows, and rounds each.

    The object's table contacts can slide if allow_sliding, and only stick otherwise. Without
    pairwise_coupling, the object's vertex sets use relaxation_method. With it, each segment also
    has a set per pair of an object state and a finger state, made with the equality coordinates
    relaxation. With contact_face_sets, which needs pairwise_coupling, each segment also has a set
    per combination of an object state and every finger's contact face, or free, holding the
    object's program, the contact fingers' programs and F = Σⱼ fⱼ, τ = Σⱼ τⱼ, where F and τ are
    the object's summed finger force and torque and fⱼ and τⱼ finger j's. Every set of the last
    segment holds the force balance at the last knot point, except the object's vertex sets
    without pairwise_coupling.

    With tie_second_moments_across_segments, which needs pairwise_coupling, the relaxation also
    requires, for every two consecutive segments and every product of two entries they share, that
    the weighted second moments of the product summed over the sets of each segment are equal, as
    _tie_second_moments_across_segments states. Every plan meets these constraints.

    With cut_paths_without_sliding_or_lifting, when _every_plan_slides_or_lifts shows that every
    plan has a segment in which the object slides or does not touch the table, the relaxation also
    requires that every path of the object's flow passes a vertex whose state slides or does not
    touch the table, as _add_cut_on_paths_without_sliding_or_lifting states. Every plan meets this
    constraint.

    If object_state_sequence is given, the object's graph has only the vertex of that state in
    each segment, so the graphs choose only the fingers' states.

    With separate_kinematics_and_force_groups, the pair programs have two moment
    matrices per pair of consecutive knot points. One holds the object's pose, x, the cosines and
    sines of the arm's angles, the hand's pose and, with finger_displacement_in_world_frame, the
    finger's positions w in W. The other holds the object's pose, x and the forces and torques.

    program_cache, if given, holds the pair and contact face programs, MOSEK's verdicts on whether
    their sets are infeasible, and the transition verdicts, keyed by the arguments they are built from.
    Calls of plan on the same problem with the same program_cache build each program once. If
    rounding_executor is given, the sequences are rounded in its worker processes. If
    build_executor is given, its processes check which pair and contact face sets are infeasible,
    as _feasible_programs states.

    The sequences are a first one of largest flow or pair weight, and up to num_sampled_paths more.
    If pairwise_coupling, paths_from_pair_weights picks them from the pairs' weights. Otherwise,
    _paths_to_round picks them from each graph's flows. A sequence is rounded only if the problem
    allows the contact faces of its fingers in every segment, as
    VerticalPlaneProblem.allows_contact_faces says. Without contact_face_sets, the relaxation does
    not hold this rule. Rounding a sequence solves the convex restriction to its states with the
    equality coordinates relaxation, which holds the finger-table constraints. Rounding then runs
    SNOPT from the restriction's first moments, with the guess and program changes of
    rounding_options.

    Raises NoAllowedSequenceError if the problem allows no sequence picked from the relaxation.
    Raises ValueError if the problem has arms or finger_displacement_in_world_frame and
    pairwise_coupling is False.
    """
    if problem.arms is not None and not pairwise_coupling:
        raise ValueError("A problem with arms needs pairwise_coupling. Set pairwise_coupling=True.")
    if problem.finger_displacement_in_world_frame and not pairwise_coupling:
        raise ValueError(
            "A problem with finger_displacement_in_world_frame needs pairwise_coupling. Set "
            "pairwise_coupling=True."
        )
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
        pose_values(initial_pose),
        initial_finger_positions,
        pose_values(target_pose),
        allow_sliding,
        relaxation_method,
        pairwise_coupling,
        contact_face_sets,
        tie_second_moments_across_segments,
        num_mosek_threads,
        object_state_sequence,
        program_cache,
        build_executor,
        separate_kinematics_and_force_groups,
    )
    _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
    if pairwise_coupling and problem.num_fingers > 1:
        _add_force_and_torque_coupling_at_last_knot_point(
            prog, [finger_pairs[-1] for finger_pairs in pairs]
        )
    if cut_paths_without_sliding_or_lifting and _every_plan_slides_or_lifts(
        problem, num_segments, pose_values(initial_pose), pose_values(target_pose)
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
    allowed_paths = [
        (i == 0, object_path, finger_paths)
        for i, (object_path, finger_paths) in enumerate(paths)
        if all(
            problem.allows_contact_faces(contact_faces(fingers))
            for fingers in _finger_states_per_segment(finger_paths)
        )
    ]
    state_sequences = [
        ([copy.state for copy in object_path], _finger_states_per_segment(finger_paths))
        for _, object_path, finger_paths in allowed_paths
    ]
    rounding_arguments = [
        (
            problem,
            object_states,
            finger_states,
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
            rounding_options,
        )
        for object_states, finger_states in state_sequences
    ]
    restrictions_and_roundings = (
        list(rounding_executor.map(_restriction_and_rounding, *zip(*rounding_arguments)))
        if rounding_executor is not None and rounding_arguments
        else [_restriction_and_rounding(*arguments) for arguments in rounding_arguments]
    )
    candidates = [
        RoundingCandidate(
            is_largest_flow,
            object_states,
            finger_states,
            _relaxed_knot_points(result, object_path, finger_paths, n),
            restriction,
            rounded,
        )
        for (is_largest_flow, object_path, finger_paths), (object_states, finger_states), (
            restriction,
            rounded,
        ) in zip(allowed_paths, state_sequences, restrictions_and_roundings)
    ]
    if not candidates:
        raise NoAllowedSequenceError(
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
        num_edges=len(object_edges) + sum(len(edges) for edges in finger_graphs),
        num_sets=sum(len(segment_pairs) for finger_pairs in pairs for segment_pairs in finger_pairs)
        + sum(len(sets) for sets in contact_face_sets_by_segment),
    )


class NoPathThroughGraphsError(ValueError):
    """Raised when no path through the object's graph has a pair with a path through every
    finger's graph, so no plan follows the graphs."""


class NoAllowedSequenceError(RuntimeError):
    """Raised when the problem allows the contact faces of no sequence of states picked from the
    relaxation, as VerticalPlaneProblem.allows_contact_faces says, so plan rounds none."""


class ObjectGraphResult(NamedTuple):
    """The outcome of the relaxation of the graph over the object's states only, with MOSEK's own
    verdict and time, and the object's sequence of states of largest flow.

    relaxed_cost is a lower bound on the cost of every plan that satisfies plan's constraints, as
    _object_graph_relaxation argues. num_vertices and num_edges count the object graph's vertices
    and edges. largest_flow_knot_points holds, per segment and knot point of
    object_state_sequence, the first moments (x, z, cos θ, sin θ, F, τ) of its vertex's set, with
    F and τ in B and 0 at a segment's last knot point.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    num_vertices: int
    num_edges: int
    object_state_sequence: list[ObjectState]
    largest_flow_knot_points: list[npt.NDArray[np.float64]]


class TriedObjectSequence(NamedTuple):
    """A sequence of object states taken from the object graph's flow by
    plan_object_states_then_fingers: the object graph's relaxed cost of the solve it was taken
    from, and plan's outcome with the object's states fixed to it, or None when plan finds no path
    through the graphs or no sequence whose contact faces the problem allows."""

    object_states: list[ObjectState]
    object_graph_cost: float
    finger_plan: PlanResult | None

    @property
    def is_fine_relaxation_infeasible(self) -> bool:
        """Whether plan's relaxation proves that no plan has these object states."""
        return self.finger_plan is None or not np.isfinite(self.finger_plan.relaxed_cost)

    @property
    def rounded_cost(self) -> float:
        """The lowest cost of plan's rounded plans, or infinity if none rounded."""
        if self.finger_plan is None:
            return np.inf
        return min(
            (c.rounded.cost for c in self.finger_plan.candidates if c.rounded.success),
            default=np.inf,
        )


class ObjectStatesThenFingersResult(NamedTuple):
    """The outcome of plan_object_states_then_fingers.

    - root is the object graph's first relaxation. Its relaxed cost is a lower bound on the cost of
      every plan.
    - best is the rounded plan of lowest cost, or None if none rounded, and best_cost its cost or
      infinity.
    - tried lists the sequences of object states in the order they were tried.
    - stop_reason is "first plan", "time after first plan", "time limit", "no new sequence" or
      "object graph infeasible".
    - num_coarse_solves counts the solves of the object graph. coarse_mosek_time is MOSEK's
      reported time summed over them, and fine_mosek_time over plan's relaxations and the
      restrictions of its rounding. coarse_wall_time and fine_wall_time are the wall times spent
      on the object graph, its build included, and on plan.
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
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    num_sampled_paths: int,
    num_mosek_threads: int,
    num_rounding_processes: int,
    seconds_after_first_plan: float,
    max_seconds: float,
    num_build_processes: int = 1,
) -> ObjectStatesThenFingersResult:
    """Takes sequences of object states from the flow of the object graph's relaxation of
    _object_graph_relaxation, and places the fingers on each with plan.

    Each step solves the object graph, takes the sequence of its largest flow when every edge's
    flow is 0 or 1, and otherwise samples one with sample_path, with the random seed 0, skipping
    sequences already tried. plan then runs with the object's states fixed to the sequence, with
    pairs, contact face sets when there are several fingers, and num_sampled_paths sampled
    sequences. The sequences tried share one program cache, so a program that several of them need
    is built once, and round in a pool of num_rounding_processes processes, each solving its
    restrictions with num_mosek_threads MOSEK threads. The best rounded plan sets the upper bound.
    If num_build_processes > 1, a pool of that many processes checks which sets of the object
    graph and of plan are infeasible, as _feasible_programs states.

    After each tried sequence, whether it rounded or not, the object graph gets the constraint
    Σₑ φₑ ≤ T, over the T + 1 edges e of the sequence's path from the source to the target. It
    holds for every plan with other object states, since such a plan leaves the path at some
    edge, and fails only for plans with exactly these states. So the constraint removes only the
    tried sequence.

    The search stops at the first rounded plan if seconds_after_first_plan is 0, and otherwise
    seconds_after_first_plan after it. It also stops after max_seconds, when the object graph
    becomes infeasible, or when 100 samples give no new sequence. The object graph's first relaxed
    cost is a lower bound on every plan's cost. The later ones are not, when a removed sequence
    has plans that rounding missed.

    Raises NoPathThroughGraphsError if no path from an initial state to a final state of the
    object's graph has, in every segment, a state whose set MOSEK does not report infeasible.
    """
    start = time.time()
    build_pool = (
        ProcessPoolExecutor(num_build_processes)
        if num_build_processes > 1
        else contextlib.nullcontext()
    )
    with build_pool as build_executor, ProcessPoolExecutor(
        num_rounding_processes
    ) as rounding_executor:
        relaxation = _object_graph_relaxation(
            problem,
            num_segments,
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            allow_sliding,
            num_mosek_threads,
            build_executor,
        )
        coarse_wall_time = relaxation.build_wall_time
        coarse_mosek_time = fine_mosek_time = fine_wall_time = 0.0
        num_coarse_solves = 0
        edges_by_vertices = {
            (_vertex_key(edge.u), _vertex_key(edge.v)): edge for edge in relaxation.object_edges
        }
        rng = np.random.default_rng(0)
        tried: list[TriedObjectSequence] = []
        best: RoundingCandidate | None = None
        best_cost = np.inf
        first_plan_time: float | None = None
        root: ObjectGraphResult | None = None
        program_cache: dict = {}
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
            sequence = _new_object_state_sequence(
                relaxation.object_edges, result, rng, [t.object_states for t in tried]
            )
            if sequence is None:
                stop_reason = "no new sequence"
                break
            fine_start = time.time()
            finger_plan = _plan_fingers(
                problem,
                sequence,
                n,
                initial_pose,
                initial_finger_positions,
                target_pose,
                allow_sliding,
                num_sampled_paths,
                num_mosek_threads,
                program_cache,
                rounding_executor,
                build_executor,
            )
            fine_wall_time += time.time() - fine_start
            if finger_plan is not None:
                fine_mosek_time += finger_plan.relaxed_mosek_time + sum(
                    c.restriction.mosek_time for c in finger_plan.candidates
                )
            sequence_tried = TriedObjectSequence(sequence, result.get_optimal_cost(), finger_plan)
            tried.append(sequence_tried)
            _logger.info(
                f"{time.time() - start:.0f}s: object L {result.get_optimal_cost():.4g}, "
                f"fine relaxation infeasible {sequence_tried.is_fine_relaxation_infeasible}, "
                f"rounded U {sequence_tried.rounded_cost:.4g} | {[s.name() for s in sequence]}"
            )
            if sequence_tried.rounded_cost < best_cost:
                assert finger_plan is not None
                best = min(
                    (c for c in finger_plan.candidates if c.rounded.success),
                    key=lambda c: c.rounded.cost,
                )
                best_cost = best.rounded.cost
                first_plan_time = first_plan_time or time.time()
            if first_plan_time is not None and (
                time.time() - first_plan_time >= seconds_after_first_plan
            ):
                stop_reason = (
                    "first plan" if seconds_after_first_plan == 0 else "time after first plan"
                )
                break
            if time.time() - start >= max_seconds:
                stop_reason = "time limit"
                break
            path = [None, *enumerate(sequence), None]
            path_edges = [edges_by_vertices[(u, v)] for u, v in zip(path[:-1], path[1:])]
            relaxation.prog.AddLinearConstraint(
                sum(edge.phi for edge in path_edges) <= len(path_edges) - 1
            )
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


def _object_next_states_by_state(
    problem: VerticalPlaneProblem, allow_sliding: bool
) -> dict[ObjectState, list[ObjectState]]:
    """Returns object_next_states of each state of all_object_states."""
    return {
        state: object_next_states(problem, state, allow_sliding)
        for state in all_object_states(problem, allow_sliding)
    }


def _vertex_key(copy: VertexCopy | None) -> tuple[int, ObjectState] | None:
    return None if copy is None else (copy.segment, copy.state)


def _new_object_state_sequence(
    object_edges: list[GraphEdge],
    result: MathematicalProgramResult,
    rng: np.random.Generator,
    tried: list[list[ObjectState]],
) -> list[ObjectState] | None:
    """Returns the sequence of the largest flow if every edge's flow is within 1e-6 of 0 or 1 and
    the sequence is not in tried. Otherwise returns the first of up to 100 sequences of
    sample_path that is not in tried, or None."""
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
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    num_mosek_threads: int,
    object_state_sequence: list[ObjectState] | None = None,
) -> ObjectGraphResult:
    """Solves the object graph's relaxation of _object_graph_relaxation, with the flow into the
    vertex of each state of object_state_sequence fixed to 1 if it is given.

    Raises ValueError if a state of object_state_sequence is not a vertex of the object graph.
    """
    relaxation = _object_graph_relaxation(
        problem,
        num_segments,
        n,
        initial_pose,
        initial_finger_positions,
        target_pose,
        allow_sliding,
        num_mosek_threads,
    )
    _fix_object_state_sequence(relaxation, object_state_sequence or [])
    return _object_graph_result(
        relaxation, MosekSolver().Solve(relaxation.prog, solver_options=relaxation.options)
    )


class _ObjectGraphRelaxation(NamedTuple):
    """The object graph's relaxation with its MOSEK options, its edges, the sets of its vertices
    per segment, and the constraints 0 ≤ Σ φₑ ≤ 1 on the flow into each vertex (s, o), over its
    incoming edges e."""

    prog: MathematicalProgram
    options: SolverOptions
    object_edges: list[GraphEdge]
    sets_by_segment: list[list[VertexCopy]]
    vertex_flow_constraints: dict[tuple[int, ObjectState], Binding]
    build_wall_time: float


def _object_graph_relaxation(
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    num_mosek_threads: int,
    build_executor: Executor | None = None,
) -> _ObjectGraphRelaxation:
    """Builds the relaxation of the object's graph alone, in which the fingers are replaced by
    their summed force F and torque τ.

    The object's graph is that of plan with pairs: its vertex sets are the boxes of the bounds,
    and each vertex (s, o) has one set of _object_set_programs_by_segment, with a weight and a
    point that sum to the flows and copies on the vertex's incoming edges. The relaxation also
    ties the second moments of the pose across segments, as _tie_second_moments_across_segments
    states, and has the cut of _add_cut_on_paths_without_sliding_or_lifting when
    _every_plan_slides_or_lifts. A vertex whose set MOSEK reports infeasible is left out, and the
    checks run in build_executor's processes if it is given.

    Raises NoPathThroughGraphsError if no path from an initial state to a final state of the
    object's graph has, in every segment, a state whose set MOSEK does not report infeasible.

    Argument for the bound. Take a plan that satisfies plan's constraints. Its object's states form
    a path of the object's graph. In each segment s, every finger is in a state of its graph's
    segment s and touches no face on the table or against the wall, so the summed wrench is in the
    set of _object_set_programs_by_segment for the vertex, and the plan's object point is feasible
    for the program of its vertex. The lift of the plan, with weight 1 on the sets of its vertices,
    is then feasible for the relaxation, and every added constraint holds for it, as the cited
    functions argue. Its flow into each vertex is 0 or 1. Its cost is the object's cost of the plan
    plus Σₖ (σ²w / J) ‖Fₖ‖², where w is the force weight, σ the force scale and J the number of
    fingers, and Σⱼ σ²w ‖fⱼₖ‖² ≥ (σ²w / J) ‖Σⱼ fⱼₖ‖² by the Cauchy–Schwarz inequality. The fingers'
    displacement costs are nonnegative. So the relaxed cost is at most the plan's cost.

    The object's graph leaves out the hand and the parallel-jaw gripper. The relaxed cost is at
    most the cost of every plan with a hand or a gripper, since their constraints only remove plans
    and their costs are nonnegative.
    """
    problem = dataclasses.replace(problem, hand=None, parallel_jaw_gripper=None)
    graph_start = time.time()
    prog = MathematicalProgram()
    initial_pose_values = pose_values(initial_pose)
    target_pose_values = pose_values(target_pose)
    object_states = all_object_states(problem, allow_sliding)
    set_programs = _object_set_programs_by_segment(
        problem,
        object_states,
        num_segments,
        n,
        _contact_faces_by_segment(problem, num_segments, n, initial_finger_positions),
        initial_pose_values,
        target_pose_values,
        build_executor,
    )
    next_states = _object_next_states_by_state(problem, allow_sliding).__getitem__
    initial_states = _object_states_holding_pose(problem, object_states, n, 0, initial_pose_values)
    final_states = _object_states_holding_pose(problem, object_states, n, n - 1, target_pose_values)

    vertices = vertices_on_paths(
        object_states,
        num_segments,
        next_states,
        initial_states,
        final_states,
        lambda segment, state: state in set_programs[segment],
    )
    if not all(vertices):
        raise NoPathThroughGraphsError(
            "No path from an initial state to a final state of the object's graph has, in every "
            "segment, a state whose set MOSEK does not report infeasible."
        )
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        object_states,
        num_segments,
        {
            state: with_only_bounding_boxes(
                *_object_segment_program(
                    problem, state, n, corners_on_table_at_last_knot_point=None
                )
            )
            for state in object_states
        },
        next_states,
        initial_states,
        final_states,
        lambda segment, state: state in vertices[segment],
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=initial_pose_values,
        final_values=target_pose_values,
    )
    sets_by_segment = [
        _add_object_sets(prog, segment, object_edges, set_programs[segment])
        for segment in range(num_segments)
    ]
    _tie_second_moments_across_segments(prog, sets_by_segment)
    if _every_plan_slides_or_lifts(problem, num_segments, initial_pose_values, target_pose_values):
        _add_cut_on_paths_without_sliding_or_lifting(prog, object_edges)
    vertex_flow_constraints = {
        (segment, state): prog.AddLinearConstraint(sum(c.flow for c in copies), 0, 1)
        for segment in range(num_segments)
        for state, copies in incoming_copies_by_state(object_edges, segment).items()
    }
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # Turns off MOSEK's presolve eliminator, which can break linear equalities, as plan does.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    return _ObjectGraphRelaxation(
        prog,
        options,
        object_edges,
        sets_by_segment,
        vertex_flow_constraints,
        time.time() - graph_start,
    )


def _fix_object_state_sequence(
    relaxation: _ObjectGraphRelaxation, object_state_sequence: list[ObjectState]
) -> None:
    """Sets the bounds of the flow into each vertex (s, object_state_sequence[s]) to [1, 1], and
    of every other vertex to [0, 1].

    Raises ValueError if a vertex (s, object_state_sequence[s]) is not in the object graph.
    """
    for binding in relaxation.vertex_flow_constraints.values():
        binding.evaluator().set_bounds(np.zeros(1), np.ones(1))
    for segment, state in enumerate(object_state_sequence):
        if (segment, state) not in relaxation.vertex_flow_constraints:
            raise ValueError(
                f"The object graph has no vertex of state {state.name()} in segment {segment}. "
                "Pass an object_state_sequence whose states are vertices of the object graph."
            )
        relaxation.vertex_flow_constraints[(segment, state)].evaluator().set_bounds(
            np.ones(1), np.ones(1)
        )


def _object_graph_result(
    relaxation: _ObjectGraphRelaxation, result: MathematicalProgramResult
) -> ObjectGraphResult:
    edges = relaxation.object_edges
    sequence = (
        [copy.state for copy in follow_largest_flow(edges, result)] if result.is_success() else []
    )
    return ObjectGraphResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=relaxation.build_wall_time,
        num_vertices=len(relaxation.vertex_flow_constraints),
        num_edges=len(edges),
        object_state_sequence=sequence,
        largest_flow_knot_points=(
            _knot_points_of_sets(result, relaxation.sets_by_segment, sequence) if sequence else []
        ),
    )


def _plan_fingers(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    num_sampled_paths: int,
    num_mosek_threads: int,
    program_cache: dict,
    rounding_executor: Executor,
    build_executor: Executor | None,
) -> PlanResult | None:
    """Returns plan's outcome with the object's states fixed to object_states, with pairs and
    contact face sets when there are several fingers. Returns None if no path through the graphs
    remains, or if the problem allows no sequence picked from plan's relaxation."""
    try:
        return plan(
            problem,
            len(object_states),
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            allow_sliding,
            RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=problem.num_fingers >= 2,
            num_sampled_paths=num_sampled_paths,
            num_mosek_threads=num_mosek_threads,
            object_state_sequence=object_states,
            program_cache=program_cache,
            rounding_executor=rounding_executor,
            build_executor=build_executor,
        )
    except (NoPathThroughGraphsError, NoAllowedSequenceError):
        return None


class _ObjectSetVariables(NamedTuple):
    """The object's variables over one segment, and the second moments of the products of the
    pose's entries at the first and the last knot point, or None when the program does not hold
    them."""

    object_variables: ObjectSegmentVariables
    first_and_last_second_moments: _FirstAndLastSecondMoments | None = None


# A wrench set {w = (F, τ) : A w ≤ b} as (A, b), or None for the set {0}.
_WrenchSet = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None


def _contact_faces_by_segment(
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_finger_positions: npt.NDArray[np.float64],
) -> list[list[list[int]]]:
    """Returns, per segment and finger, the faces of the contact states in the finger's graph in
    that segment."""

    def faces_by_segment(j: int) -> list[list[int]]:
        states, initial_states = _finger_graph_states_with_beyond_table_edge(
            problem, n, initial_finger_positions[j]
        )
        vertices = vertices_on_paths(
            states,
            num_segments,
            lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
            initial_states,
            states,
            lambda segment, state: True,
        )
        return [sorted({s.face_idx for s in segment if s.is_contact}) for segment in vertices]

    by_finger = [faces_by_segment(j) for j in range(problem.num_fingers)]
    return [[faces[segment] for faces in by_finger] for segment in range(num_segments)]


def _summed_finger_wrench_set(
    problem: VerticalPlaneProblem, faces_by_finger: list[list[int]]
) -> _WrenchSet:
    """Returns the convex hull of the summed force and torque, in B, of the fingers when finger j
    is free or touches one of faces_by_finger[j].

    Each finger's set is the hull of _finger_wrench_points over its faces, which contains 0, the
    wrench of a free finger. The summed wrench lies in the Minkowski sum of the fingers' sets,
    which is the hull of the sums of one point per finger.
    """
    sums = np.zeros((1, 3))
    for faces in faces_by_finger:
        points = _finger_wrench_points(problem, faces)
        sums = (sums[:, None, :] + points[None, :, :]).reshape(-1, 3)
        if len(sums) > 3 and np.linalg.matrix_rank(sums) == 3:
            sums = sums[scipy.spatial.ConvexHull(sums).vertices]
    if np.allclose(sums, 0):
        return None
    hull = scipy.spatial.ConvexHull(sums)
    return hull.equations[:, :3], -hull.equations[:, 3]


def _finger_wrench_points(
    problem: VerticalPlaneProblem, faces: list[int]
) -> npt.NDArray[np.float64]:
    """Returns points whose convex hull holds every force f and torque τ, in B, that one finger can
    apply in contact with one of the faces, and 0.

    In contact with face i, the contact point c lies on the face at least m from both of its ends,
    where m = contact_margin_from_face_ends: between aᵢ = cᵢ + m tᵢ and bᵢ = cᵢ₊₁ − m tᵢ, where tᵢ
    is the unit vector from cᵢ to cᵢ₊₁. The finger applies f in the friction cone of face i with
    |fᵣ| ≤ FORCE_COMPONENT_BOUND for each entry r, and τ = c × f. The forces form a polygon Cᵢ. For
    a fixed f, τ is linear in c, so it lies between its values at aᵢ and bᵢ. So the wrenches of face
    i lie in the convex hull of (g, aᵢ × g) and (g, bᵢ × g) over the vertices g of Cᵢ. The points
    are these over the faces, and 0.
    """
    margin = problem.contact_margin_from_face_ends
    points = [np.zeros(3)]
    for i in faces:
        start, end, normal = problem.face(i)
        tangent = (end - start) / np.linalg.norm(end - start)
        ends = (start + margin * tangent, end - margin * tangent)
        for g in _friction_cone_polygon_vertices(problem, normal):
            points += [np.array([*g, c[0] * g[1] - c[1] * g[0]]) for c in ends]
    return np.array(points)


def _friction_cone_polygon_vertices(
    problem: VerticalPlaneProblem, normal: npt.NDArray[np.float64]
) -> list[npt.NDArray[np.float64]]:
    """Returns the vertices of the polygon of forces f = −c_n n + c_t t with |c_t| ≤ μ c_n, where n
    is the face's outward normal, t its tangent and μ the finger's friction coefficient, and
    |fᵣ| ≤ FORCE_COMPONENT_BOUND for each entry r.

    They are the points where two of the polygon's boundary lines meet and every constraint holds.
    """
    tangent = np.array([-normal[1], normal[0]])
    mu = problem.finger_object_friction_coeff
    # The constraints aᵀf ≤ β as pairs (a, β).
    halfspaces = [(tangent + mu * normal, 0.0), (-tangent + mu * normal, 0.0)] + [
        (sign * np.eye(2)[r], FORCE_COMPONENT_BOUND) for r in range(2) for sign in (1.0, -1.0)
    ]
    vertices = []
    for (a, alpha), (b, beta) in itertools.combinations(halfspaces, 2):
        matrix = np.array([a, b])
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        f = np.linalg.solve(matrix, [alpha, beta])
        if all(c @ f <= gamma + 1e-9 for c, gamma in halfspaces):
            vertices.append(f)
    return vertices


def _object_set_programs_by_segment(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    num_segments: int,
    n: int,
    contact_faces_by_segment: list[list[list[int]]],
    initial_pose_values: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    executor: Executor | None = None,
) -> list[dict[ObjectState, StateProgram]]:
    """Returns, per segment, the program of _object_set_program of each object state whose set
    MOSEK does not report infeasible.

    If executor is given, its processes check the sets, as _feasible_programs states.

    - The wrench set of state o in segment s is _summed_finger_wrench_set over each finger's faces
      of contact_faces_by_segment[s], without the faces that lie on the table or against the wall
      in o. A finger touches no such face, since the finger-table and finger-wall constraints
      keep it out of the table and the wall.
    - In the first segment, initial_pose_values fixes the pose at the first knot point.
    - In the last segment, target_pose_values fixes the pose at the last knot point.
    - When the linear equalities of every program of a segment fix the pose at the last knot point
      to one value, the next segment's programs fix it at their first knot point to that value.

    Segments with the same fixed values and contact faces share one dict.
    """
    wrench_sets: dict[tuple, _WrenchSet] = {}

    def wrench_set(faces_by_finger: list[list[int]], state: ObjectState) -> _WrenchSet:
        excluded = _faces_on_table_or_wall(state)
        reachable = tuple(tuple(f for f in faces if f not in excluded) for faces in faces_by_finger)
        if reachable not in wrench_sets:
            wrench_sets[reachable] = _summed_finger_wrench_set(problem, [list(f) for f in reachable])
        return wrench_sets[reachable]

    first_pose = initial_pose_values
    cache: dict[tuple, dict[ObjectState, StateProgram]] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = target_pose_values if segment == num_segments - 1 else None
        faces_by_finger = contact_faces_by_segment[segment]
        key = _round_values((first_pose, last_pose)) + (
            tuple(tuple(faces) for faces in faces_by_finger),
        )
        if key not in cache:
            arguments = [
                (problem, state, n, wrench_set(faces_by_finger, state), first_pose, last_pose)
                for state in object_states
            ]
            programs = _feasible_programs(
                _object_set_program, {a[1]: a for a in arguments}, None, executor
            )
            cache[key] = {state: p for state, p in programs.items() if p is not None}
        by_segment.append(cache[key])
        first_pose = _value_fixed_in_all(
            cache[key].values(), lambda variables: variables.object_variables.poses[-1]
        )
    return by_segment


def _object_set_program(
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    wrench_set: _WrenchSet,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the object's program of the state over a
    segment, with the fingers' summed wrench in wrench_set, with its costs removed and returned.

    Forces act at the first n − 1 knot points, and also at the last when last_pose is given. The
    program is _object_segment_program with, at each knot point k with forces,

    - A (Fₖ, τₖ) ≤ b, where (A, b) = wrench_set, or Fₖ = 0 and τₖ = 0 if wrench_set is None,
    - the cost (σ²w / J) ‖Fₖ‖², where w is the force weight, σ the force scale and J the number
      of fingers,

    and add_orientation_of_faces_in_contact for the state at every knot point. first_pose and
    last_pose, if given, fix the pose at the first and the last knot point. The variables hold the second moments of the products of the pose's
    entries at the first and the last knot point. At the last knot point, table forces act at the
    corners that corners_on_table_at_pose gives for last_pose.
    """
    prog, obj = _object_segment_program(
        problem, state, n, _corners_on_table_at_last_knot_point(problem, last_pose)
    )
    for k in obj.knot_points_with_forces:
        wrench = np.array([*obj.finger_forces[k], obj.finger_torques[k]])
        if wrench_set is None:
            prog.AddLinearEqualityConstraint(np.eye(3), np.zeros(3), wrench)
        else:
            A, b = wrench_set
            prog.AddLinearConstraint(A, np.full(len(b), -np.inf), b, wrench)
        F = obj.finger_forces[k]
        prog.AddQuadraticCost(
            problem.force_weight * problem.force_scale**2 / problem.num_fingers * (F @ F),
            is_convex=True,
        )
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    add_orientation_of_faces_in_contact(prog, problem, state, obj.poses)
    return _relaxed_state_program(
        prog,
        _ObjectSetVariables(obj),
        _consecutive_knot_point_variables(lambda k: _object_entries(obj, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
        [obj.poses[0], obj.poses[-1]],
    )


def _add_object_sets(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    set_programs: dict[ObjectState, StateProgram],
) -> list[VertexCopy]:
    """Adds, for each object vertex of the segment, a weight and a point in the weight times its
    set of set_programs, with its costs, that sum to the flows and the copies on the vertex's
    incoming edges, and returns them."""
    sets = []
    for state, copies in incoming_copies_by_state(object_edges, segment).items():
        object_set = add_pair(prog, segment, state, set_programs[state])
        add_sum_equalities(
            prog,
            [object_set],
            lambda copy: _object_entries(copy.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
        sets.append(object_set)
    return sets


def _knot_points_of_sets(
    result: MathematicalProgramResult,
    sets_by_segment: list[list[VertexCopy]],
    object_states: list[ObjectState],
) -> list[npt.NDArray[np.float64]]:
    """Returns, per segment and knot point, the first moments (x, z, cos θ, sin θ, F, τ) of the set
    of the segment's vertex with the state of object_states."""
    knot_points = []
    for segment, sets in enumerate(sets_by_segment):
        (object_set,) = [c for c in sets if c.state == object_states[segment]]
        obj = object_set.variables.object_variables
        for k in range(len(obj.poses)):
            entries = [*obj.poses[k], *obj.finger_forces[k], obj.finger_torques[k]]
            knot_points.append(np.array([object_set.unscaled_value(result, e) for e in entries]))
    return knot_points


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
    object_state_sequence: list[ObjectState] | None,
    program_cache: dict | None,
    build_executor: Executor | None = None,
    separate_kinematics_and_force_groups: bool = False,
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
    of their shared entries at the first and the last knot point. If object_state_sequence is given,
    the object's graph has only the vertex of that state in each segment. If build_executor is
    given, its processes check the sets of the pairs and the contact face sets, as
    _feasible_programs states. With separate_kinematics_and_force_groups, the pair programs have
    two moment matrices per pair of consecutive knot points. One holds the object's pose, x, the
    cosines and sines of the arm's angles, the hand's pose and, with
    finger_displacement_in_world_frame, the finger's positions w in W. The other holds the object's
    pose, x and the forces and torques.

    Returns:

    - the object's edges
    - each finger's edges
    - each finger's pairs per segment, which are empty lists without pairs
    - the contact face sets per segment, an empty list without them
    """
    object_states = all_object_states(problem, allow_sliding)
    if object_state_sequence is not None:
        object_states = [state for state in object_states if state in object_state_sequence]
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

    object_next_states_by_state = _object_next_states_by_state(problem, allow_sliding)

    def object_vertices_on_paths(is_vertex: Callable[[int, ObjectState], bool]) -> list[list]:
        return vertices_on_paths(
            object_states,
            num_segments,
            object_next_states_by_state.__getitem__,
            object_initial_states,
            object_final_states,
            lambda segment, state: is_vertex(segment, state)
            and (object_state_sequence is None or state == object_state_sequence[segment]),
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
        programs_by_arguments: dict[tuple, StateProgram | None] = (
            {} if program_cache is None else program_cache.setdefault("pair programs", {})
        )
        pair_programs = [
            _pair_programs_by_segment(
                problem,
                object_states,
                finger_states[j][0],
                _arm_of_finger(problem, j),
                _jaw_of_finger(problem, j),
                num_segments,
                n,
                with_object_cost=j == 0 and not contact_face_sets,
                all_fingers_free=all_fingers_free,
                initial_values=(
                    initial_pose_values,
                    initial_finger_positions[j],
                    _initial_hand_pose_values(problem),
                ),
                final_pose_values=target_pose_values,
                with_first_and_last_second_moments=with_first_and_last_second_moments,
                programs_by_arguments=programs_by_arguments,
                executor=build_executor,
                separate_kinematics_and_force_groups=separate_kinematics_and_force_groups,
            )
            for j in range(problem.num_fingers)
        ]
        object_vertices, finger_vertices = vertices_with_pairs(
            object_vertices_on_paths, finger_vertices_on_paths, pair_programs
        )
        if not all(object_vertices):
            raise NoPathThroughGraphsError(
                "No path through the object's graph has a pair with a path through every "
                "finger's graph."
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
                _initial_hand_pose_values(problem),
                target_pose_values,
                with_first_and_last_second_moments,
                program_cache,
                build_executor,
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
                with_only_bounding_boxes(
                    *_object_segment_program(
                        problem, state, n, corners_on_table_at_last_knot_point=None
                    )
                )
                if pairwise_coupling
                else _object_state_program(problem, state, n, relaxation_method)
            )
            for state in object_states
        },
        lambda state: object_next_states(problem, state, allow_sliding),
        object_initial_states,
        object_final_states,
        lambda segment, state: state in object_vertices[segment],
        lambda variables: (
            np.concatenate(
                [
                    variables.poses[0],
                    variables.hand_poses[0],
                    variables.gripper_configurations[0],
                ]
            ),
            np.concatenate(
                [
                    variables.poses[-1],
                    variables.hand_poses[-1],
                    variables.gripper_configurations[-1],
                ]
            ),
        ),
        initial_values=np.concatenate(
            [initial_pose_values]
            + ([] if problem.hand is None else [pose_values(problem.hand.initial_pose)])
        ),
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
    transition_verdicts: dict[tuple, bool] = (
        {} if program_cache is None else program_cache.setdefault("transition_verdicts", {})
    )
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
                        _arm_of_finger(problem, j),
                        _jaw_of_finger(problem, j),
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


def _add_force_and_torque_coupling_at_last_knot_point(
    prog: MathematicalProgram,
    last_segment_pairs: list[dict[tuple[ObjectState, FingerState], VertexCopy]],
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
    finger_torque = summed(all_pairs, lambda p: p.variables.finger_variables.taus[-1])
    finger_force = [
        summed(all_pairs, lambda p: p.variables.finger_variables.fs[-1][row]) for row in range(2)
    ]
    for pairs in last_segment_pairs:
        segment_pairs = list(pairs.values())
        for row in range(2):
            object_force = summed(
                segment_pairs, lambda p: p.variables.object_variables.finger_forces[-1][row]
            )
            prog.AddLinearEqualityConstraint(object_force - finger_force[row] == 0)
        object_torque = summed(
            segment_pairs, lambda p: p.variables.object_variables.finger_torques[-1]
        )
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


def _restriction_and_rounding(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    num_mosek_threads: int,
    rounding_options: RoundingOptions,
) -> tuple[RestrictionSolution, RoundingSolution]:
    """Solves the restriction to the states, then SNOPT from its first moments with
    rounding_options."""
    restriction = solve_state_sequence_restriction(
        problem,
        object_states,
        finger_states,
        n,
        pose_values(initial_pose),
        initial_finger_positions,
        pose_values(target_pose),
        RelaxationMethod.EQUALITY_COORDINATES,
        num_mosek_threads,
    )
    rounded = solve_state_sequence_with_snopt(
        problem,
        object_states,
        finger_states,
        n,
        pose_values(initial_pose),
        initial_finger_positions,
        pose_values(target_pose),
        restriction.knot_points,
        rounding_options=rounding_options,
    )
    return restriction, rounded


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
    of _object_segment_program, made with relaxation_method, with the costs removed and returned.
    Forces act at the first n − 1 knot points."""
    prog, variables = _object_segment_program(
        problem, state, n, corners_on_table_at_last_knot_point=None
    )
    return _relaxed_state_program(
        prog,
        variables,
        _consecutive_knot_point_variables(lambda k: _object_entries(variables, k), n),
        relaxation_method,
    )


def _object_segment_program(
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    corners_on_table_at_last_knot_point: list[int] | None,
) -> tuple[MathematicalProgram, ObjectSegmentVariables]:
    """Returns the object's program of the state over a segment, with the bounds on F and τ of
    _add_finger_force_and_torque_bounds, and the program's variables. Forces act at the first
    n − 1 knot points, and also at the last if corners_on_table_at_last_knot_point is given, with
    table forces at those corners."""
    prog = MathematicalProgram()
    variables = add_object_segment_variables(
        prog, problem, state, n, corners_on_table_at_last_knot_point
    )
    add_object_segment_constraints(prog, problem, state, variables)
    _add_finger_force_and_torque_bounds(prog, problem, variables)
    return prog, variables


# TODO: share this function with spatial_manipulation_time_expanded, which has the same one for its
# problem type.
def _corners_on_table_at_last_knot_point(
    problem: VerticalPlaneProblem, last_pose: npt.NDArray[np.float64] | None
) -> list[int] | None:
    """Returns corners_on_table_at_pose at last_pose, or None if last_pose is not given."""
    return None if last_pose is None else corners_on_table_at_pose(problem, last_pose)


def _add_finger_force_and_torque_bounds(
    prog: MathematicalProgram, problem: VerticalPlaneProblem, variables: ObjectSegmentVariables
) -> None:
    """Adds |Fᵣ| ≤ F̄ for each entry r of F and |τ| ≤ 2 w F̄ at the knot points of
    variables.knot_points_with_forces, where
    F̄ = num_fingers · FORCE_COMPONENT_BOUND and w is the workspace's half width."""
    force_bound = problem.num_fingers * FORCE_COMPONENT_BOUND
    torque_bound = 2 * problem.workspace_half_width * force_bound
    for k in variables.knot_points_with_forces:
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
        prog, variables = _object_segment_program(
            problem, state, n, corners_on_table_at_last_knot_point=None
        )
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
        with_forces_at_last_knot_point=False,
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


def _arm_of_finger(problem: VerticalPlaneProblem, j: int) -> TwoLinkArm | None:
    """Returns finger j's arm, or None when the problem has no arms."""
    return None if problem.arms is None else problem.arms[j]


def _jaw_of_finger(problem: VerticalPlaneProblem, j: int) -> int | None:
    """Returns the parallel-jaw gripper's jaw whose tip is finger j, which is jaw j, or None when
    the problem has no parallel-jaw gripper."""
    return None if problem.parallel_jaw_gripper is None else j


def _pair_programs_by_segment(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    finger_states: list[FingerState],
    arm: TwoLinkArm | None,
    jaw: int | None,
    num_segments: int,
    n: int,
    with_object_cost: bool,
    all_fingers_free: list[bool],
    initial_values: tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64] | None
    ],
    final_pose_values: npt.NDArray[np.float64],
    with_first_and_last_second_moments: bool,
    programs_by_arguments: dict[tuple, StateProgram | None],
    executor: Executor | None = None,
    separate_kinematics_and_force_groups: bool = False,
) -> list[dict[tuple[ObjectState, FingerState], StateProgram]]:
    """Returns, per segment, the program of each pair of an object state and a finger state that
    can occur together, as _pair_programs builds them with arm, which is None when the finger has
    no arm, and jaw, the parallel-jaw gripper's jaw whose tip the finger is, or None without a
    gripper. With with_first_and_last_second_moments, the programs hold the second moments of the
    products of the entries of the pose, the finger's position, the hand's pose and the gripper's
    configuration at the first and the last knot point.
    programs_by_arguments holds the programs built so far, and executor checks the sets, as in
    _pair_programs. With separate_kinematics_and_force_groups, the pair programs have two moment
    matrices per pair of consecutive knot points. One holds the object's pose, x, the cosines and
    sines of the arm's angles, the hand's pose and, with finger_displacement_in_world_frame, the
    finger's positions w in W. The other holds the object's pose, x and the forces and torques.

    - In the first segment, initial_values fixes the object's pose, the finger's position and the
      hand's pose at the first knot point. Without a hand, the third entry of initial_values is
      None.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of a segment fix the object's pose, or the
      finger's position, at the last knot point to one value, the next segment's pair programs
      fix it at their first knot point to that value.
    - In a segment where all_fingers_free is true, the pair programs fix F = 0 and τ = 0.

    Segments with the same fixed values and the same entry of all_fingers_free share one dict.
    """
    first_pose, first_finger_position, initial_hand_pose = initial_values
    cache: dict[tuple, dict[tuple[ObjectState, FingerState], StateProgram]] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose_values if segment == num_segments - 1 else None
        first_hand_pose = initial_hand_pose if segment == 0 else None
        key = _round_values((first_pose, first_finger_position, last_pose, first_hand_pose)) + (
            all_fingers_free[segment],
        )
        if key not in cache:
            cache[key] = _pair_programs(
                problem,
                object_states,
                finger_states,
                arm,
                jaw,
                n,
                with_object_cost,
                all_fingers_free[segment],
                first_pose,
                first_finger_position,
                last_pose,
                first_hand_pose,
                with_first_and_last_second_moments,
                programs_by_arguments,
                executor,
                separate_kinematics_and_force_groups,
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


def _feasible_programs(
    build: Callable[..., StateProgram],
    arguments_by_key: dict[Hashable, tuple],
    program_cache: dict | None,
    executor: Executor | None,
) -> dict[Hashable, StateProgram | None]:
    """Returns, per key, build(*arguments) for the key's arguments, or None if MOSEK with 1
    thread reports its set infeasible. With program_cache, each outcome is stored under its key,
    and a stored outcome is returned without building.

    If executor is given, its processes check the sets, each building its program again since
    Drake's programs cannot be pickled, and this process builds only the programs whose sets
    pass. build must then be a module-level function.
    """
    outcomes = {} if program_cache is None else program_cache
    missing = [key for key in arguments_by_key if key not in outcomes]
    if executor is None:
        for key in missing:
            program = build(*arguments_by_key[key])
            outcomes[key] = (
                None if is_infeasible(program.convex_program, _one_thread_options()) else program
            )
    elif missing:
        is_feasible = executor.map(
            _is_feasible,
            itertools.repeat(build),
            *zip(*[arguments_by_key[key] for key in missing]),
            chunksize=4,
        )
        for key, feasible in zip(missing, is_feasible):
            outcomes[key] = build(*arguments_by_key[key]) if feasible else None
    return {key: outcomes[key] for key in arguments_by_key}


def _is_feasible(build: Callable[..., StateProgram], *arguments: object) -> bool:
    """Returns whether MOSEK, with 1 thread, does not report the set of build(*arguments)
    infeasible."""
    return not is_infeasible(build(*arguments).convex_program, _one_thread_options())


def _one_thread_options() -> SolverOptions:
    """Returns solver options that run MOSEK with 1 thread."""
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)
    return options


def _value_fixed_in_all(
    state_programs: Iterable[StateProgram],
    entries_of: Callable[[_PairVariables | _ObjectSetVariables], npt.NDArray[np.object_]],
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
    arm: TwoLinkArm | None,
    jaw: int | None,
    n: int,
    with_object_cost: bool,
    fingers_free: bool,
    first_pose: npt.NDArray[np.float64] | None,
    first_finger_position: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    first_hand_pose: npt.NDArray[np.float64] | None,
    with_first_and_last_second_moments: bool,
    programs_by_arguments: dict[tuple, StateProgram | None],
    executor: Executor | None = None,
    separate_kinematics_and_force_groups: bool = False,
) -> dict[tuple[ObjectState, FingerState], StateProgram]:
    """Returns the program of each pair of an object state and a finger state that can occur
    together in a segment, as _pair_program builds it with arm, which is None when the finger has
    no arm, and jaw, which is None without a parallel-jaw gripper.

    A pair cannot occur when the object is flat on face i and the finger is on or beyond face i,
    where the table is, when face i is against the wall and the finger is on or beyond face i,
    where the wall is, or when MOSEK reports the pair's set infeasible.

    programs_by_arguments maps the arguments of a call of _pair_program, with the poses and the
    finger position rounded to 9 decimals, to the program that call returns, or to None when MOSEK
    reports the program's set infeasible. _pair_programs reuses the programs found there and adds
    each program it builds. All calls that share programs_by_arguments must pass the same problem.
    If executor is given, its processes check the sets, as _feasible_programs states.
    """
    fixed_values = _round_values((first_pose, first_finger_position, last_pose, first_hand_pose))

    arguments_by_key = {
        (
            o,
            f,
            arm,
            jaw,
            n,
            with_object_cost,
            fingers_free,
            fixed_values,
            with_first_and_last_second_moments,
            separate_kinematics_and_force_groups,
        ): (
            problem,
            o,
            f,
            arm,
            jaw,
            n,
            with_object_cost,
            fingers_free,
            first_pose,
            first_finger_position,
            last_pose,
            first_hand_pose,
            None,
            with_first_and_last_second_moments,
            separate_kinematics_and_force_groups,
        )
        for o in object_states
        for f in finger_states
        if f.face_idx not in _faces_on_table_or_wall(o)
    }
    programs = _feasible_programs(
        _pair_program, arguments_by_key, programs_by_arguments, executor
    )
    return {(o, f): program for (o, f, *_), program in programs.items() if program is not None}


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
    arm: TwoLinkArm | None,
    jaw: int | None,
    n: int,
    with_object_cost: bool,
    fingers_free: bool,
    first_pose: npt.NDArray[np.float64] | None,
    first_finger_position: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    first_hand_pose: npt.NDArray[np.float64] | None = None,
    previous_object_state: ObjectState | None = None,
    with_first_and_last_second_moments: bool = False,
    separate_kinematics_and_force_groups: bool = False,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the joint program of an object state and a
    finger state over a segment, with its costs removed and returned.

    The joint program holds the object's and the finger's constraints, and the finger-table
    constraint between the object's pose and the finger's position x, and, with a wall, the
    finger-wall constraint. If arm is given, it holds at every knot point the arm's constraints,
    which put the arm's tip at the finger's center, keep the elbow at or above the table, and keep
    the arm's joint angles in their ranges. With a hand, the arm's base is fixed to the
    hand, whose pose is among the object's variables. If jaw is given, it holds at every knot point
    the constraints of add_jaw_constraints, which put the finger at the tip of that jaw of the
    parallel-jaw gripper and, when the finger is in contact, the face on the jaw's inner side. The
    gripper's configuration is among the object's variables. Let f and τ_f be the finger's force
    and torque.

    - With one finger, F = f and τ = τ_f.
    - With several fingers, F and τ have the bounds of _add_finger_force_and_torque_bounds.
    - If fingers_free, F = 0 and τ = 0.
    - If given, first_pose fixes the object's pose, first_finger_position fixes x and
      first_hand_pose fixes the hand's pose at the first knot point, and last_pose fixes the
      object's pose at the last knot point.
    - If given, the object's pose at the first knot point also meets the constraints of
      add_object_pose_constraints and add_orientation_of_faces_in_contact for
      previous_object_state.
    - Every pose meets add_orientation_of_faces_in_contact for the object state.
    - Forces act at the first n − 1 knot points, and also at the last when last_pose is given,
      with table forces at the corners that corners_on_table_at_pose gives for last_pose.

    Its costs are the finger's, and the object's if with_object_cost. With
    with_first_and_last_second_moments, its variables hold the second moments of the products of the
    entries of the pose, x, the hand's pose and the gripper's configuration at the first and the
    last knot point.

    The relaxation has, per pair of consecutive knot points k and k + 1, one moment matrix over the
    entries of both knot points. With separate_kinematics_and_force_groups, it has two instead, each
    over these entries of both knot points:

    - the object's pose, x, the cosines and sines of the arm's angles, the hand's pose, the
      gripper's configuration and, with finger_displacement_in_world_frame, the finger's
      positions w in W
    - the object's pose, x, and the forces and torques of the object and the finger

    Every product of two variables in a constraint or a cost term is an entry of one of these two
    moment matrices. They share the second moment of every product of two entries of the object's
    pose and x.

    NOTE: The equality coordinates relaxation eliminates the coordinates that the linear
    equalities fix, so its moment matrices can be positive definite.
    """
    with_forces_at_last_knot_point = last_pose is not None
    pair_prog = MathematicalProgram()
    obj = add_object_segment_variables(
        pair_prog,
        problem,
        object_state,
        n,
        _corners_on_table_at_last_knot_point(problem, last_pose),
    )
    add_object_segment_constraints(pair_prog, problem, object_state, obj)
    if not with_object_cost:
        for cost in pair_prog.GetAllCosts():
            pair_prog.RemoveCost(cost)
    finger = add_finger_segment_constraints(
        pair_prog,
        problem,
        finger_state,
        n,
        with_forces_at_last_knot_point=with_forces_at_last_knot_point,
        contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
    )
    for pose, x in zip(obj.poses, finger.xs):
        add_finger_table_constraint(pair_prog, problem, pose, x, finger_state.beyond_table_edge)
        if problem.wall is not None:
            add_finger_wall_constraint(pair_prog, problem.wall, problem.finger_radius, pose, x)
    finger_positions_W = None
    if problem.finger_displacement_in_world_frame:
        _remove_costs_of_finger_positions(pair_prog, finger)
        finger_positions_W = add_finger_positions_in_world(pair_prog, problem, obj.poses, finger.xs)
        add_displacement_cost(pair_prog, problem.finger_displacement_weight, finger_positions_W)
    finger_W = (
        list(finger_positions_W)
        if finger_positions_W is not None
        else [point_in_world(pose, x) for pose, x in zip(obj.poses, finger.xs)]
    )
    arm_cos_sin = [
        (
            []
            if arm is None
            else list(add_arm_constraints(pair_prog, arm, finger_W[k], obj.hand_pose(k)))
        )
        for k in range(n)
    ]
    positions_W = [[] if finger_positions_W is None else list(w) for w in finger_W]
    if jaw is not None:
        for k in range(n):
            configuration = obj.gripper_configuration(k)
            if configuration is None:
                raise ValueError("A finger with a jaw needs a problem with a parallel-jaw gripper.")
            add_jaw_constraints(
                pair_prog, problem, jaw, finger_state, obj.poses[k], finger_W[k], configuration
            )
    if problem.num_fingers == 1:
        for k in obj.knot_points_with_forces:
            for row in range(2):
                pair_prog.AddLinearEqualityConstraint(
                    obj.finger_forces[k][row] - finger.fs[k][row] == 0
                )
            pair_prog.AddConstraint(obj.finger_torques[k] - finger.taus[k] == 0)
    else:
        _add_finger_force_and_torque_bounds(pair_prog, problem, obj)
    if fingers_free:
        for k in obj.knot_points_with_forces:
            pair_prog.AddLinearEqualityConstraint(np.eye(2), np.zeros(2), obj.finger_forces[k])
            pair_prog.AddLinearEqualityConstraint(np.eye(1), np.zeros(1), [obj.finger_torques[k]])
    if first_pose is not None:
        pair_prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if first_finger_position is not None:
        pair_prog.AddLinearEqualityConstraint(np.eye(2), first_finger_position, finger.xs[0])
    if last_pose is not None:
        pair_prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    if first_hand_pose is not None:
        for entry, value in zip(obj.hand_poses[0], first_hand_pose):
            pair_prog.AddLinearEqualityConstraint(entry == value)
    if previous_object_state is not None:
        add_object_pose_constraints(pair_prog, problem, previous_object_state, obj.poses[0])
        add_orientation_of_faces_in_contact(
            pair_prog, problem, previous_object_state, obj.poses[:1]
        )
    add_orientation_of_faces_in_contact(pair_prog, problem, object_state, obj.poses)
    if separate_kinematics_and_force_groups:
        variable_groups = _consecutive_knot_point_variables(
            lambda k: [
                *obj.poses[k],
                *finger.xs[k],
                *arm_cos_sin[k],
                *obj.hand_poses[k],
                *obj.gripper_configurations[k],
                *positions_W[k],
            ],
            n,
        ) + _consecutive_knot_point_variables(
            lambda k: [
                *obj.poses[k],
                *finger.xs[k],
                *obj.table_forces[k].flatten(),
                *obj.edge_forces[k],
                *obj.wall_forces[k].flatten(),
                *obj.finger_forces[k],
                obj.finger_torques[k],
                *finger.fs[k],
                finger.taus[k],
            ],
            n,
        )
    else:
        variable_groups = _consecutive_knot_point_variables(
            lambda k: _object_entries(obj, k)
            + _finger_entries(finger, k)
            + arm_cos_sin[k]
            + positions_W[k],
            n,
        )
    return _relaxed_state_program(
        pair_prog,
        _PairVariables(obj, finger, finger_positions_W=finger_positions_W),
        variable_groups,
        RelaxationMethod.EQUALITY_COORDINATES,
        (
            [
                np.concatenate(
                    [obj.poses[k], finger.xs[k], obj.hand_poses[k], obj.gripper_configurations[k]]
                )
                for k in (0, n - 1)
            ]
            if with_first_and_last_second_moments
            else None
        ),
    )


def _remove_costs_of_finger_positions(
    prog: MathematicalProgram, finger: FingerSegmentVariables
) -> None:
    """Removes from prog every cost whose variables are all entries of the finger's positions x."""
    positions = [x for x in np.asarray(finger.xs).flatten() if isinstance(x, Variable)]
    for cost in _costs_of_variables(prog.GetAllCosts(), np.array(positions)):
        prog.RemoveCost(cost)


def _costs_of_variables(
    costs: list[Binding], variables: npt.NDArray[np.object_]
) -> list[Binding]:
    """Returns the costs whose variables are all entries of variables."""
    included = Variables(variables)
    return [cost for cost in costs if all(included.include(v) for v in cost.variables())]


def _without_costs_of_contact_fingers(
    pair_programs: list[list[dict[tuple[ObjectState, FingerState], StateProgram]]],
) -> list[list[dict[tuple[ObjectState, FingerState], StateProgram]]]:
    """Returns pair_programs with the costs removed from every pair whose finger is in contact,
    except the costs of the finger's displacement in W, whose variables are all positions in W.

    Segments that share one dict of pair programs share one dict in the result.
    """
    without_costs: dict[int, dict[tuple[ObjectState, FingerState], StateProgram]] = {}
    for finger_pair_programs in pair_programs:
        for programs in finger_pair_programs:
            without_costs.setdefault(
                id(programs),
                {
                    (o, f): (
                        program._replace(costs=_costs_of_positions_in_world(program))
                        if f.is_contact
                        else program
                    )
                    for (o, f), program in programs.items()
                },
            )
    return [
        [without_costs[id(programs)] for programs in finger_pair_programs]
        for finger_pair_programs in pair_programs
    ]


def _costs_of_positions_in_world(program: StateProgram) -> list[Binding]:
    """Returns the costs of program whose variables are all the finger's positions in W, or [] when
    program.variables.finger_positions_W is None."""
    positions_W = program.variables.finger_positions_W
    if positions_W is None:
        return []
    return _costs_of_variables(program.costs, positions_W.flatten())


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
    initial_hand_pose_values: npt.NDArray[np.float64] | None,
    final_pose_values: npt.NDArray[np.float64],
    with_first_and_last_second_moments: bool,
    program_cache: dict | None,
    executor: Executor | None = None,
) -> list[dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram]]:
    """Returns, per segment, the program of _contact_face_program of each combination (o, c) of an
    object state o and contact faces c = (c₀, …, c_{J−1}), where cⱼ is the face finger j touches or
    None when it is free, and J is the number of fingers.

    A combination is kept only if, for every finger j, some pair (o, σ) of pair_programs has a
    state σ with contact face cⱼ, MOSEK does not report its set infeasible, and the problem allows
    the contact faces c, as VerticalPlaneProblem.allows_contact_faces says.

    - In the first segment, initial_pose_values fixes the object's pose and
      initial_hand_pose_values, if given, the hand's pose at the first knot point.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of finger 0 in a segment fix the object's
      pose at the last knot point to one value, the next segment's programs fix it at their first
      knot point to that value.

    With with_first_and_last_second_moments, the programs hold the second moments of the products
    of the entries of the pose, the hand's pose and the gripper's configuration at the first and
    the last knot point.

    Segments with the same fixed values and the same pair programs share one dict. If executor is
    given, its processes check the sets, as _feasible_programs states.
    """
    first_pose: npt.NDArray[np.float64] | None = initial_pose_values
    cache: dict[tuple, dict[tuple[ObjectState, tuple[int | None, ...]], StateProgram]] = {}
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose_values if segment == num_segments - 1 else None
        first_hand_pose = initial_hand_pose_values if segment == 0 else None
        segment_pairs = [finger_pair_programs[segment] for finger_pair_programs in pair_programs]
        key = _round_values((first_pose, last_pose, first_hand_pose)) + tuple(
            id(pairs) for pairs in segment_pairs
        )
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
            values_key = _round_values((first_pose, last_pose, first_hand_pose))
            arguments_by_key = {
                ("contact faces", o, faces, n, values_key, with_first_and_last_second_moments): (
                    problem,
                    o,
                    faces,
                    n,
                    first_pose,
                    last_pose,
                    first_hand_pose,
                    with_first_and_last_second_moments,
                )
                for o, faces in combinations
            }
            programs = _feasible_programs(
                _contact_face_program, arguments_by_key, program_cache, executor
            )
            cache[key] = {
                (o, faces): program
                for (_, o, faces, *_), program in programs.items()
                if program is not None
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
    first_hand_pose: npt.NDArray[np.float64] | None,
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
    - at each knot point with forces, F = Σⱼ fⱼ and τ = Σⱼ τⱼ over the fingers in contact
    - first_pose and last_pose, if given, fixing the object's pose at the first and the last knot
      point, and first_hand_pose, if given, fixing the hand's pose at the first knot point
    - the orientation of add_orientation_of_faces_in_contact at every knot point

    Forces act at the first n − 1 knot points, and also at the last when last_pose is given, with
    table forces at the corners that corners_on_table_at_pose gives for last_pose.

    It does not hold the finger-table constraints. The relaxation has one moment matrix per pair of
    consecutive knot points, over the object's entries and those of every finger in contact. With
    with_first_and_last_second_moments, its variables hold the second moments of the products of the
    entries of the pose, the hand's pose and the gripper's configuration at the first and the last
    knot point.

    Argument. Take a plan with object state o and finger states σⱼ in the segment, and let cⱼ be the
    contact face of σⱼ. The plan meets the object's constraints and each contact finger's
    constraints. The coupling of the graphs gives F = Σⱼ fⱼ and τ = Σⱼ τⱼ over all fingers, and a
    free finger has fⱼ = 0 and τⱼ = 0, so the sums over the fingers in contact hold. The plan meets
    the orientation, as the arguments of add_orientation_of_face_on_table and
    add_orientation_of_face_against_wall show, and the fixed
    poses, since every plan does. So the plan's point is feasible for the joint program of o and c,
    and its lift, the moment matrices of the point, is in the relaxation.
    """
    with_forces_at_last_knot_point = last_pose is not None
    prog = MathematicalProgram()
    obj = add_object_segment_variables(
        prog, problem, object_state, n, _corners_on_table_at_last_knot_point(problem, last_pose)
    )
    add_object_segment_constraints(prog, problem, object_state, obj)
    fingers = [
        add_finger_segment_constraints(
            prog,
            problem,
            FingerState(face, True),
            n,
            with_forces_at_last_knot_point=with_forces_at_last_knot_point,
            contact_margin_from_face_ends=problem.contact_margin_from_face_ends,
        )
        for face in contact_faces
        if face is not None
    ]
    for k in obj.knot_points_with_forces:
        for row in range(2):
            prog.AddLinearEqualityConstraint(
                obj.finger_forces[k][row] - sum(finger.fs[k][row] for finger in fingers) == 0
            )
        prog.AddConstraint(obj.finger_torques[k] - sum(finger.taus[k] for finger in fingers) == 0)
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    if first_hand_pose is not None:
        for entry, value in zip(obj.hand_poses[0], first_hand_pose):
            prog.AddLinearEqualityConstraint(entry == value)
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
        (
            [
                np.concatenate([obj.poses[k], obj.hand_poses[k], obj.gripper_configurations[k]])
                for k in (0, n - 1)
            ]
            if with_first_and_last_second_moments
            else None
        ),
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
    arm: TwoLinkArm | None,
    jaw: int | None,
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
    MOSEK does not report the set of _pair_program for (o′, σ) with arm and jaw, without costs,
    infeasible, with the pose at the first knot point also meeting o's pose constraints and the
    orientation of add_orientation_of_faces_in_contact for o.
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
                arm,
                jaw,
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
    arm: TwoLinkArm | None,
    jaw: int | None,
    n: int,
    fingers_free: bool,
    last_pose: npt.NDArray[np.float64] | None,
    options: SolverOptions,
    verdicts: dict[tuple, bool],
) -> bool:
    """Returns whether MOSEK does not report _pair_program for (next_o, finger_state) with arm and
    jaw, without costs, infeasible, with the first pose meeting o's pose constraints and the
    orientation of add_orientation_of_faces_in_contact for o.

    verdicts holds the answers of earlier calls with the same problem, keyed by the other arguments,
    and gets this call's answer.
    """
    key = (
        o,
        next_o,
        finger_state,
        arm,
        jaw,
        n,
        fingers_free,
        None if last_pose is None else tuple(last_pose),
    )
    if key not in verdicts:
        program = _pair_program(
            problem,
            next_o,
            finger_state,
            arm,
            jaw,
            n,
            False,
            fingers_free,
            None,
            None,
            last_pose,
            first_hand_pose=None,
            previous_object_state=o,
            with_first_and_last_second_moments=False,
            separate_kinematics_and_force_groups=False,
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
    variables: (
        ObjectSegmentVariables | _PairVariables | _ContactFaceSetVariables | _ObjectSetVariables
    ),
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
    """Returns the object's entries of knot point k, or of all knot points, in a fixed order, with
    the hand's pose when the problem has a hand and the gripper's configuration when it has a
    parallel-jaw gripper."""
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
            *variables.hand_poses[i],
            *variables.gripper_configurations[i],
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
            hand_pose = [object_copy.unscaled_value(result, e) for e in obj.hand_poses[k]]
            gripper_configuration = [
                object_copy.unscaled_value(result, e) for e in obj.gripper_configurations[k]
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
                    np.array(gripper_configuration),
                    np.array(hand_pose),
                    np.zeros(0),
                )
            )
    return knot_points


def _initial_hand_pose_values(problem: VerticalPlaneProblem) -> npt.NDArray[np.float64] | None:
    """Returns the hand's initial pose (h, cos ψ, sin ψ), or None when the problem has no hand."""
    return None if problem.hand is None else pose_values(problem.hand.initial_pose)

