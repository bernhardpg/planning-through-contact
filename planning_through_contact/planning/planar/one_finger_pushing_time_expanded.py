"""Pushing a polygon on a table with one finger, with a time-expanded graph of finger states.

The trajectory has T segments of n knot points, and consecutive segments share their boundary
instant. The finger is in one state per segment: in contact with face i, or free beyond face i
and the faces that meet it at a reflex vertex (add_free_constraints of multi_finger_pushing), and
a contact is followed by a free state (finger_next_states). The object has one state, so its
graph is a chain with one vertex per segment.

Vertex sets. The object's vertex set is the box of the bounds of its poses (p, cos θ, sin θ) at the
segment's knot points. The finger's vertex set is the box of the bounds of its positions x, in the
object frame.

Pairs. Each segment has a set per finger state σ: the equality coordinates relaxation of the
program of the mode (σ,) of multi_finger_pushing over the segment, with one moment matrix per pair
of consecutive knot points. The program holds the object's poses, the finger's positions and
forces, the quasi-static dynamics and the cost. A pair has a weight y_σ ≥ 0 and a point
z_σ ∈ y_σ P_σ. The weights of a segment's pairs sum to the object's flow, which is 1, and the
weights of the pairs with state σ to the flow into the finger's vertex (segment, σ). The poses of
the pairs' points sum to the object's copy, and their positions to the finger's copies.

The pairs also hold these constraints, each of which holds in every plan:

- The first segment fixes the initial pose and finger position, and the last segment the target
  pose and finger position.
- When the linear equalities of every pair set of a segment fix the pose, or the finger position,
  at the segment's last knot point to one value, every pair set of the next segment fixes it at
  its first knot point to that value. The same holds backwards from a segment's first knot point
  to the previous segment's last.
- A pair is left out when MOSEK reports its set infeasible. A vertex with no pair is left out of
  the graphs, since its flow can then only be 0.
"""

import time
from typing import Hashable, NamedTuple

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
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    KnotPoint,
    MultiFingerPushingProblem,
    SnoptSolution,
    add_free_constraints,
    add_knot_points,
    add_mode_constraints,
    build_mode_sequence_program,
    faces_across_reflex_vertices,
    solve_mode_sequence_with_snopt,
)
from planning_through_contact.planning.planar.time_expanded_graph import (
    GraphEdge,
    StateProgram,
    VertexCopy,
    add_pair,
    add_sum_equalities,
    add_time_expanded_graph_relaxation,
    holds_values,
    incoming_copies_by_state,
    is_infeasible,
    paths_from_pair_weights,
    value_fixed_by_linear_equalities,
    vertices_on_paths,
    vertices_with_pairs,
)

# The object's one state.
OBJECT_STATE = "object"


class RestrictionSolution(NamedTuple):
    """MOSEK's verdict, cost and time on the relaxation of one sequence of finger states, and its
    first moments, one entry per knot point, ordered as KnotPoint.full()."""

    cost: float
    success: bool
    mosek_time: float
    knot_points: list[npt.NDArray[np.float64]]


class RoundingCandidate(NamedTuple):
    """One sequence of finger states tried in rounding, the restriction to it, and SNOPT from the
    restriction's first moments."""

    finger_states: list[FingerState]
    restriction: RestrictionSolution
    rounded: SnoptSolution


class PlanResult(NamedTuple):
    """The outcome of the graph's relaxation, with MOSEK's own verdict, status and time, and of
    rounding each candidate sequence. candidates[0] has the largest pair weights."""

    relaxed_cost: float
    relaxed_success: bool
    relaxed_status: str
    relaxed_mosek_time: float
    graph_build_wall_time: float
    candidates: list[RoundingCandidate]

    @property
    def best(self) -> RoundingCandidate:
        """Returns the candidate whose SNOPT solve succeeds at the lowest cost, or candidates[0]
        if none succeeds."""
        succeeded = [c for c in self.candidates if c.rounded.success]
        if not succeeded:
            return self.candidates[0]
        return min(succeeded, key=lambda c: c.rounded.cost)


class _FixedValues(NamedTuple):
    """The values that a segment's pair sets fix, or None: the pose and the finger position at the
    segment's first and last knot point."""

    first_pose: npt.NDArray[np.float64] | None
    first_finger_position: npt.NDArray[np.float64] | None
    last_pose: npt.NDArray[np.float64] | None
    last_finger_position: npt.NDArray[np.float64] | None


def plan(
    problem: MultiFingerPushingProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_position: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    target_finger_position: npt.NDArray[np.float64],
    num_sampled_paths: int,
    num_mosek_threads: int,
) -> PlanResult:
    """Solves the relaxation of the module docstring, picks sequences of finger states from the
    pairs' weights, and rounds each.

    The finger positions are in the object frame. The sequences are a first one of largest pair
    weight and up to num_sampled_paths more, from paths_from_pair_weights. Rounding a sequence
    solves the restriction to its states with the equality coordinates relaxation, then SNOPT from
    the restriction's first moments.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    initial_pose_values = _pose_values(initial_pose)
    target_pose_values = _pose_values(target_pose)

    build_start = time.time()
    prog = MathematicalProgram()
    states = finger_states(problem)
    initial_states = _free_states_holding_position(problem, states, initial_finger_position)
    final_states = _free_states_holding_position(problem, states, target_finger_position)
    pair_programs = _pair_programs_by_segment(
        problem,
        states,
        num_segments,
        n,
        _FixedValues(initial_pose_values, initial_finger_position, None, None),
        _FixedValues(None, None, target_pose_values, target_finger_position),
        options,
    )

    def object_vertices_on_paths(is_vertex) -> list[list]:
        return vertices_on_paths(
            [OBJECT_STATE],
            num_segments,
            lambda state: [OBJECT_STATE],
            [OBJECT_STATE],
            [OBJECT_STATE],
            is_vertex,
        )

    def finger_vertices_on_paths(j: int, is_vertex) -> list[list]:
        return vertices_on_paths(
            states,
            num_segments,
            lambda state: finger_next_states(problem, state),
            initial_states,
            final_states,
            is_vertex,
        )

    object_vertices, (finger_vertices,) = vertices_with_pairs(
        object_vertices_on_paths, finger_vertices_on_paths, [pair_programs]
    )
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        [OBJECT_STATE],
        num_segments,
        {OBJECT_STATE: _object_bounds_program(problem, n)},
        lambda state: [OBJECT_STATE],
        [OBJECT_STATE],
        [OBJECT_STATE],
        lambda segment, state: state in object_vertices[segment],
        lambda poses: (poses[0], poses[-1]),
        initial_values=initial_pose_values,
        final_values=target_pose_values,
    )
    finger_edges = add_time_expanded_graph_relaxation(
        prog,
        states,
        num_segments,
        {state: _finger_bounds_program(problem, n) for state in states},
        lambda state: finger_next_states(problem, state),
        initial_states,
        final_states,
        lambda segment, state: state in finger_vertices[segment],
        lambda xs: (xs[0], xs[-1]),
        initial_values=initial_finger_position,
        final_values=target_finger_position,
    )
    pairs = [
        _add_pairs(prog, segment, object_edges, finger_edges, pair_programs[segment])
        for segment in range(num_segments)
    ]
    build_wall_time = time.time() - build_start

    result = MosekSolver().Solve(prog, solver_options=options)
    paths = paths_from_pair_weights(
        object_edges,
        [finger_edges],
        [pairs],
        result,
        num_sampled_paths,
        follows_object_state=lambda pair, previous_object_state: True,
    )
    initial_pose_and_finger = np.concatenate([initial_pose_values, initial_finger_position])
    candidates = [
        _round_sequence(
            problem,
            [copy.state for copy in finger_paths[0]],
            n,
            initial_pose_and_finger,
            target_pose_values,
            target_finger_position,
            options,
        )
        for _, finger_paths in paths
    ]
    return PlanResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_status=result.get_solution_result().name,
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        graph_build_wall_time=build_wall_time,
        candidates=candidates,
    )


def finger_states(problem: MultiFingerPushingProblem) -> list[FingerState]:
    """Returns the finger's states: in contact with each face, and free beyond each face whose
    index is the smallest among the faces of its free region (_free_region_faces)."""
    contact_states = [FingerState(i, True) for i in range(problem.num_faces)]
    free_faces = sorted({min(_free_region_faces(problem, i)) for i in range(problem.num_faces)})
    return contact_states + [FingerState(i, False) for i in free_faces]


def finger_next_states(problem: MultiFingerPushingProblem, state: FingerState) -> list[FingerState]:
    """Returns the states that can follow the state.

    In contact with face i, the finger becomes free in face i's free region, so that each contact
    lasts one segment, as a contact mode of the published planner does. Free, it stays, touches a
    face of its region, or moves to the free region of a face next to one of its region's faces.

    NOTE: Free, the finger may rest on the face it left with zero force, so a push that lasts
    several segments remains possible, with the object at rest in between. When a contact could
    follow itself, the relaxation's bound on Push-T was 5 to 12 times below the rounded cost, and
    most rounded sequences failed in SNOPT.
    """
    if state.is_contact:
        return [FingerState(min(_free_region_faces(problem, state.face_idx)), False)]
    region = _free_region_faces(problem, state.face_idx)
    neighbouring_faces = {
        (i + step) % problem.num_faces for i in region for step in (-1, 1)
    } - set(region)
    neighbouring_free_states = sorted(
        {FingerState(min(_free_region_faces(problem, i)), False) for i in neighbouring_faces}
    )
    return [state] + [FingerState(i, True) for i in region] + neighbouring_free_states


def _free_region_faces(problem: MultiFingerPushingProblem, face_idx: int) -> list[int]:
    """Returns face i and the faces that meet it at a reflex vertex, whose half-planes
    add_free_constraints intersects."""
    return sorted([face_idx, *faces_across_reflex_vertices(problem, face_idx)])


def _free_states_holding_position(
    problem: MultiFingerPushingProblem,
    states: list[FingerState],
    position: npt.NDArray[np.float64],
) -> list[FingerState]:
    """Returns the free states whose constraints of add_free_constraints hold at position."""

    def holds_position(state: FingerState) -> bool:
        prog = MathematicalProgram()
        x = prog.NewContinuousVariables(2, "x")
        add_free_constraints(prog, problem, x, state.face_idx)
        return holds_values(prog, x, position)

    return [state for state in states if not state.is_contact and holds_position(state)]


def _object_bounds_program(problem: MultiFingerPushingProblem, n: int) -> StateProgram:
    """Returns the object's poses (p, cos θ, sin θ) at n knot points and the box of their bounds."""
    prog = MathematicalProgram()
    poses = prog.NewContinuousVariables(n, 4, "pose")
    bound = problem.workspace_half_width
    for pose in poses:
        prog.AddBoundingBoxConstraint(-bound, bound, pose[:2])
        prog.AddBoundingBoxConstraint(-1, 1, pose[2:])
    return StateProgram(poses, prog, [])


def _finger_bounds_program(problem: MultiFingerPushingProblem, n: int) -> StateProgram:
    """Returns the finger's positions at n knot points and the box of their bounds."""
    prog = MathematicalProgram()
    xs = prog.NewContinuousVariables(n, 2, "x")
    bound = problem.workspace_half_width
    prog.AddBoundingBoxConstraint(-bound, bound, xs.flatten())
    return StateProgram(xs, prog, [])


def _pair_programs_by_segment(
    problem: MultiFingerPushingProblem,
    states: list[FingerState],
    num_segments: int,
    n: int,
    first_segment_values: _FixedValues,
    last_segment_values: _FixedValues,
    options: SolverOptions,
) -> list[dict[tuple[str, FingerState], StateProgram]]:
    """Returns, per segment, the feasible pair program of each finger state, keyed by
    (OBJECT_STATE, state), with the fixed values of the module docstring.

    The fixed values are carried forward and backward until no segment gains one. Segments with
    the same fixed values share one dict.
    """
    cache: dict[tuple, dict[tuple[str, FingerState], StateProgram]] = {}

    def programs_of(values: _FixedValues) -> dict[tuple[str, FingerState], StateProgram]:
        key = tuple(None if v is None else tuple(np.round(v, 9)) for v in values)
        if key not in cache:
            cache[key] = {
                (OBJECT_STATE, state): program
                for state in states
                if not is_infeasible(
                    (program := _pair_program(problem, state, n, values)).convex_program, options
                )
            }
        return cache[key]

    fixed = [_FixedValues(None, None, None, None) for _ in range(num_segments)]
    fixed[0] = fixed[0]._replace(
        first_pose=first_segment_values.first_pose,
        first_finger_position=first_segment_values.first_finger_position,
    )
    fixed[-1] = fixed[-1]._replace(
        last_pose=last_segment_values.last_pose,
        last_finger_position=last_segment_values.last_finger_position,
    )
    while True:
        programs = [programs_of(values) for values in fixed]
        updated = list(fixed)
        for segment in range(num_segments - 1):
            last_pose, last_x = _values_fixed_in_all(programs[segment], -1)
            first_pose, first_x = _values_fixed_in_all(programs[segment + 1], 0)
            updated[segment + 1] = _with_missing(
                updated[segment + 1], first_pose=last_pose, first_finger_position=last_x
            )
            updated[segment] = _with_missing(
                updated[segment], last_pose=first_pose, last_finger_position=first_x
            )
        if all(_same_values(a, b) for a, b in zip(updated, fixed)):
            return programs
        fixed = updated


def _with_missing(values: _FixedValues, **new_values) -> _FixedValues:
    """Returns values with each None field that new_values gives a value set to it."""
    return values._replace(
        **{
            name: value
            for name, value in new_values.items()
            if value is not None and getattr(values, name) is None
        }
    )


def _same_values(a: _FixedValues, b: _FixedValues) -> bool:
    return all((u is None) == (v is None) for u, v in zip(a, b))


def _values_fixed_in_all(
    programs: dict[tuple[str, FingerState], StateProgram], k: int
) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]:
    """Returns the pose and the finger position at knot point k to which the linear equalities of
    every program fix them, each None if some program leaves it free or two fix it differently."""

    def fixed_in_all(entries_of) -> npt.NDArray[np.float64] | None:
        values = [
            value_fixed_by_linear_equalities(p.convex_program, entries_of(p.variables[k]))
            for p in programs.values()
        ]
        if not values or any(v is None for v in values):
            return None
        if not all(np.allclose(v, values[0], atol=1e-9) for v in values):
            return None
        return values[0]

    return (
        fixed_in_all(lambda knot: knot.object_pose()),
        fixed_in_all(lambda knot: knot.xs[0]),
    )


def _pair_program(
    problem: MultiFingerPushingProblem, state: FingerState, n: int, values: _FixedValues
) -> StateProgram:
    """Returns the equality coordinates relaxation of the program of the mode (state,) over a
    segment of n knot points, with the given fixed values, and with its costs removed and
    returned. Its variables are the mode's knot points."""
    prog = MathematicalProgram()
    knots = add_knot_points(prog, (state,), n, "pair")
    add_mode_constraints(prog, problem, knots, (state,))
    for k, pose, x in (
        (0, values.first_pose, values.first_finger_position),
        (n - 1, values.last_pose, values.last_finger_position),
    ):
        if pose is not None:
            prog.AddLinearEqualityConstraint(np.eye(4), pose, knots[k].object_pose())
        if x is not None:
            prog.AddLinearEqualityConstraint(np.eye(2), x, knots[k].xs[0])
    relaxation = make_equality_coordinate_relaxation(
        prog, _consecutive_knot_point_variables(knots), "pivot"
    )
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    return StateProgram(knots, relaxation, costs)


def _consecutive_knot_point_variables(knots: list[KnotPoint]) -> list[Variables]:
    """Returns, for each pair of consecutive knot points, their decision variables."""
    return [
        Variables(np.concatenate([knot.decision_variables(), next_knot.decision_variables()]))
        for knot, next_knot in zip(knots[:-1], knots[1:])
    ]


def _add_pairs(
    prog: MathematicalProgram,
    segment: int,
    object_edges: list[GraphEdge],
    finger_edges: list[GraphEdge],
    pair_programs: dict[tuple[str, FingerState], StateProgram],
) -> dict[tuple[str, FingerState], VertexCopy]:
    """Adds the pairs of the segment for the finger states with a vertex in it, and their sum
    equalities with the object's and the finger's copies. Returns the pairs by (OBJECT_STATE, σ)."""
    object_copies = incoming_copies_by_state(object_edges, segment)[OBJECT_STATE]
    finger_copies = incoming_copies_by_state(finger_edges, segment)
    pairs = {
        (OBJECT_STATE, state): add_pair(prog, segment, (OBJECT_STATE, state), pair_programs[(OBJECT_STATE, state)])
        for state in finger_copies
    }
    add_sum_equalities(
        prog,
        list(pairs.values()),
        lambda pair: [e for knot in pair.variables for e in knot.object_pose()],
        object_copies,
        lambda copy: list(copy.variables.flatten()),
    )
    for state, copies in finger_copies.items():
        add_sum_equalities(
            prog,
            [pairs[(OBJECT_STATE, state)]],
            lambda pair: [e for knot in pair.variables for e in knot.xs[0]],
            copies,
            lambda copy: list(copy.variables.flatten()),
        )
    return pairs


def _round_sequence(
    problem: MultiFingerPushingProblem,
    states: list[FingerState],
    n: int,
    initial_pose_and_finger: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    target_finger_position: npt.NDArray[np.float64],
    options: SolverOptions,
) -> RoundingCandidate:
    """Solves the restriction to the sequence of finger states, then SNOPT from its first moments."""
    modes = [(state,) for state in states]
    prog, knots_per_mode = build_mode_sequence_program(
        problem, modes, n, initial_pose_and_finger, target_pose_values, target_finger_position
    )
    relaxation = make_equality_coordinate_relaxation(
        prog,
        [group for knots in knots_per_mode for group in _consecutive_knot_point_variables(knots)],
        "pivot",
    )
    result = MosekSolver().Solve(relaxation, solver_options=options)
    restriction = RestrictionSolution(
        cost=result.get_optimal_cost(),
        success=result.is_success(),
        mosek_time=result.get_solver_details().optimizer_time,
        knot_points=[knot.evaluate(result.GetSolution) for knots in knots_per_mode for knot in knots],
    )
    rounded = solve_mode_sequence_with_snopt(
        problem,
        modes,
        n,
        initial_pose_and_finger,
        target_pose_values,
        target_finger_position,
        initial_guess=restriction.knot_points,
    )
    return RoundingCandidate(states, restriction, rounded)


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])
