"""A time-expanded graph per contact of a box on a table in a vertical plane.

The box's pose has a graph with one state. The table contact has a graph whose states are the
table states of vertical_plane_manipulation (flat, pivoting, overhanging or not touching, sticking
or sliding). With a wall, the wall contact has a graph whose states are a face or a corner against
the wall, sticking or sliding along z, or no wall contact. Each finger has a graph of its states,
in contact with a face or free beyond it. So each segment has a number of vertices that grows with
the sum of the contacts' numbers of states, not their product.

Wrenches. Let R be the box's rotation and B its frame. A contact c applies to the box a force G_c
and a torque γ_c about the box's center of mass, in B:

    table:  G_T = Rᵀ(Σ_c λ_c + λ_e),    γ_T = Σ_c c × (Rᵀ λ_c) + (e − p) × λ_e
    wall:   G_W = Rᵀ Σ_c λ_w,c,         γ_W = Σ_c c × (Rᵀ λ_w,c)
    finger: G_j = f_j,                  γ_j = (x_j − r n_i) × f_j

where λ_c are the table forces at the corners c on the table, λ_e the force at the table's edge
point e, λ_w,c the wall forces, f_j the finger's force in B, x_j its position in B, r its radius and
n_i the outward normal of the face it touches. The weight m g, with g = (0, −g₀), acts at the
center of mass, with force Rᵀ m g = −m g₀ (sin θ, cos θ) in B, which is linear in the pose. The
force and torque balance at a knot point that carries forces is then linear in the wrenches and
the pose:

    Σ_c G_c + Rᵀ m g = 0,    Σ_c γ_c = 0                                     (balance)

Sets. A vertex set of a contact's graph is the semidefinite relaxation of the program, over one
segment, of the box's poses, the contact's own variables (forces, finger position), its wrench,
the contact's constraints, the constraints that hold for every pose (every corner at or above the
table top and left of the wall, cos² θ + sin² θ = 1), and the contact's costs. A finger's set also
holds the finger-table and finger-wall constraints, which are bilinear in the pose and the finger's
position. The pose's set holds the box's motion cost. Each set has one moment matrix per pair of
consecutive knot points.

Coupling. Let Σ_A denote the sum over the copies on the incoming edges of the vertices of graph A
in one segment, of their scaled variables. In a plan, each graph has one vertex per segment, with
flow 1 and the plan's point, and every other copy is 0. So Σ_A of a variable is the plan's value,
and Σ_A of a second moment is the plan's product. Every coupling below is linear in the copies,
and holds in every plan for that reason:

- linear: Σ_A pose = Σ_pose pose for every graph A and knot point, and the balance on the sums,
  Σ_A G_A + Rᵀ m g (from Σ_pose) = 0 and Σ_A γ_A = 0.
- second moments: also Σ_A M[w w′] = Σ_pose M[w w′] for every pair of pose entries w, w′ in one
  moment matrix, and the balance times each pose entry w, Σ_A M[G_A w] + M[(Rᵀ m g) w] = 0 and
  Σ_A M[γ_A w] = 0, where M is a second moment of a copy's relaxation. On each edge, the second
  moments of the pose at the shared instant agree between the edge's two copies.
- pairs with table states: the table's graph holds the table's sets, and each segment has a set
  per pair of a table state t and a state σ of the wall or of a finger, which holds σ's program
  and t's linear pose constraints. The pairs' weights and variables sum to the vertices' flows and
  variables, as in time_expanded_graph. The wall's and fingers' own vertex sets are then the boxes
  of their bounds. The balance holds per table state t, on the copies of t and its pairs:
  Σ_t (G_T + Rᵀ m g) + Σ_{(t, ·)} G = 0 and the same for the torques. With second moments, these
  also hold times each pose entry, and the pairs' pose second moments sum to those of t.

Exclusions. For a table state flat on face i, or a wall state with face i against the wall, and a
finger state on or beyond face i, the flows into their two vertices of a segment sum to at most 1:
no plan has both, since the table or the wall is beyond face i.
"""

import dataclasses
import time
from typing import Callable, Hashable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import MathematicalProgram, MathematicalProgramResult, MosekSolver, SolverOptions
from pydrake.symbolic import Variable, Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation_with_second_moments,
)
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    FORCE_COMPONENT_BOUND,
    add_finger_segment_constraints,
    finger_graph_states,
    finger_next_states,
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
    sample_path,
    with_only_bounding_boxes,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    TABLE_FORCE_COMPONENT_BOUND,
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    SnoptSolution,
    TableContact,
    VerticalPlaneProblem,
    WallContact,
    _add_table_force_constraints,
    _add_wall_force_constraints,
    _corner_in_world,
    add_finger_table_constraint,
    add_finger_wall_constraint,
    add_object_pose_constraints,
    add_orientation_of_face_against_wall,
    add_orientation_of_face_on_table,
    all_object_states,
    object_next_states,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)

_POSE_STATE = "pose"
_NO_TABLE_CONTACT = ObjectState(TableContact.NONE, 0, 0)


@dataclasses.dataclass(frozen=True)
class Coupling:
    """How the graphs are coupled, as the module docstring describes. second_moments adds the ties
    of second moments to the linear coupling, or to the pairs with table states.
    pairs_hold_table_program, with pairs_with_table_states, puts the table state's program and the
    balance in each pair, with the summed wrench of the contacts other than the table and the
    pair's state as one more variable. tie_second_moments_across_segments, with
    pairs_hold_table_program, adds the ties of _tie_second_moments_across_segments.
    sets_per_table_and_wall_state, with a wall, replaces the pairs by the sets of
    _add_table_and_wall_sets."""

    second_moments: bool
    pairs_with_table_states: bool
    pairs_hold_table_program: bool = False
    tie_second_moments_across_segments: bool = False
    sets_per_table_and_wall_state: bool = False


class WallState(NamedTuple):
    """A face or a corner of the box against the wall, of index index, or no wall contact (index
    unused), sticking (sliding = 0) or sliding in the direction sliding = ±1 along z."""

    contact: WallContact
    index: int
    sliding: int

    def name(self) -> str:
        if self.contact == WallContact.NONE:
            return "no_wall_contact"
        return f"wall_{self.contact.value}_{self.index}_{_MOTION_NAMES[self.sliding]}"


_MOTION_NAMES = {0: "stick", 1: "slide+", -1: "slide-"}
_NO_WALL_CONTACT = WallState(WallContact.NONE, 0, 0)


class SetVariables(NamedTuple):
    """The variables of one vertex set over a segment of n knot points.

    poses has rows (p, cos θ, sin θ). own[k] lists the contact's own variables at knot point k.
    forces[k] and torques[k] are the contact's wrench (G, γ) on the box in B, 0 at k = n − 1 and
    for the pose's set. finger_positions holds a finger's x per knot point, or is None.
    second_moments maps (id(u), id(v)) to the linear form (variables, coefficients) of the second
    moment of u v over the relaxation's variables.
    """

    poses: npt.NDArray[np.object_]
    own: list[list[object]]
    forces: npt.NDArray[np.object_]
    torques: npt.NDArray[np.object_]
    finger_positions: npt.NDArray[np.object_] | None
    second_moments: dict[tuple[int, int], tuple[npt.NDArray[np.object_], npt.NDArray[np.float64]]]


class RoundingCandidate(NamedTuple):
    """One sequence of states tried in rounding, and the restriction and SNOPT on it."""

    is_largest_flow: bool
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    restriction: RestrictionSolution
    rounded: SnoptSolution


class PlanResult(NamedTuple):
    """MOSEK's verdict, cost and reported time on the graphs' relaxation, the wall time of building
    it, the number of vertex sets and pair sets per segment, and the rounded candidates."""

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    num_sets_per_segment: list[int]
    candidates: list[RoundingCandidate]

    @property
    def best(self) -> RoundingCandidate:
        """Returns the candidate whose SNOPT solve succeeds at the lowest cost, or candidates[0]."""
        succeeded = [c for c in self.candidates if c.rounded.success]
        if not succeeded:
            return self.candidates[0]
        return min(succeeded, key=lambda c: c.rounded.cost)


class _Graph(NamedTuple):
    """A graph's edges, its states' relaxed programs by segment, and the function that builds the
    program of a state in a segment."""

    edges: list[GraphEdge]
    programs: list[dict[Hashable, StateProgram]]
    program_of: Callable[[int, Hashable], tuple[MathematicalProgram, SetVariables]]
    add_contact: Callable[[MathematicalProgram, int, Hashable, npt.NDArray[np.object_]], SetVariables] | None


def plan(
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    coupling: Coupling,
    num_sampled_paths: int,
    num_mosek_threads: int,
) -> PlanResult:
    """Solves the relaxation of the graphs, picks sequences of states from the flows, and rounds
    each by the restriction to its states and SNOPT from the restriction's first moments.

    The first sequence follows the largest flow in each graph, and up to num_sampled_paths more are
    sampled from the flows, with the random seed 0.
    """
    start = time.time()
    _TRANSITION_VERDICTS.clear()
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    prog = MathematicalProgram()
    first_pose, last_pose = _pose_values(initial_pose), _pose_values(target_pose)
    fixed = _FixedValues(num_segments, first_pose, last_pose, initial_finger_positions)
    ties = coupling.second_moments
    use_pairs = coupling.pairs_with_table_states
    joint = coupling.sets_per_table_and_wall_state and problem.wall is not None
    use_pairs = use_pairs or joint
    full_pairs = (use_pairs and coupling.pairs_hold_table_program) or joint

    pose_graph = _add_graph(
        prog,
        [_POSE_STATE],
        num_segments,
        lambda segment, state: _pose_program(problem, n, *fixed.pose(segment)),
        lambda state: [state],
        [_POSE_STATE],
        [_POSE_STATE],
        lambda v: (v.poses[0], v.poses[-1]),
        first_pose,
        last_pose,
        options,
        n,
        ties,
        without_costs=full_pairs,
    )
    table_problem = dataclasses.replace(problem, wall=None)
    table_states = _table_states(problem, allow_sliding)
    table_graph = _add_graph(
        prog,
        table_states,
        num_segments,
        lambda segment, state: _table_program(problem, state, n, *fixed.pose(segment)),
        lambda state: _table_next_states(problem, state, allow_sliding),
        _states_holding_pose(table_states, lambda s: _table_program(problem, s, n), 0, first_pose),
        _states_holding_pose(table_states, lambda s: _table_program(problem, s, n), -1, last_pose),
        lambda v: (v.poses[0], v.poses[-1]),
        first_pose,
        last_pose,
        options,
        n,
        ties,
        only_bounds=full_pairs,
    )
    other_graphs: list[_Graph] = []
    other_kinds: list[str] = []
    if problem.wall is not None:
        wall_states = _wall_states(problem, allow_sliding)
        other_graphs.append(
            _add_graph(
                prog,
                wall_states,
                num_segments,
                lambda segment, state: _wall_program(problem, state, n, *fixed.pose(segment)),
                lambda state: _wall_next_states(problem, state, allow_sliding),
                _states_holding_pose(
                    wall_states, lambda s: _wall_program(problem, s, n), 0, first_pose
                ),
                _states_holding_pose(
                    wall_states, lambda s: _wall_program(problem, s, n), -1, last_pose
                ),
                lambda v: (v.poses[0], v.poses[-1]),
                first_pose,
                last_pose,
                options,
                n,
                ties,
                only_bounds=use_pairs,
                add_contact=lambda prog, segment, state, poses: _add_wall_contact(
                    prog, problem, state, poses
                ),
            )
        )
        other_kinds.append("wall")
    for j in range(problem.num_fingers):
        states, initial_states = _finger_states(problem, n, initial_finger_positions[j])
        other_graphs.append(
            _add_graph(
                prog,
                states,
                num_segments,
                lambda segment, state, j=j: _finger_program(
                    problem, state, n, *fixed.finger(segment, j)
                ),
                lambda state: _finger_next_states(problem, state),
                initial_states,
                states,
                lambda v: (
                    np.concatenate([v.poses[0], v.finger_positions[0]]),
                    np.concatenate([v.poses[-1], v.finger_positions[-1]]),
                ),
                np.concatenate([first_pose, initial_finger_positions[j]]),
                None,
                options,
                n,
                ties,
                only_bounds=use_pairs,
                add_contact=lambda prog, segment, state, poses, j=j: _add_finger_contact(
                    prog, problem, state, poses, fixed.finger(segment, j)[2]
                ),
            )
        )
        other_kinds.append("finger")

    num_sets = [
        sum(len(incoming_copies_by_state(g.edges, s)) for g in [pose_graph, table_graph] + other_graphs)
        for s in range(num_segments)
    ]
    for segment in range(num_segments):
        _add_pose_coupling(prog, segment, pose_graph, [table_graph], n, ties)
        _add_exclusions(prog, segment, table_graph, other_graphs, other_kinds)
    if joint:
        num_added = _add_table_and_wall_sets(
            prog, problem, table_graph, other_graphs[0], other_graphs[1:], n, fixed, options,
            coupling.tie_second_moments_across_segments,
        )
        num_sets = [a + b for a, b in zip(num_sets, num_added)]
    elif use_pairs:
        pairs = _add_pairs_with_table_states(
            prog, problem, table_graph, other_graphs, other_kinds, n, fixed, ties, options,
            full_pairs, full_pairs and coupling.tie_second_moments_across_segments,
        )
        if full_pairs and coupling.tie_second_moments_across_segments:
            _tie_second_moments_across_segments(prog, pairs, n)
        for segment in range(num_segments):
            num_sets[segment] += sum(len(p[segment]) for p in pairs)
            if segment > 0:
                for graph, graph_pairs in zip(other_graphs, pairs):
                    _add_transition_constraints(
                        prog, problem, segment, table_graph, graph,
                        {key: pair.flow for key, pair in graph_pairs[segment].items()}, n,
                        fixed, full_pairs, options,
                    )
            if full_pairs:
                _add_rest_ties(prog, segment, table_graph, pairs, n)
                if ties:
                    _add_second_moment_ties_of_full_pairs(prog, segment, table_graph, pairs, n)
            else:
                _add_balance_per_table_state(prog, segment, table_graph, pairs, n, problem, ties)
    else:
        for segment in range(num_segments):
            _add_pose_coupling(prog, segment, pose_graph, other_graphs, n, ties)
            if segment == 0:
                continue
            table_states_in_segment = incoming_copies_by_state(table_graph.edges, segment)
            for graph in other_graphs:
                weights = {
                    (t, sigma): sum(c.flow for c in copies)
                    for sigma, copies in incoming_copies_by_state(graph.edges, segment).items()
                    for t in table_states_in_segment
                }
                _add_transition_constraints(
                    prog, problem, segment, table_graph, graph, weights, n, fixed, True, options
                )
            _add_summed_balance(
                prog, segment, pose_graph, [table_graph] + other_graphs, n, problem, ties
            )
    if ties:
        for graph in [pose_graph, table_graph] + ([] if use_pairs else other_graphs):
            _tie_pose_second_moments_across_edges(prog, graph.edges)
    build_wall_time = time.time() - start

    solve_options = SolverOptions()
    solve_options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    solve_options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    result = MosekSolver().Solve(prog, solver_options=solve_options)
    print(
        f"  relaxation: success={result.is_success()} L={result.get_optimal_cost():.4g} "
        f"mosek={result.get_solver_details().optimizer_time:.2f}s build={build_wall_time:.1f}s "
        f"sets per segment={num_sets}",
        flush=True,
    )
    paths = _paths_to_round(table_graph, other_graphs, result, num_sampled_paths)
    wall_index = 0 if problem.wall is not None else None
    candidates = [
        _round(
            problem,
            i == 0,
            table_path,
            None if wall_index is None else other_paths[0],
            other_paths[0 if wall_index is None else 1 :],
            n,
            initial_pose,
            initial_finger_positions,
            target_pose,
            num_mosek_threads,
        )
        for i, (table_path, other_paths) in enumerate(paths)
    ]
    return PlanResult(
        result.get_optimal_cost(),
        result.is_success(),
        result.get_solver_details().optimizer_time,
        build_wall_time,
        num_sets,
        candidates,
    )


class _FixedValues:
    """The values fixed in each segment's programs: the pose at the first knot point of the first
    segment and at the last knot point of the last segment, and each finger's position at the first
    knot point of the first segment."""

    def __init__(
        self,
        num_segments: int,
        first_pose: npt.NDArray[np.float64],
        last_pose: npt.NDArray[np.float64],
        first_finger_positions: npt.NDArray[np.float64],
    ):
        self.num_segments = num_segments
        self.first_pose = first_pose
        self.last_pose = last_pose
        self.first_finger_positions = first_finger_positions

    def pose(self, segment: int) -> tuple:
        return (
            self.first_pose if segment == 0 else None,
            self.last_pose if segment == self.num_segments - 1 else None,
        )

    def finger(self, segment: int, j: int) -> tuple:
        return self.pose(segment) + (self.first_finger_positions[j] if segment == 0 else None,)


def _add_graph(
    prog: MathematicalProgram,
    states: list[Hashable],
    num_segments: int,
    program_of: Callable[[int, Hashable], StateProgram],
    next_states: Callable[[Hashable], list[Hashable]],
    initial_states: list[Hashable],
    final_states: list[Hashable],
    shared_entries: Callable,
    initial_values: npt.NDArray[np.float64] | None,
    final_values: npt.NDArray[np.float64] | None,
    options: SolverOptions,
    n: int,
    with_second_moments: bool,
    only_bounds: bool = False,
    without_costs: bool = False,
    add_contact: Callable | None = None,
) -> _Graph:
    """Adds a time-expanded graph with the relaxation of _relaxed of each state's program
    program_of(segment, state) in each segment, leaving out the vertices whose relaxation MOSEK
    reports infeasible. Segments with the same fixed values share programs. If only_bounds, the
    vertex sets are the boxes of the relaxations' bounds, with no costs, and _Graph.programs holds
    the full relaxations."""
    cache: dict[tuple, StateProgram | None] = {}

    def full_program(segment: int, state: Hashable) -> StateProgram | None:
        key = (segment == 0, segment == num_segments - 1, state)
        if key not in cache:
            program = _relaxed(program_of(segment, state), n, with_second_moments)
            if without_costs:
                program = program._replace(costs=[])
            cache[key] = None if is_infeasible(program.convex_program, options) else program
        return cache[key]

    programs = [
        {s: p for s in states if (p := full_program(segment, s)) is not None}
        for segment in range(num_segments)
    ]
    bounds: dict[int, StateProgram] = {}

    def vertex_program(segment: int, state: Hashable) -> StateProgram:
        program = programs[segment][state]
        if not only_bounds:
            return program
        if id(program) not in bounds:
            bounds[id(program)] = with_only_bounding_boxes(
                program.convex_program, program.variables
            )._replace(variables=program.variables)
        return bounds[id(program)]

    edges = add_time_expanded_graph_relaxation(
        prog,
        states,
        num_segments,
        vertex_program,
        next_states,
        initial_states,
        final_states,
        lambda segment, state: state in programs[segment],
        lambda variables: shared_entries(variables),
        initial_values,
        final_values,
    )
    return _Graph(edges, programs, program_of, add_contact)


def _states_holding_pose(
    states: list[Hashable],
    program_of: Callable[[Hashable], tuple[MathematicalProgram, SetVariables]],
    k: int,
    pose_values: npt.NDArray[np.float64],
) -> list[Hashable]:
    """Returns the states whose constraints on the pose at knot point k hold at pose_values."""

    def holds(state: Hashable) -> bool:
        prog, variables = program_of(state)
        return holds_values(prog, variables.poses[k], pose_values)

    return [state for state in states if holds(state)]


def _add_pose_constraints_of_every_state(
    prog: MathematicalProgram, problem: VerticalPlaneProblem, pose: npt.NDArray[np.object_]
) -> None:
    """Adds cos² θ + sin² θ = 1, the workspace bounds, every corner at or above height 0 and, with
    a wall, every corner at x ≤ x_w. Every pose of every plan meets them."""
    bound = problem.workspace_half_width
    prog.AddConstraint(pose[2] ** 2 + pose[3] ** 2 == 1)
    prog.AddBoundingBoxConstraint(-1, 1, pose[2:])
    prog.AddBoundingBoxConstraint(-bound, bound, pose[:2])
    add_object_pose_constraints(prog, problem, _NO_TABLE_CONTACT, pose)


def _fix_poses(
    prog: MathematicalProgram,
    poses: npt.NDArray[np.object_],
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> None:
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), first_pose, poses[0])
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), last_pose, poses[-1])


def _new_poses(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.object_]:
    poses = prog.NewContinuousVariables(n, 4, "pose")
    for pose in poses:
        _add_pose_constraints_of_every_state(prog, problem, pose)
    _fix_poses(prog, poses, first_pose, last_pose)
    return poses


def _no_wrench(n: int) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    return np.zeros((n, 2), dtype=object), np.zeros(n, dtype=object)


def _new_wrench(
    prog: MathematicalProgram, n: int, force_bound: float, torque_bound: float
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    """Returns new G and γ at knot points 0, …, n − 2, with |Gᵣ| ≤ force_bound and
    |γ| ≤ torque_bound, and 0 at n − 1."""
    forces = np.vstack([prog.NewContinuousVariables(n - 1, 2, "G"), np.zeros((1, 2))])
    torques = np.concatenate([prog.NewContinuousVariables(n - 1, "gamma"), [0.0]])
    for k in range(n - 1):
        prog.AddBoundingBoxConstraint(-force_bound, force_bound, forces[k])
        prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, torques[k : k + 1])
    return forces.astype(object), torques.astype(object)


def _add_wrench_equalities(
    prog: MathematicalProgram,
    pose: npt.NDArray[np.object_],
    force: npt.NDArray[np.object_],
    torque: object,
    corner_forces: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.object_]]],
    edge: tuple[npt.NDArray[np.float64], npt.NDArray[np.object_]] | None,
) -> None:
    """Adds G = Rᵀ(Σ λ_c + λ_e) and γ = Σ c × (Rᵀ λ_c) + (e − p) × λ_e, for the corner forces
    (c, λ_c) in W and the optional edge force (e, λ_e)."""
    p, cos_th, sin_th = pose[:2], pose[2], pose[3]
    R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
    forces = [force_W for _, force_W in corner_forces] + ([edge[1]] if edge else [])
    force_B = R.T @ sum(forces)
    for row in range(2):
        prog.AddConstraint(force[row] - force_B[row] == 0)
    total = 0
    for corner, force_W in corner_forces:
        f = R.T @ force_W
        total = total + corner[0] * f[1] - corner[1] * f[0]
    if edge is not None:
        lever = edge[0] - p
        total = total + lever[0] * edge[1][1] - lever[1] * edge[1][0]
    prog.AddConstraint(torque - total == 0)


def _pose_program(
    problem: VerticalPlaneProblem,
    n: int,
    first_pose: npt.NDArray[np.float64] | None = None,
    last_pose: npt.NDArray[np.float64] | None = None,
) -> tuple[MathematicalProgram, SetVariables]:
    """Returns the program of the pose's set: the poses, the constraints of every state, and the
    motion cost."""
    prog = MathematicalProgram()
    poses = _new_poses(prog, problem, n, first_pose, last_pose)
    _add_motion_cost(prog, problem, poses)
    forces, torques = _no_wrench(n)
    return prog, SetVariables(poses, [[] for _ in range(n)], forces, torques, None, {})


def _add_motion_cost(
    prog: MathematicalProgram, problem: VerticalPlaneProblem, poses: npt.NDArray[np.object_]
) -> None:
    """Adds the box's motion cost, the weighted ‖Δp‖² and ‖Δ(cos θ, sin θ)‖² between consecutive
    poses."""
    for pose, next_pose in zip(poses[:-1], poses[1:]):
        displacement = next_pose[:2] - pose[:2]
        rotation_change = next_pose[2:] - pose[2:]
        prog.AddQuadraticCost(
            problem.object_displacement_weight * (displacement @ displacement)
            + problem.rotation_change_weight * (rotation_change @ rotation_change),
            is_convex=True,
        )


def _table_program(
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    first_pose: npt.NDArray[np.float64] | None = None,
    last_pose: npt.NDArray[np.float64] | None = None,
) -> tuple[MathematicalProgram, SetVariables]:
    """Returns the program of a table state's set: the poses with the state's pose constraints and
    the orientation of a face on the table, the table and edge forces with their friction
    constraints, the corners' sticking or sliding, the wrench (G_T, γ_T), and the forces' cost."""
    prog = MathematicalProgram()
    poses = _new_poses(prog, problem, n, first_pose, last_pose)
    return prog, _add_table_contact(prog, problem, state, poses, with_cost=True)


def _add_table_contact(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: ObjectState,
    poses: npt.NDArray[np.object_],
    with_cost: bool,
) -> SetVariables:
    """Adds the table state's constraints of _table_program on the given poses, and its cost if
    with_cost, and returns the set's variables."""
    n = len(poses)
    num_corners = problem.num_faces
    on_table = state.corners_on_table(num_corners)
    has_edge = state.contact == TableContact.OVERHANG
    for pose in poses:
        add_object_pose_constraints(prog, problem, state, pose)
    if state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        add_orientation_of_face_on_table(prog, problem, state.index, poses)
    own: list[list[object]] = [[] for _ in range(n)]
    num_forces = len(on_table) + int(has_edge)
    if num_forces == 0:
        forces, torques = _no_wrench(n)
        return SetVariables(poses, own, forces, torques, None, {})
    force_bound = 2 * num_forces * TABLE_FORCE_COMPONENT_BOUND
    forces, torques = _new_wrench(
        prog, n, force_bound, 2 * problem.workspace_half_width * force_bound
    )
    edge_point = np.array([problem.table_edge_x, 0.0])
    all_forces = []
    for k in range(n - 1):
        corner_forces = []
        for c in on_table:
            lam = prog.NewContinuousVariables(2, f"lambda_{k}_{c}")
            _add_table_force_constraints(prog, problem.table_friction_coeff, state.sliding, lam)
            corner_forces.append((problem.object_vertices[c], lam))
            own[k] += list(lam)
            all_forces += list(lam)
        edge = None
        if has_edge:
            lam = prog.NewContinuousVariables(2, f"lambda_edge_{k}")
            _add_table_force_constraints(prog, problem.table_friction_coeff, state.sliding, lam)
            edge = (edge_point, lam)
            own[k] += list(lam)
            all_forces += list(lam)
        _add_wrench_equalities(prog, poses[k], forces[k], torques[k], corner_forces, edge)
    for pose, next_pose in zip(poses[:-1], poses[1:]):
        for c in on_table:
            corner = problem.object_vertices[c]
            change = _corner_in_world(next_pose, corner)[0] - _corner_in_world(pose, corner)[0]
            if state.sliding == 0:
                prog.AddLinearEqualityConstraint(change == 0)
            else:
                prog.AddLinearConstraint(state.sliding * change >= 0)
    if with_cost:
        all_forces = np.array(all_forces)
        prog.AddQuadraticCost(
            problem.table_force_weight * (all_forces @ all_forces), is_convex=True
        )
    return SetVariables(poses, own, forces, torques, None, {})


def _table_states(problem: VerticalPlaneProblem, allow_sliding: bool) -> list[ObjectState]:
    """Returns the table states of all_object_states without the wall, and, with a wall and
    allow_sliding, pivoting on every corner while sliding either way.

    NOTE: Without a wall, a sliding pivot only has a smaller friction cone than the sticking one, as
    all_object_states explains. With a wall, the corner on the table can slide while another corner
    slides along the wall.
    """
    states = all_object_states(dataclasses.replace(problem, wall=None), allow_sliding)
    if problem.wall is None or not allow_sliding:
        return states
    return states + [
        ObjectState(TableContact.PIVOT, index, sliding)
        for index in range(problem.num_faces)
        for sliding in (1, -1)
    ]


def _table_next_states(
    problem: VerticalPlaneProblem, state: ObjectState, allow_sliding: bool
) -> list[ObjectState]:
    """Returns the states of _table_states that can follow state, by the table contacts of
    object_next_states, each with every sliding of _table_states."""
    table_problem = dataclasses.replace(problem, wall=None)
    contacts = {
        (s.contact, s.index)
        for s in object_next_states(table_problem, state._replace(sliding=0), allow_sliding)
    }
    return [s for s in _table_states(problem, allow_sliding) if (s.contact, s.index) in contacts]


def _wall_states(problem: VerticalPlaneProblem, allow_sliding: bool) -> list[WallState]:
    """Returns every face and every corner against the wall, sticking and, if allow_sliding,
    sliding both ways, and no wall contact."""
    slidings = (0, 1, -1) if allow_sliding else (0,)
    return [
        WallState(contact, index, sliding)
        for contact in (WallContact.FACE, WallContact.CORNER)
        for index in range(problem.num_faces)
        for sliding in slidings
    ] + [_NO_WALL_CONTACT]


def _wall_next_states(
    problem: VerticalPlaneProblem, state: WallState, allow_sliding: bool
) -> list[WallState]:
    """Returns the wall states that can follow state: a face i goes to face i, either corner of
    face i and no contact, a corner i to corner i, either face of corner i and no contact, and no
    contact to any state. Each comes with every sliding."""
    num_corners = problem.num_faces
    w = state.index
    if state.contact == WallContact.FACE:
        contacts = [
            (WallContact.FACE, w),
            (WallContact.CORNER, w),
            (WallContact.CORNER, (w + 1) % num_corners),
            (WallContact.NONE, 0),
        ]
    elif state.contact == WallContact.CORNER:
        contacts = [
            (WallContact.CORNER, w),
            (WallContact.FACE, w),
            (WallContact.FACE, (w - 1) % num_corners),
            (WallContact.NONE, 0),
        ]
    else:
        contacts = [(s.contact, s.index) for s in _wall_states(problem, False)]
    states = set(_wall_states(problem, allow_sliding))
    return [
        next_state
        for contact, index in contacts
        for sliding in (0, 1, -1)
        if (next_state := WallState(contact, index, sliding)) in states
    ]


def _corners_against_wall(problem: VerticalPlaneProblem, state: WallState) -> list[int]:
    return ObjectState(
        TableContact.NONE, 0, 0, state.contact, state.index, state.sliding
    ).corners_against_wall(problem.num_faces)


def _wall_program(
    problem: VerticalPlaneProblem,
    state: WallState,
    n: int,
    first_pose: npt.NDArray[np.float64] | None = None,
    last_pose: npt.NDArray[np.float64] | None = None,
) -> tuple[MathematicalProgram, SetVariables]:
    """Returns the program of a wall state's set: the poses with the corners against the wall at
    x = x_w and the orientation of a face against the wall, the wall forces with their friction
    constraints, the corners' sticking or sliding along z, the wrench (G_W, γ_W), and the forces'
    cost."""
    prog = MathematicalProgram()
    poses = _new_poses(prog, problem, n, first_pose, last_pose)
    return prog, _add_wall_contact(prog, problem, state, poses)


def _add_wall_contact(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: WallState,
    poses: npt.NDArray[np.object_],
    with_cost: bool = True,
) -> SetVariables:
    """Adds the wall state's constraints of _wall_program on the given poses, and its cost if
    with_cost, and returns the set's variables."""
    n = len(poses)
    against_wall = _corners_against_wall(problem, state)
    for pose in poses:
        for c in against_wall:
            corner_W = _corner_in_world(pose, problem.object_vertices[c])
            prog.AddLinearEqualityConstraint(corner_W[0] == problem.wall.x)
    if state.contact == WallContact.FACE:
        add_orientation_of_face_against_wall(prog, problem, state.index, poses)
    own: list[list[object]] = [[] for _ in range(n)]
    if not against_wall:
        forces, torques = _no_wrench(n)
        return SetVariables(poses, own, forces, torques, None, {})
    force_bound = 2 * len(against_wall) * TABLE_FORCE_COMPONENT_BOUND
    forces, torques = _new_wrench(
        prog, n, force_bound, 2 * problem.workspace_half_width * force_bound
    )
    all_forces = []
    for k in range(n - 1):
        corner_forces = []
        for c in against_wall:
            lam = prog.NewContinuousVariables(2, f"lambda_wall_{k}_{c}")
            _add_wall_force_constraints(prog, problem.wall.friction_coeff, state.sliding, lam)
            corner_forces.append((problem.object_vertices[c], lam))
            own[k] += list(lam)
            all_forces += list(lam)
        _add_wrench_equalities(prog, poses[k], forces[k], torques[k], corner_forces, None)
    for pose, next_pose in zip(poses[:-1], poses[1:]):
        for c in against_wall:
            corner = problem.object_vertices[c]
            change = _corner_in_world(next_pose, corner)[1] - _corner_in_world(pose, corner)[1]
            if state.sliding == 0:
                prog.AddLinearEqualityConstraint(change == 0)
            else:
                prog.AddLinearConstraint(state.sliding * change >= 0)
    if with_cost:
        all_forces = np.array(all_forces)
        prog.AddQuadraticCost(
            problem.table_force_weight * (all_forces @ all_forces), is_convex=True
        )
    return SetVariables(poses, own, forces, torques, None, {})


def _finger_states(
    problem: VerticalPlaneProblem, n: int, initial_position: npt.NDArray[np.float64]
) -> tuple[list[FingerState], list[FingerState]]:
    """Returns a finger's states and initial states, with copies past the table's edge when the
    table has a finite edge."""
    states, initial_states = finger_graph_states(problem, n, initial_position)
    if not np.isfinite(problem.table_edge_x):
        return states, initial_states

    def with_beyond_table_edge(states: list[FingerState]) -> list[FingerState]:
        return states + [state._replace(beyond_table_edge=True) for state in states]

    return with_beyond_table_edge(states), with_beyond_table_edge(initial_states)


def _finger_next_states(problem: VerticalPlaneProblem, state: FingerState) -> list[FingerState]:
    next_states = [
        next_state._replace(beyond_table_edge=state.beyond_table_edge)
        for next_state in finger_next_states(problem, state)
    ]
    if np.isfinite(problem.table_edge_x):
        next_states.append(state._replace(beyond_table_edge=not state.beyond_table_edge))
    return next_states


def _finger_program(
    problem: VerticalPlaneProblem,
    state: FingerState,
    n: int,
    first_pose: npt.NDArray[np.float64] | None = None,
    last_pose: npt.NDArray[np.float64] | None = None,
    first_position: npt.NDArray[np.float64] | None = None,
) -> tuple[MathematicalProgram, SetVariables]:
    """Returns the program of a finger state's set: the poses, the finger's program of
    add_finger_segment_constraints with its cost, and the finger-table and finger-wall constraints.
    The wrench is (f, τ)."""
    prog = MathematicalProgram()
    poses = _new_poses(prog, problem, n, first_pose, last_pose)
    return prog, _add_finger_contact(prog, problem, state, poses, first_position)


def _add_finger_contact(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: FingerState,
    poses: npt.NDArray[np.object_],
    first_position: npt.NDArray[np.float64] | None,
) -> SetVariables:
    """Adds the finger state's constraints and cost of _finger_program on the given poses, and
    returns the set's variables."""
    n = len(poses)
    finger = add_finger_segment_constraints(prog, problem, state, n)
    bound = problem.workspace_half_width
    for x in finger.xs:
        prog.AddBoundingBoxConstraint(-bound, bound, x)
    for pose, x in zip(poses, finger.xs):
        add_finger_table_constraint(prog, problem, pose, x, state.beyond_table_edge)
        if problem.wall is not None:
            add_finger_wall_constraint(prog, problem, pose, x)
    if first_position is not None:
        prog.AddLinearEqualityConstraint(np.eye(2), first_position, finger.xs[0])
    own = [list(x) for x in finger.xs]
    return SetVariables(
        poses, own, finger.fs.astype(object), finger.taus.astype(object), finger.xs, {}
    )


def _relaxed(
    program: tuple[MathematicalProgram, SetVariables], n: int, with_second_moments: bool
) -> StateProgram:
    """Returns the equality coordinates relaxation of the program, with one moment matrix per pair
    of consecutive knot points and its costs removed and returned. With with_second_moments, the
    variables hold the second moments of every pair of pose entries in one moment matrix, and of
    the wrench at knot point k times every pose entry at k and k + 1."""
    prog, variables = program

    def entries(k: int) -> list[object]:
        return [
            *variables.poses[k],
            *variables.own[k],
            *variables.forces[k],
            variables.torques[k],
        ]

    groups = []
    for k in range(n - 1):
        unique: dict[int, Variable] = {}
        for e in entries(k) + entries(k + 1):
            if isinstance(e, Variable):
                unique.setdefault(e.get_id(), e)
        groups.append(Variables(list(unique.values())))
    pairs = _second_moment_pairs(variables, n) if with_second_moments else []
    relaxation, forms = make_relaxation_with_second_moments(prog, groups, pairs)
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    second_moments = {
        (u.get_id(), v.get_id()): form for (u, v), form in zip(pairs, forms) if form is not None
    }
    return StateProgram(variables._replace(second_moments=second_moments), relaxation, costs)


def _second_moment_pairs(variables: SetVariables, n: int) -> list[tuple[Variable, Variable]]:
    """Returns the pairs of pose entries at knot points k and k + 1, and the pairs of a wrench
    entry at k with a pose entry at k or k + 1, for k = 0, …, n − 2, among decision variables."""
    pairs: dict[tuple[int, int], tuple[Variable, Variable]] = {}

    def add(u: object, v: object) -> None:
        if isinstance(u, Variable) and isinstance(v, Variable):
            key = tuple(sorted((u.get_id(), v.get_id())))
            pairs.setdefault(key, (u, v))

    for k in range(n - 1):
        pose_entries = [*variables.poses[k], *variables.poses[k + 1]]
        for a, u in enumerate(pose_entries):
            for v in pose_entries[a:]:
                add(u, v)
        for w in [*variables.forces[k], variables.torques[k]]:
            for u in pose_entries:
                add(w, u)
    return list(pairs.values())


def _scaled_second_moment(copy: VertexCopy, u: object, v: object) -> object | None:
    """Returns the copy's scaled second moment of u v, φ u v when u and v are constants, 0 when
    either is the constant 0, or None when the copy's relaxation has no second moment of u v."""
    if not isinstance(u, Variable) or not isinstance(v, Variable):
        if not isinstance(u, Variable) and not isinstance(v, Variable):
            return float(u) * float(v) * copy.flow
        constant = v if isinstance(u, Variable) else u
        return 0.0 if float(constant) == 0.0 else None
    moments = copy.variables.second_moments
    form = moments.get((u.get_id(), v.get_id())) or moments.get((v.get_id(), u.get_id()))
    if form is None:
        return None
    variables, coefficients = form
    return coefficients @ np.array([copy.scaled(x) for x in variables])


def _add_tie(prog: MathematicalProgram, terms: list[object | None], name: str) -> bool:
    """Adds Σ terms = 0, unless a term is None or the sum has no decision variable. Returns whether
    it was added."""
    if any(t is None for t in terms):
        return False
    total = sum(terms)
    if isinstance(total, (int, float)) or total.GetVariables().empty():
        return False
    prog.AddLinearEqualityConstraint(total == 0)
    return True


_MISSED_TIES: dict[str, int] = {}


def _missed(name: str) -> None:
    _MISSED_TIES[name] = _MISSED_TIES.get(name, 0) + 1


def _add_pose_coupling(
    prog: MathematicalProgram,
    segment: int,
    pose_graph: _Graph,
    graphs: list[_Graph],
    n: int,
    with_second_moments: bool,
) -> None:
    """Adds Σ_A pose = Σ_pose pose for each graph A of graphs and each pose entry, and with
    with_second_moments, Σ_A M[w w′] = Σ_pose M[w w′] for every pair of pose entries w, w′ at knot
    points k and k + 1."""
    pose_copies = incoming_copies(pose_graph.edges, segment)
    for graph in graphs:
        copies = incoming_copies(graph.edges, segment)
        for k in range(n):
            for a in range(4):
                lhs = sum(c.scaled(c.variables.poses[k][a]) for c in copies)
                rhs = sum(c.scaled(c.variables.poses[k][a]) for c in pose_copies)
                prog.AddLinearEqualityConstraint(lhs - rhs == 0)
        if with_second_moments:
            _add_pose_second_moment_ties(prog, copies, pose_copies, n)


def _add_pose_second_moment_ties(
    prog: MathematicalProgram, copies: list[VertexCopy], reference: list[VertexCopy], n: int
) -> None:
    """Adds Σ M[w w′] over copies = Σ M[w w′] over reference for every pair of pose entries at
    knot points k and k + 1."""
    seen = set()
    for k in range(n - 1):
        for a in range(8):
            for b in range(a, 8):
                ka, kb = k + a // 4, k + b // 4
                key = (ka, a % 4, kb, b % 4)
                if key in seen:
                    continue
                seen.add(key)

                def moments(group: list[VertexCopy], sign: float) -> list[object | None]:
                    return [
                        None if (m := _scaled_second_moment(
                            c, c.variables.poses[ka][a % 4], c.variables.poses[kb][b % 4]
                        )) is None else sign * m
                        for c in group
                    ]

                if not _add_tie(prog, moments(copies, 1.0) + moments(reference, -1.0), "pose"):
                    _missed("pose")


def _add_summed_balance(
    prog: MathematicalProgram,
    segment: int,
    pose_graph: _Graph,
    graphs: list[_Graph],
    n: int,
    problem: VerticalPlaneProblem,
    with_second_moments: bool,
) -> None:
    """Adds the balance on the sums over every graph's copies: Σ_A G_A + Rᵀ m g = 0 and
    Σ_A γ_A = 0, with Rᵀ m g = −m g₀ (sin θ, cos θ) from the pose's copies. With
    with_second_moments, also the balance times every pose entry at knot points k and k + 1."""
    pose_copies = incoming_copies(pose_graph.edges, segment)
    copies = [c for graph in graphs for c in incoming_copies(graph.edges, segment)]
    weight = problem.mass * problem.gravity
    for k in range(n - 1):
        for row in range(2):
            gravity = sum(-weight * c.scaled(c.variables.poses[k][3 - row]) for c in pose_copies)
            forces = sum(c.scaled(c.variables.forces[k][row]) for c in copies)
            prog.AddLinearEqualityConstraint(forces + gravity == 0)
        torques = sum(c.scaled(c.variables.torques[k]) for c in copies)
        prog.AddLinearEqualityConstraint(torques == 0)
        if with_second_moments:
            _add_balance_times_pose(prog, copies, pose_copies, k, weight)


def _add_balance_times_pose(
    prog: MathematicalProgram,
    copies: list[VertexCopy],
    gravity_copies: list[VertexCopy],
    k: int,
    weight: float,
) -> None:
    """Adds Σ M[G w] + M[(Rᵀ m g) w] = 0 and Σ M[γ w] = 0 for every pose entry w at knot points k
    and k + 1, with G and γ of copies and the gravity from gravity_copies."""
    for kw in (k, k + 1):
        for a in range(4):
            for row in range(2):
                terms = [
                    _scaled_second_moment(c, c.variables.forces[k][row], c.variables.poses[kw][a])
                    for c in copies
                ]
                gravity = [
                    None if (m := _scaled_second_moment(
                        c, c.variables.poses[k][3 - row], c.variables.poses[kw][a]
                    )) is None else -weight * m
                    for c in gravity_copies
                ]
                if not _add_tie(prog, terms + gravity, "force"):
                    _missed("force")
            terms = [
                _scaled_second_moment(c, c.variables.torques[k], c.variables.poses[kw][a])
                for c in copies
            ]
            if not _add_tie(prog, terms, "torque"):
                _missed("torque")


def _tie_pose_second_moments_across_edges(prog: MathematicalProgram, edges: list[GraphEdge]) -> None:
    """Adds, on each edge between two segments, that the second moments of the pose at the shared
    instant agree between the edge's two copies. In a plan, an edge has flow 1 and both copies are
    lifts of the plan's pose, or flow 0 and both copies are 0."""
    for edge in edges:
        if edge.u is None or edge.v is None:
            continue
        for a in range(4):
            for b in range(a, 4):
                last = _scaled_second_moment(
                    edge.u, edge.u.variables.poses[-1][a], edge.u.variables.poses[-1][b]
                )
                first = _scaled_second_moment(
                    edge.v, edge.v.variables.poses[0][a], edge.v.variables.poses[0][b]
                )
                if not _add_tie(prog, [last, None if first is None else -first], "edge"):
                    _missed("edge")


def _faces_on_table_or_wall(state: Hashable) -> list[int]:
    if isinstance(state, ObjectState) and state.contact == TableContact.FLAT:
        return [state.index]
    if isinstance(state, WallState) and state.contact == WallContact.FACE:
        return [state.index]
    return []


def _add_exclusions(
    prog: MathematicalProgram,
    segment: int,
    table_graph: _Graph,
    other_graphs: list[_Graph],
    other_kinds: list[str],
) -> None:
    """Adds the exclusions of the module docstring for the segment."""
    contact_graphs = [table_graph] + [g for g, kind in zip(other_graphs, other_kinds) if kind == "wall"]
    finger_graphs = [g for g, kind in zip(other_graphs, other_kinds) if kind == "finger"]
    for graph in contact_graphs:
        for state, copies in incoming_copies_by_state(graph.edges, segment).items():
            faces = _faces_on_table_or_wall(state)
            if not faces:
                continue
            flow = sum(c.flow for c in copies)
            for finger_graph in finger_graphs:
                for finger_state, finger_copies in incoming_copies_by_state(
                    finger_graph.edges, segment
                ).items():
                    if finger_state.face_idx in faces:
                        prog.AddLinearConstraint(flow + sum(c.flow for c in finger_copies) <= 1)


def _add_pairs_with_table_states(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    table_graph: _Graph,
    other_graphs: list[_Graph],
    other_kinds: list[str],
    n: int,
    fixed: _FixedValues,
    with_second_moments: bool,
    options: SolverOptions,
    full: bool,
    tie_across_segments: bool = False,
) -> list[list[dict[tuple, VertexCopy]]]:
    """Adds a set per pair of a table state t and a state σ of each other graph, per segment, and
    returns them by graph and segment.

    The pair's program is σ's program with t's linear pose constraints and orientation added. A
    pair is left out when the table is beyond σ's finger face (t flat on that face), or when MOSEK
    reports its set infeasible. The pairs (t, ·) of one graph have weights summing to the flow into
    t and poses summing to t's copies' poses, and the pairs (·, σ) have weights summing to the flow
    into σ and their σ variables summing to σ's copies' variables. With second moments, the pairs'
    pose second moments sum to t's copies'.

    If full, the pair's program is that of _full_pair_program, its table entries of the pairs
    (t, ·) of one graph sum to t's copies' table entries, and the pairs of the first graph carry
    the table's cost.
    """
    cache: dict[tuple, StateProgram | None] = {}
    num_segments = len(table_graph.programs)
    all_pairs: list[list[dict[tuple, VertexCopy]]] = []
    for graph, kind in zip(other_graphs, other_kinds):
        graph_pairs = []
        for segment in range(num_segments):
            table_copies = incoming_copies_by_state(table_graph.edges, segment)
            other_copies = incoming_copies_by_state(graph.edges, segment)
            pairs: dict[tuple, VertexCopy] = {}
            for t in table_copies:
                for sigma in other_copies:
                    if kind == "finger" and sigma.face_idx in _faces_on_table_or_wall(t):
                        continue
                    key = (segment == 0, segment == num_segments - 1, id(graph), t, sigma)
                    if key not in cache:
                        if full:
                            program = _full_pair_program(
                                problem, t, sigma, graph, segment, fixed, n,
                                with_table_cost=graph is other_graphs[0],
                                with_second_moments=with_second_moments,
                                with_boundary_second_moments=tie_across_segments,
                            )
                        else:
                            program = _pair_program(
                                problem, t, graph.program_of(segment, sigma), n,
                                with_second_moments,
                            )
                        cache[key] = (
                            None if is_infeasible(program.convex_program, options) else program
                        )
                    if cache[key] is not None:
                        pairs[(t, sigma)] = add_pair(prog, segment, (t, sigma), cache[key])
            for t, copies in table_copies.items():
                t_pairs = [p for (pt, _), p in pairs.items() if pt == t]
                if full:
                    add_sum_equalities(
                        prog, t_pairs, lambda p: _all_entries(p.variables.table, n),
                        copies, lambda c: _all_entries(c.variables, n),
                    )
                    continue
                add_sum_equalities(
                    prog, t_pairs, lambda p: list(p.variables.poses.flatten()),
                    copies, lambda c: list(c.variables.poses.flatten()),
                )
                if with_second_moments:
                    _add_pose_second_moment_ties(prog, t_pairs, copies, n)
            for sigma, copies in other_copies.items():
                sigma_pairs = [p for (_, ps), p in pairs.items() if ps == sigma]
                add_sum_equalities(
                    prog, sigma_pairs,
                    lambda p: _all_entries(p.variables.other if full else p.variables, n),
                    copies, lambda c: _all_entries(c.variables, n),
                )
            graph_pairs.append(pairs)
        all_pairs.append(graph_pairs)
    return all_pairs


def _all_entries(variables: SetVariables, n: int) -> list[object]:
    """Returns the set's entries, listing a variable once."""
    entries = [
        e
        for k in range(n)
        for e in [*variables.poses[k], *variables.own[k], *variables.forces[k], variables.torques[k]]
    ]
    seen, unique = set(), []
    for e in entries:
        if isinstance(e, Variable):
            if e.get_id() in seen:
                continue
            seen.add(e.get_id())
        unique.append(e)
    return unique


def _pair_program(
    problem: VerticalPlaneProblem,
    table_state: ObjectState,
    program: tuple[MathematicalProgram, SetVariables],
    n: int,
    with_second_moments: bool,
    previous_table_state: ObjectState | None = None,
) -> StateProgram:
    """Returns the relaxation of a state's program with the table state's linear pose constraints
    and the orientation of a face on the table added, with the costs of the state's program. If
    previous_table_state is given, the first pose also meets its constraints."""
    prog, variables = program
    _add_table_pose_constraints(prog, problem, table_state, variables.poses)
    if previous_table_state is not None:
        _add_table_pose_constraints(prog, problem, previous_table_state, variables.poses[:1])
    return _relaxed((prog, variables), n, with_second_moments)


def _add_table_pose_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    table_state: ObjectState,
    poses: npt.NDArray[np.object_],
) -> None:
    """Adds the table state's linear pose constraints and the orientation of its face on the table
    to each of poses."""
    for pose in poses:
        add_object_pose_constraints(prog, problem, table_state, pose)
    if table_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        add_orientation_of_face_on_table(prog, problem, table_state.index, poses)


class PairVariables(NamedTuple):
    """The variables of a pair of a table state and a state of another contact: the table's and the
    other contact's set variables on shared poses, and the summed wrench (H, η) in B of the
    contacts other than these two, 0 at the last knot point."""

    table: SetVariables
    other: SetVariables
    rest_forces: npt.NDArray[np.object_]
    rest_torques: npt.NDArray[np.object_]
    second_moments: dict[tuple[int, int], tuple[npt.NDArray[np.object_], npt.NDArray[np.float64]]]


def _full_pair_program(
    problem: VerticalPlaneProblem,
    table_state: ObjectState,
    sigma: Hashable,
    graph: _Graph,
    segment: int,
    fixed: _FixedValues,
    n: int,
    with_table_cost: bool,
    previous_table_state: ObjectState | None = None,
    with_second_moments: bool = False,
    with_boundary_second_moments: bool = False,
) -> StateProgram:
    """Returns the relaxation of the joint program of a table state and a state σ of another
    contact over a segment, with its costs removed and returned.

    The program holds the table state's program, with its cost and the box's motion cost if
    with_table_cost, σ's program on
    the same poses, the summed wrench (H, η) of the other contacts with the bounds of the fingers'
    and the wall's wrenches, or H = 0 and η = 0 when there are no other contacts, and the balance G_T + G_σ + H + Rᵀ m g = 0, γ_T + γ_σ + η = 0.

    If previous_table_state is given, the first pose also meets its pose constraints and the
    orientation of its face on the table. With with_second_moments, the variables hold the second
    moments of _full_pair_second_moment_pairs.

    Argument. In a plan with these two states, H and η are the summed wrench of the other contacts
    in the plan, which meet the bounds, and the plan's point meets every constraint.
    """
    prog = MathematicalProgram()
    poses = _new_poses(prog, problem, n, *fixed.pose(segment))
    if previous_table_state is not None:
        _add_table_pose_constraints(prog, problem, previous_table_state, poses[:1])
    table = _add_table_contact(prog, problem, table_state, poses, with_cost=with_table_cost)
    if with_table_cost:
        _add_motion_cost(prog, problem, poses)
    other = graph.add_contact(prog, segment, sigma, poses)
    num_other_contacts = problem.num_fingers + int(problem.wall is not None) - 1
    rest_bound = problem.num_fingers * FORCE_COMPONENT_BOUND + 4 * TABLE_FORCE_COMPONENT_BOUND
    wall_model: list[list[object]] = [[] for _ in range(n)]
    if num_other_contacts == 0:
        rest_forces, rest_torques = _no_wrench(n)
    else:
        rest_forces, rest_torques = _new_wrench(
            prog, n, rest_bound, 2 * problem.workspace_half_width * rest_bound
        )
        if WALL_MODEL_IN_FINGER_PAIRS and problem.wall is not None and other.finger_positions is not None:
            wall_model = _add_wall_model_in_rest(prog, problem, poses, rest_forces, rest_torques)
    weight = problem.mass * problem.gravity
    for k in range(n - 1):
        gravity = -weight * np.array([poses[k][3], poses[k][2]])
        total = table.forces[k] + other.forces[k] + rest_forces[k] + gravity
        for row in range(2):
            prog.AddLinearEqualityConstraint(total[row] == 0)
        prog.AddLinearEqualityConstraint(
            table.torques[k] + other.torques[k] + rest_torques[k] == 0
        )
    variables = PairVariables(table, other, rest_forces, rest_torques, {})

    def entries(k: int) -> list[object]:
        return [
            *poses[k],
            *table.own[k],
            *table.forces[k],
            table.torques[k],
            *other.own[k],
            *other.forces[k],
            other.torques[k],
            *rest_forces[k],
            rest_torques[k],
            *wall_model[k],
        ]

    pairs = _full_pair_second_moment_pairs(variables, n) if with_second_moments else []
    if with_boundary_second_moments:
        pairs += _boundary_products(variables, 0) + _boundary_products(variables, n - 1)
    return _relaxed_with_entries(prog, variables, entries, n, pairs)


WALL_MODEL_IN_FINGER_PAIRS = False


def _add_wall_model_in_rest(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    poses: npt.NDArray[np.object_],
    rest_forces: npt.NDArray[np.object_],
    rest_torques: npt.NDArray[np.object_],
) -> list[list[object]]:
    """Adds, in a finger's pair, a wall model without states to the rest wrench (H, η), and returns
    its new variables per knot point.

    At each knot point k = 0, …, n − 2, every corner c gets a force λ_c = (λ_x, λ_z) in W with
    λ_x ≤ 0, |λ_z| ≤ −μ_w λ_x and λ_x (x_w − (p + R c)_x) = 0, so it pushes only when the corner is
    at the wall. Then (H, η) = (Rᵀ Σ_c λ_c, Σ_c c × (Rᵀ λ_c)) + (H′, η′), where (H′, η′) is the other
    fingers' summed wrench, bounded, and 0 with one finger.

    Argument. In a plan, the wall's forces act at corners against the wall, each in the friction
    cone (a sliding force lies on the cone's edge), so they meet these constraints, and H′ and η′
    are the other fingers' wrench.
    """
    n = len(poses)
    wall_forces, wall_torques = _new_wrench(
        prog, n, 8 * TABLE_FORCE_COMPONENT_BOUND,
        2 * problem.workspace_half_width * 8 * TABLE_FORCE_COMPONENT_BOUND,
    )
    entries: list[list[object]] = [[] for _ in range(n)]
    for k in range(n - 1):
        corner_forces = []
        for c, corner in enumerate(problem.object_vertices):
            lam = prog.NewContinuousVariables(2, f"lambda_wall_model_{k}_{c}")
            _add_wall_force_constraints(prog, problem.wall.friction_coeff, 0, lam)
            gap = problem.wall.x - _corner_in_world(poses[k], corner)[0]
            prog.AddConstraint(lam[0] * gap == 0)
            corner_forces.append((corner, lam))
            entries[k] += list(lam)
        _add_wrench_equalities(prog, poses[k], wall_forces[k], wall_torques[k], corner_forces, None)
        entries[k] += [*wall_forces[k], wall_torques[k]]
        if problem.num_fingers == 1:
            for row in range(2):
                prog.AddLinearEqualityConstraint(rest_forces[k][row] - wall_forces[k][row] == 0)
            prog.AddLinearEqualityConstraint(rest_torques[k] - wall_torques[k] == 0)
    return entries


def _boundary_entries(variables: PairVariables, k: int) -> list[object]:
    """Returns the pair's entries that consecutive segments share at knot point k: the pose, and
    the finger's position when the pair's other contact is a finger."""
    positions = variables.other.finger_positions
    return [*variables.table.poses[k], *([] if positions is None else positions[k])]


def _boundary_products(variables: PairVariables, k: int) -> list[tuple[Variable, Variable]]:
    """Returns the pairs (eₐ, e_b), a ≤ b, of the decision variables among _boundary_entries."""
    entries = [e for e in _boundary_entries(variables, k) if isinstance(e, Variable)]
    return [(u, v) for a, u in enumerate(entries) for v in entries[a:]]


def _tie_second_moments_across_segments(
    prog: MathematicalProgram, pairs: list[list[dict[tuple, VertexCopy]]], n: int
) -> None:
    """Adds, for each graph and each two consecutive segments s and s + 1, and each product of two
    of _boundary_entries, that the scaled second moments summed over the graph's pairs of s at the
    last knot point equal those summed over its pairs of s + 1 at the first knot point.

    A product is left out when a pair has no second moment for it.

    Argument. In a plan, each graph has one pair of weight 1 in each segment, holding the lift of
    the plan's point, and the others are 0. Both sums then read the product of the plan's values at
    the instant the two segments share.
    """
    for graph_pairs in pairs:
        for segment_pairs, next_pairs in zip(graph_pairs[:-1], graph_pairs[1:]):
            last_pairs, first_pairs = list(segment_pairs.values()), list(next_pairs.values())
            if not last_pairs or not first_pairs:
                continue
            size = len(_boundary_entries(last_pairs[0].variables, n - 1))

            def summed(group: list[VertexCopy], k: int, a: int, b: int) -> object | None:
                terms = [
                    _scaled_second_moment(
                        p, _boundary_entries(p.variables, k)[a], _boundary_entries(p.variables, k)[b]
                    )
                    for p in group
                ]
                return None if any(t is None for t in terms) else sum(terms)

            for a in range(size):
                for b in range(a, size):
                    last = summed(last_pairs, n - 1, a, b)
                    first = summed(first_pairs, 0, a, b)
                    if last is None or first is None:
                        _missed("across segments")
                        continue
                    _add_tie(prog, [last, -1.0 * first], "across segments")


def _table_side_entries(variables: PairVariables, k: int) -> list[object]:
    """Returns the pair's entries at knot point k that every pair with the same table state holds:
    the pose, the table forces and the table's wrench."""
    table = variables.table
    return [*table.poses[k], *table.own[k], *table.forces[k], table.torques[k]]


def _full_pair_second_moment_pairs(
    variables: PairVariables, n: int
) -> list[tuple[Variable, Variable]]:
    """Returns, for k = 0, …, n − 2, the pairs of table-side entries at k and k + 1, and the pairs
    of an entry of the rest wrench or of the other contact's wrench at k with a table-side entry at
    k or k + 1, among decision variables."""
    pairs: dict[tuple[int, int], tuple[Variable, Variable]] = {}

    def add(u: object, v: object) -> None:
        if isinstance(u, Variable) and isinstance(v, Variable):
            pairs.setdefault(tuple(sorted((u.get_id(), v.get_id()))), (u, v))

    for k in range(n - 1):
        side = _table_side_entries(variables, k) + _table_side_entries(variables, k + 1)
        for a, u in enumerate(side):
            for v in side[a:]:
                add(u, v)
        wrenches = [
            *variables.rest_forces[k],
            variables.rest_torques[k],
            *variables.other.forces[k],
            variables.other.torques[k],
        ]
        for w in wrenches:
            for u in side:
                add(w, u)
    return list(pairs.values())


def _relaxed_with_entries(
    prog: MathematicalProgram,
    variables: object,
    entries: Callable[[int], list[object]],
    n: int,
    pairs: list[tuple[Variable, Variable]],
) -> StateProgram:
    """Returns the equality coordinates relaxation of prog with one moment matrix per pair of
    consecutive knot points over entries(k) and entries(k + 1), with its costs removed and
    returned. The variables get the field second_moments for the given pairs, when they have
    one."""
    groups = []
    for k in range(n - 1):
        unique: dict[int, Variable] = {}
        for e in entries(k) + entries(k + 1):
            if isinstance(e, Variable):
                unique.setdefault(e.get_id(), e)
        groups.append(Variables(list(unique.values())))
    relaxation, forms = make_relaxation_with_second_moments(prog, groups, pairs)
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    second_moments = {
        (u.get_id(), v.get_id()): form for (u, v), form in zip(pairs, forms) if form is not None
    }
    return StateProgram(variables._replace(second_moments=second_moments), relaxation, costs)


def _add_rest_ties(
    prog: MathematicalProgram,
    segment: int,
    table_graph: _Graph,
    pairs: list[list[dict[tuple, VertexCopy]]],
    n: int,
) -> None:
    """Adds, for each table state t, graph A and knot point k = 0, …, n − 2, that the rest wrench
    (H, η) summed over the pairs (t, ·) of A equals the wrench of the other contacts summed over
    the pairs (t, ·) of every other graph.

    Argument. In a plan with table state t*, each graph has one pair (t*, σ) of weight 1 holding
    the lift of the plan's point, so both sides read the plan's summed wrench of the contacts
    other than the table and A. For t ≠ t*, both sides are 0.
    """
    for t in incoming_copies_by_state(table_graph.edges, segment):
        per_graph = [
            [p for (pt, _), p in graph_pairs[segment].items() if pt == t] for graph_pairs in pairs
        ]
        for a, a_pairs in enumerate(per_graph):
            others = [p for b, b_pairs in enumerate(per_graph) if b != a for p in b_pairs]
            for k in range(n - 1):
                for row in range(2):
                    rest = sum(p.scaled(p.variables.rest_forces[k][row]) for p in a_pairs)
                    other = sum(p.scaled(p.variables.other.forces[k][row]) for p in others)
                    _add_tie(prog, [rest, -other if not isinstance(other, int) else 0.0], "rest")
                rest = sum(p.scaled(p.variables.rest_torques[k]) for p in a_pairs)
                other = sum(p.scaled(p.variables.other.torques[k]) for p in others)
                _add_tie(prog, [rest, -other if not isinstance(other, int) else 0.0], "rest")


def _add_second_moment_ties_of_full_pairs(
    prog: MathematicalProgram,
    segment: int,
    table_graph: _Graph,
    pairs: list[list[dict[tuple, VertexCopy]]],
    n: int,
) -> None:
    """Adds, for each table state t, knot point k = 0, …, n − 2 and table-side entries u, v at k
    or k + 1, with Σ_A the sum over the pairs (t, ·) of graph A of their scaled second moments:

        Σ_A M[u v] = Σ_B M[u v]                          for graphs A ≠ B
        Σ_A M[H_A u] = Σ_{B ≠ A} Σ_B M[G_B u]            for every graph A

    where H_A is the rest wrench in A's pairs and G_B the wrench of B's contact, for each entry of
    the force and the torque.

    Argument. In a plan with table state t*, each graph has one pair (t*, σ) of weight 1 holding
    the lift of the plan's point, and the others are 0. So the first ties read u v = u v, and the
    second H u = Σ_B G_B u, which holds since H is the summed wrench of the other contacts.
    """
    for t in incoming_copies_by_state(table_graph.edges, segment):
        per_graph = [
            [p for (pt, _), p in graph_pairs[segment].items() if pt == t] for graph_pairs in pairs
        ]
        if len(per_graph) < 2 or any(not family for family in per_graph):
            continue
        for k in range(n - 1):
            num_side = len(_table_side_entries(per_graph[0][0].variables, k)) + len(
                _table_side_entries(per_graph[0][0].variables, k + 1)
            )

            def side(p: VertexCopy, i: int) -> object:
                entries = _table_side_entries(p.variables, k) + _table_side_entries(
                    p.variables, k + 1
                )
                return entries[i]

            def summed(family: list[VertexCopy], u_of, v_of) -> object | None:
                terms = [_scaled_second_moment(p, u_of(p), v_of(p)) for p in family]
                return None if any(m is None for m in terms) else sum(terms)

            for i in range(num_side):
                for i2 in range(i, num_side):
                    reference = summed(per_graph[0], lambda p: side(p, i), lambda p: side(p, i2))
                    for family in per_graph[1:]:
                        other = summed(family, lambda p: side(p, i), lambda p: side(p, i2))
                        if reference is None or other is None:
                            _missed("table side")
                            continue
                        if not _add_tie(prog, [reference, -1.0 * other], "table side"):
                            _missed("table side")
                for a, family in enumerate(per_graph):
                    others = [p for b, f in enumerate(per_graph) if b != a for p in f]
                    for rest_of, wrench_of in [
                        (lambda p, r=r: p.variables.rest_forces[k][r],
                         lambda p, r=r: p.variables.other.forces[k][r])
                        for r in range(2)
                    ] + [(lambda p: p.variables.rest_torques[k],
                          lambda p: p.variables.other.torques[k])]:
                        rest = summed(family, rest_of, lambda p: side(p, i))
                        wrench = summed(others, wrench_of, lambda p: side(p, i))
                        if rest is None or wrench is None:
                            _missed("rest")
                            continue
                        if not _add_tie(prog, [rest, -1.0 * wrench], "rest"):
                            _missed("rest")


def _add_transition_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segment: int,
    table_graph: _Graph,
    graph: _Graph,
    segment_pairs: dict[tuple, object],
    n: int,
    fixed: _FixedValues,
    full: bool,
    options: SolverOptions,
) -> None:
    """Adds, for each table edge from t in segment − 1 to t′ ≠ t in the segment, that the flows of
    the edges into t′ whose allowed states lie in A(t, t′) sum to at most the weights
    segment_pairs[(t′, σ)], σ ∈ A(t, t′), of the graph: the weights of the pairs (t′, σ), or,
    without pairs, the flows into σ's vertex.

    σ is in A(t, t′) when MOSEK does not report infeasible the pair program of (t′, σ), of
    _full_pair_program if full and of _pair_program otherwise, with the first pose also meeting
    t's pose constraints and orientation.

    Argument. In a plan from t to t′, the segment's first pose is the previous segment's last pose,
    so it meets t's constraints, and the plan's point is feasible for that program. So the plan's
    σ is in A(t, t′), the plan's edge has flow 1 and its pair weight 1. For a constraint whose set
    contains A(t, t′), both sides are 1. For any other, the left side is 0.
    """
    states = {sigma for (_, sigma) in segment_pairs}

    def allowed(t: ObjectState, next_t: ObjectState) -> frozenset:
        def allows(sigma: Hashable) -> bool:
            key = (t, next_t, sigma, segment == len(table_graph.programs) - 1, id(graph))
            if key not in _TRANSITION_VERDICTS:
                if full:
                    program = _full_pair_program(
                        problem, next_t, sigma, graph, segment, fixed, n, False, t
                    )
                else:
                    program = _pair_program(
                        problem, next_t, graph.program_of(segment, sigma), n, False, t
                    )
                _TRANSITION_VERDICTS[key] = not is_infeasible(program.convex_program, options)
            return _TRANSITION_VERDICTS[key]

        return frozenset(
            sigma for sigma in states if (next_t, sigma) in segment_pairs and allows(sigma)
        )

    edges_by_allowed: dict[tuple, list[GraphEdge]] = {}
    for edge in table_graph.edges:
        if edge.u is None or edge.v is None or edge.v.segment != segment:
            continue
        t, next_t = edge.u.state, edge.v.state
        if t == next_t:
            continue
        edges_by_allowed.setdefault((next_t, allowed(t, next_t)), []).append(edge)
    for next_t, allowed_states in edges_by_allowed:
        covered = [
            edge
            for (other_t, other_allowed), edges in edges_by_allowed.items()
            if other_t == next_t and other_allowed <= allowed_states
            for edge in edges
        ]
        prog.AddLinearConstraint(
            sum(edge.phi for edge in covered)
            - sum(segment_pairs[(next_t, sigma)] for sigma in allowed_states)
            <= 0
        )


_TRANSITION_VERDICTS: dict[tuple, bool] = {}


def _add_balance_per_table_state(
    prog: MathematicalProgram,
    segment: int,
    table_graph: _Graph,
    pairs: list[list[dict[tuple, VertexCopy]]],
    n: int,
    problem: VerticalPlaneProblem,
    with_second_moments: bool,
) -> None:
    """Adds, per table state t, the balance on the copies of t and the pairs (t, ·)."""
    weight = problem.mass * problem.gravity
    for t, copies in incoming_copies_by_state(table_graph.edges, segment).items():
        t_pairs = [p for graph_pairs in pairs for (pt, _), p in graph_pairs[segment].items() if pt == t]
        holders = copies + t_pairs
        for k in range(n - 1):
            for row in range(2):
                gravity = sum(-weight * c.scaled(c.variables.poses[k][3 - row]) for c in copies)
                forces = sum(c.scaled(c.variables.forces[k][row]) for c in holders)
                prog.AddLinearEqualityConstraint(forces + gravity == 0)
            torques = sum(c.scaled(c.variables.torques[k]) for c in holders)
            prog.AddLinearEqualityConstraint(torques == 0)
            if with_second_moments:
                _add_balance_times_pose(prog, holders, copies, k, weight)


def _paths_to_round(
    table_graph: _Graph,
    other_graphs: list[_Graph],
    result: MathematicalProgramResult,
    num_sampled_paths: int,
) -> list[tuple[list[VertexCopy], list[list[VertexCopy]]]]:
    """Returns the table's path and the other graphs' paths of the sequences to round: the largest
    flow in each graph, then up to num_sampled_paths walks sampled from the flows."""
    rng = np.random.default_rng(0)
    graphs = [table_graph] + other_graphs
    found = [[follow_largest_flow(g.edges, result) for g in graphs]]
    seen = {tuple(tuple(c.state for c in path) for path in found[0])}
    for _ in range(10 * num_sampled_paths):
        if len(found) > num_sampled_paths:
            break
        paths = [sample_path(g.edges, result, rng) for g in graphs]
        key = tuple(tuple(c.state for c in path) for path in paths)
        if key not in seen:
            seen.add(key)
            found.append(paths)
    return [(paths[0], paths[1:]) for paths in found]


def _round(
    problem: VerticalPlaneProblem,
    is_largest_flow: bool,
    table_path: list[VertexCopy],
    wall_path: list[VertexCopy] | None,
    finger_paths: list[list[VertexCopy]],
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    num_mosek_threads: int,
) -> RoundingCandidate:
    """Solves the restriction to the paths' states, then SNOPT from its first moments."""
    object_states = []
    for s, table_copy in enumerate(table_path):
        t = table_copy.state
        w = _NO_WALL_CONTACT if wall_path is None else wall_path[s].state
        object_states.append(ObjectState(t.contact, t.index, t.sliding, w.contact, w.index, w.sliding))
    finger_states = [tuple(path[s].state for path in finger_paths) for s in range(len(table_path))]
    args = (
        problem,
        object_states,
        finger_states,
        n,
        _pose_values(initial_pose),
        initial_finger_positions,
        _pose_values(target_pose),
    )
    restriction = solve_state_sequence_restriction(
        *args, RelaxationMethod.EQUALITY_COORDINATES, num_mosek_threads
    )
    rounded = solve_state_sequence_with_snopt(*args, restriction.knot_points)
    return RoundingCandidate(is_largest_flow, object_states, finger_states, restriction, rounded)


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


class TableAndWallVariables(NamedTuple):
    """The variables of a set of a table state and a wall state, and optionally a finger state, on
    shared poses: the table's, the wall's and the finger's set variables, and the summed wrench
    (H, η) in B of the fingers not in the set, 0 at the last knot point."""

    table: SetVariables
    wall: SetVariables
    finger: SetVariables | None
    rest_forces: npt.NDArray[np.object_]
    rest_torques: npt.NDArray[np.object_]
    second_moments: dict[tuple[int, int], tuple[npt.NDArray[np.object_], npt.NDArray[np.float64]]]


def _add_wall_pose_constraints(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    state: WallState,
    poses: npt.NDArray[np.object_],
) -> None:
    """Adds the wall state's corners at x = x_w and the orientation of its face against the wall to
    each of poses."""
    for pose in poses:
        for c in _corners_against_wall(problem, state):
            corner_W = _corner_in_world(pose, problem.object_vertices[c])
            prog.AddLinearEqualityConstraint(corner_W[0] == problem.wall.x)
    if state.contact == WallContact.FACE:
        add_orientation_of_face_against_wall(prog, problem, state.index, poses)


def _table_and_wall_program(
    problem: VerticalPlaneProblem,
    table_state: ObjectState,
    wall_state: WallState,
    segment: int,
    fixed: _FixedValues,
    n: int,
    finger_graph: _Graph | None = None,
    finger_state: FingerState | None = None,
    previous_table_state: ObjectState | None = None,
    previous_wall_state: WallState | None = None,
    with_boundary_second_moments: bool = False,
) -> StateProgram:
    """Returns the relaxation of the joint program of a table state, a wall state and, if given, a
    finger state over a segment, with its costs removed and returned.

    The program holds the table's and the wall's programs on shared poses, the finger's program if
    given, the summed wrench (H, η) of the fingers not in the set, bounded by their number times the
    bounds of a finger's wrench, and the balance G_T + G_W + G_σ + H + Rᵀ m g = 0,
    γ_T + γ_W + γ_σ + η = 0. Without a finger, it also holds the costs of the table and the wall
    and the box's motion cost. With a finger, it holds the finger's cost only. If given, the first
    pose also meets the constraints of the previous table state or wall state. With
    with_boundary_second_moments, the variables hold the second moments of the products of the
    pose's and the finger's position's entries at the first and the last knot point.

    Argument. In a plan with these states, H and η are the other fingers' summed wrench, within the
    bounds, and the plan's point meets every constraint.
    """
    prog = MathematicalProgram()
    poses = _new_poses(prog, problem, n, *fixed.pose(segment))
    if previous_table_state is not None:
        _add_table_pose_constraints(prog, problem, previous_table_state, poses[:1])
    if previous_wall_state is not None:
        _add_wall_pose_constraints(prog, problem, previous_wall_state, poses[:1])
    with_box_costs = finger_state is None
    table = _add_table_contact(prog, problem, table_state, poses, with_cost=with_box_costs)
    wall = _add_wall_contact(prog, problem, wall_state, poses, with_cost=with_box_costs)
    if with_box_costs:
        _add_motion_cost(prog, problem, poses)
    finger = None
    if finger_state is not None:
        finger = finger_graph.add_contact(prog, segment, finger_state, poses)
    num_rest_fingers = problem.num_fingers - (0 if finger_state is None else 1)
    if num_rest_fingers == 0:
        rest_forces, rest_torques = _no_wrench(n)
    else:
        bound = num_rest_fingers * FORCE_COMPONENT_BOUND
        rest_forces, rest_torques = _new_wrench(
            prog, n, bound, 2 * problem.workspace_half_width * bound
        )
    weight = problem.mass * problem.gravity
    parts = [table, wall] + ([finger] if finger is not None else [])
    for k in range(n - 1):
        gravity = -weight * np.array([poses[k][3], poses[k][2]])
        total = sum(part.forces[k] for part in parts) + rest_forces[k] + gravity
        for row in range(2):
            prog.AddLinearEqualityConstraint(total[row] == 0)
        prog.AddLinearEqualityConstraint(
            sum(part.torques[k] for part in parts) + rest_torques[k] == 0
        )
    variables = TableAndWallVariables(table, wall, finger, rest_forces, rest_torques, {})

    def entries(k: int) -> list[object]:
        return [
            *poses[k],
            *[e for part in parts for e in [*part.own[k], *part.forces[k], part.torques[k]]],
            *rest_forces[k],
            rest_torques[k],
        ]

    pairs = []
    if with_boundary_second_moments:
        for k in (0, n - 1):
            boundary = [
                e for e in _table_and_wall_boundary_entries(variables, k) if isinstance(e, Variable)
            ]
            pairs += [(u, v) for a, u in enumerate(boundary) for v in boundary[a:]]
    return _relaxed_with_entries(prog, variables, entries, n, pairs)


def _table_and_wall_boundary_entries(variables: TableAndWallVariables, k: int) -> list[object]:
    """Returns the set's entries that consecutive segments share at knot point k: the pose, and the
    finger's position when the set has a finger."""
    finger = variables.finger
    return [*variables.table.poses[k], *([] if finger is None else finger.finger_positions[k])]


def _table_and_wall_entries(variables: TableAndWallVariables, n: int) -> list[object]:
    """Returns the entries of the table's and the wall's programs in the set, listing a variable
    once."""
    wall = variables.wall
    wall_entries = [
        e for k in range(n) for e in [*wall.own[k], *wall.forces[k], wall.torques[k]]
    ]
    return _all_entries(variables.table, n) + wall_entries


def _add_table_and_wall_sets(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    table_graph: _Graph,
    wall_graph: _Graph,
    finger_graphs: list[_Graph],
    n: int,
    fixed: _FixedValues,
    options: SolverOptions,
    tie_across_segments: bool,
) -> list[int]:
    """Adds, per segment, a set per pair (t, w) of a table state and a wall state, and per finger a
    set per triple (t, w, σ) with a finger state σ, and returns the number of added sets per
    segment, which is |T| |W| (1 + J |Σ|) at most for J fingers.

    - The sets (t, w) have weights summing to the flow into t over w and into w over t, and their
      table entries, and wall entries, sum to t's, and w's, copies' entries.
    - For each finger, the sets (t, w, ·) have weights summing to the weight of (t, w) and table
      and wall entries summing to its entries, and the sets (·, ·, σ) have weights and finger
      entries summing to the flow into σ and σ's copies' entries.
    - In each set (t, w), the fingers' summed wrench H equals the fingers' wrenches summed over the
      sets (t, w, ·) of every finger. In finger j's sets (t, w, ·), H summed equals the other
      fingers' wrenches summed over their sets (t, w, ·).
    - Each table edge and each wall edge gets the transition constraint of
      _add_edge_transition_constraints, with the sets (t, w, σ) of each finger as pairs. A key
      (w, σ) of a table edge from t to t′ is allowed when the set (t′, w), with the first pose
      also meeting t's constraints, may hold a plan's point, and, if σ is in contact, the same
      holds for the set (t′, w, σ). A key (t, σ) of a wall edge from w to w′ is allowed when the
      set (t, w′), with the first pose also meeting w's constraints, may hold a plan's point. Every
      plan's set holds the plan's point, so its key is allowed. Allowing more keys only weakens the
      constraint.
    - With tie_across_segments, the ties of _tie_second_moments_across_segments hold for the sets
      (t, w) on the pose, and for each finger's sets (t, w, σ) on the pose and the finger's
      position.

    A triple is left out when the table or the wall is beyond σ's face. A set is left out when
    MOSEK reports it infeasible.

    Argument. In a plan with states (t*, w*, σ*ⱼ) in the segment, the set (t*, w*) and the sets
    (t*, w*, σ*ⱼ) have weight 1 and hold the lift of the plan's point, and every other set is 0. So
    every sum reads the plan's flows and values, and each wrench tie reads the plan's summed
    finger wrench.
    """
    num_segments = len(table_graph.programs)
    last = num_segments - 1
    cache: dict[tuple, StateProgram | None] = {}

    def cached(key: tuple, build: Callable[[], StateProgram]) -> StateProgram | None:
        if key not in cache:
            program = build()
            cache[key] = None if is_infeasible(program.convex_program, options) else program
        return cache[key]

    def allows_set(
        segment: int,
        t: ObjectState,
        w: WallState,
        previous_t: ObjectState | None,
        previous_w: WallState | None,
    ) -> bool:
        """Returns whether the set (t, w) with the first pose also meeting the previous table or
        wall state's constraints may hold a plan's point: its linear pose constraints have a
        solution and MOSEK does not report its relaxation infeasible."""
        if not _has_compatible_pose(problem, t, w, options, previous_t, previous_w):
            return False
        return cached(
            ("set transition", t, w, previous_t, previous_w),
            lambda: _table_and_wall_program(
                problem, t, w, check_segment, fixed, n,
                previous_table_state=previous_t, previous_wall_state=previous_w,
            ),
        ) is not None

    # Transition checks use the programs of segment 1, which fix no pose unless it is the last
    # segment. A check without the last pose fixed allows at least the keys of one with it.
    check_segment = 1
    hubs_by_segment: list[dict] = []
    triples_by_finger: list[list[dict]] = [[] for _ in finger_graphs]
    counts = []
    for segment in range(num_segments):
        ends = (segment == 0, segment == last)
        table_copies = incoming_copies_by_state(table_graph.edges, segment)
        wall_copies = incoming_copies_by_state(wall_graph.edges, segment)
        hubs: dict[tuple, VertexCopy] = {}
        for t in table_copies:
            for w in wall_copies:
                if not _has_compatible_pose(problem, t, w, options):
                    continue
                program = cached(
                    (*ends, "hub", t, w),
                    lambda: _table_and_wall_program(
                        problem, t, w, segment, fixed, n,
                        with_boundary_second_moments=tie_across_segments,
                    ),
                )
                if program is not None:
                    hubs[(t, w)] = add_pair(prog, segment, (t, w), program)
        for t, copies in table_copies.items():
            add_sum_equalities(
                prog, [h for (ht, _), h in hubs.items() if ht == t],
                lambda h: _all_entries(h.variables.table, n),
                copies, lambda c: _all_entries(c.variables, n),
            )
        for w, copies in wall_copies.items():
            add_sum_equalities(
                prog, [h for (_, hw), h in hubs.items() if hw == w],
                lambda h: _all_entries(h.variables.wall, n),
                copies, lambda c: _all_entries(c.variables, n),
            )
        count = len(hubs)
        for j, finger_graph in enumerate(finger_graphs):
            finger_copies = incoming_copies_by_state(finger_graph.edges, segment)
            triples: dict[tuple, VertexCopy] = {}
            for t, w in hubs:
                for sigma in finger_copies:
                    if sigma.face_idx in _faces_on_table_or_wall(t) + _faces_on_table_or_wall(w):
                        continue
                    program = cached(
                        (*ends, "triple", j if segment == 0 else None, t, w, sigma),
                        lambda: _table_and_wall_program(
                            problem, t, w, segment, fixed, n, finger_graph, sigma,
                            with_boundary_second_moments=tie_across_segments,
                        ),
                    )
                    if program is not None:
                        triples[(t, w, sigma)] = add_pair(prog, segment, (t, w, sigma), program)
            for (t, w), hub in hubs.items():
                add_sum_equalities(
                    prog, [p for (pt, pw, _), p in triples.items() if (pt, pw) == (t, w)],
                    lambda p: _table_and_wall_entries(p.variables, n),
                    [hub], lambda h: _table_and_wall_entries(h.variables, n),
                )
            for sigma, copies in finger_copies.items():
                add_sum_equalities(
                    prog, [p for (_, _, ps), p in triples.items() if ps == sigma],
                    lambda p: _all_entries(p.variables.finger, n),
                    copies, lambda c: _all_entries(c.variables, n),
                )
            triples_by_finger[j].append(triples)
            count += len(triples)
        hubs_by_segment.append(hubs)
        counts.append(count)
        _add_finger_wrench_ties(prog, hubs, [f[segment] for f in triples_by_finger], n)
        if segment > 0:
            for j, finger_graph in enumerate(finger_graphs):
                triples = triples_by_finger[j][segment]

                def allows_table(t, next_t, key, segment=segment, finger_graph=finger_graph):
                    w, sigma = key
                    if not allows_set(segment, next_t, w, t, None):
                        return False
                    if not sigma.is_contact:
                        return True
                    return cached(
                        ("table transition", t, next_t, w, sigma),
                        lambda: _table_and_wall_program(
                            problem, next_t, w, check_segment, fixed, n, finger_graph, sigma,
                            previous_table_state=t,
                        ),
                    ) is not None

                def allows_wall(w, next_w, key, segment=segment):
                    t, _ = key
                    return allows_set(segment, t, next_w, None, w)

                _add_edge_transition_constraints(
                    prog, table_graph.edges, segment,
                    {(t, (w, sigma)): p.flow for (t, w, sigma), p in triples.items()},
                    allows_table,
                )
                _add_edge_transition_constraints(
                    prog, wall_graph.edges, segment,
                    {(w, (t, sigma)): p.flow for (t, w, sigma), p in triples.items()},
                    allows_wall,
                )
    if tie_across_segments:
        _tie_boundary_second_moments(
            prog, hubs_by_segment, _table_and_wall_boundary_entries, n
        )
        for triples in triples_by_finger:
            _tie_boundary_second_moments(prog, triples, _table_and_wall_boundary_entries, n)
    return counts


def _add_finger_wrench_ties(
    prog: MathematicalProgram,
    hubs: dict[tuple, VertexCopy],
    triples_by_finger: list[dict[tuple, VertexCopy]],
    n: int,
) -> None:
    """Adds, for each set (t, w) and knot point k = 0, …, n − 2, that its H equals the fingers'
    wrenches summed over every finger's sets (t, w, ·), and that in finger j's sets (t, w, ·), H
    summed equals the other fingers' wrenches summed over their sets (t, w, ·)."""
    for key, hub in hubs.items():
        per_finger = [
            [p for (t, w, _), p in triples.items() if (t, w) == key] for triples in triples_by_finger
        ]
        for k in range(n - 1):
            entries = [
                (lambda v, r=r: v.rest_forces[k][r], lambda v, r=r: v.finger.forces[k][r])
                for r in range(2)
            ] + [(lambda v: v.rest_torques[k], lambda v: v.finger.torques[k])]
            for rest_of, wrench_of in entries:
                fingers = sum(p.scaled(wrench_of(p.variables)) for f in per_finger for p in f)
                _add_tie(prog, [hub.scaled(rest_of(hub.variables)), -1.0 * fingers], "hub rest")
                for j, family in enumerate(per_finger):
                    others = sum(
                        p.scaled(wrench_of(p.variables))
                        for i, f in enumerate(per_finger) if i != j for p in f
                    )
                    rest = sum(p.scaled(rest_of(p.variables)) for p in family)
                    _add_tie(prog, [rest, -1.0 * others], "triple rest")


def _add_edge_transition_constraints(
    prog: MathematicalProgram,
    edges: list[GraphEdge],
    segment: int,
    weights: dict[tuple, object],
    allows: Callable[[Hashable, Hashable, Hashable], bool],
) -> None:
    """Adds, for each edge from state s in segment − 1 to s′ ≠ s in the segment, that the flows of
    the edges into s′ whose allowed keys lie in A(s, s′) sum to at most Σ weights[(s′, key)] over
    key ∈ A(s, s′), where key ∈ A(s, s′) when allows(s, s′, key).

    Argument. As for _add_transition_constraints: in a plan from s to s′, the plan's key is in
    A(s, s′), its edge has flow 1 and its set weight 1, and the other edges into s′ have flow 0.
    """
    keys_by_state: dict[Hashable, list] = {}
    for next_s, key in weights:
        keys_by_state.setdefault(next_s, []).append(key)
    by_allowed: dict[tuple, list[GraphEdge]] = {}
    for edge in edges:
        if edge.u is None or edge.v is None or edge.v.segment != segment:
            continue
        s_prev, s_next = edge.u.state, edge.v.state
        if s_prev == s_next:
            continue
        allowed = frozenset(
            key for key in keys_by_state.get(s_next, []) if allows(s_prev, s_next, key)
        )
        by_allowed.setdefault((s_next, allowed), []).append(edge)
    for s_next, allowed in by_allowed:
        covered = [
            edge
            for (other, other_allowed), edge_list in by_allowed.items()
            if other == s_next and other_allowed <= allowed
            for edge in edge_list
        ]
        prog.AddLinearConstraint(
            sum(e.phi for e in covered) - sum(weights[(s_next, key)] for key in allowed) <= 0
        )


def _tie_boundary_second_moments(
    prog: MathematicalProgram,
    sets_by_segment: list[dict[tuple, VertexCopy]],
    boundary_entries: Callable[[object, int], list[object]],
    n: int,
) -> None:
    """Adds, for each two consecutive segments and each product of two boundary entries, that the
    scaled second moments summed over the sets of the first segment at its last knot point equal
    those summed over the sets of the next at its first knot point. In a plan, one set per segment
    has weight 1 and both sums read the plan's product at the shared instant."""
    for current, following in zip(sets_by_segment[:-1], sets_by_segment[1:]):
        last_sets, first_sets = list(current.values()), list(following.values())
        if not last_sets or not first_sets:
            continue
        size = len(boundary_entries(last_sets[0].variables, n - 1))

        def summed(group: list[VertexCopy], k: int, a: int, b: int) -> object | None:
            terms = []
            for p in group:
                entries = boundary_entries(p.variables, k)
                terms.append(_scaled_second_moment(p, entries[a], entries[b]))
            return None if any(t is None for t in terms) else sum(terms)

        for a in range(size):
            for b in range(a, size):
                last_sum, first_sum = summed(last_sets, n - 1, a, b), summed(first_sets, 0, a, b)
                if last_sum is None or first_sum is None:
                    _missed("across segments")
                    continue
                _add_tie(prog, [last_sum, -1.0 * first_sum], "across segments")


_COMPATIBLE_POSE_VERDICTS: dict[tuple, bool] = {}


def _has_compatible_pose(
    problem: VerticalPlaneProblem,
    table_state: ObjectState,
    wall_state: WallState,
    options: SolverOptions,
    previous_table_state: ObjectState | None = None,
    previous_wall_state: WallState | None = None,
) -> bool:
    """Returns whether MOSEK does not report infeasible the linear program of one pose that meets
    the linear pose constraints and orientations of the table state, the wall state, the previous
    states if given, and every state. If it is infeasible, no plan has these states at one
    instant."""
    key = (table_state, wall_state, previous_table_state, previous_wall_state)
    if key not in _COMPATIBLE_POSE_VERDICTS:
        prog = MathematicalProgram()
        pose = prog.NewContinuousVariables(1, 4, "pose")
        bound = problem.workspace_half_width
        prog.AddBoundingBoxConstraint(-1, 1, pose[0][2:])
        prog.AddBoundingBoxConstraint(-bound, bound, pose[0][:2])
        add_object_pose_constraints(prog, problem, _NO_TABLE_CONTACT, pose[0])
        for t in (table_state, previous_table_state):
            if t is not None:
                _add_table_pose_constraints(prog, problem, t, pose)
        for w in (wall_state, previous_wall_state):
            if w is not None:
                _add_wall_pose_constraints(prog, problem, w, pose)
        _COMPATIBLE_POSE_VERDICTS[key] = not is_infeasible(prog, options)
    return _COMPATIBLE_POSE_VERDICTS[key]
