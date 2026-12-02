"""A graph of convex sets (GCS) for pushing a convex polygon with several fingers.

Each vertex is a mode, one state per finger as in multi_finger_pushing, and its set is the
semidefinite relaxation of a few knot points in that mode. The relaxation has one moment matrix
per pair of consecutive knot points, and optionally the products of every pair of linear
constraints within a pair. An edge changes the state of one finger: from free beyond a face to
contact with it or back, or from free beyond a face to free beyond a neighbouring face. It requires
the object pose and the finger positions at the last knot point of its first vertex to equal those
at the first knot point of its second.

A plan solves the convex relaxation of the shortest path problem, follows the largest flow from
the source, solves the convex restriction to that path, and rounds it by solving the nonconvex
program of the path with SNOPT, started from the restriction's first moments.
"""

import itertools
import time
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.geometry.optimization import (
    GraphOfConvexSets,
    GraphOfConvexSetsOptions,
    Point,
    Spectrahedron,
)
from pydrake.solvers import (
    LinearCost,
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SemidefiniteRelaxationOptions,
    SnoptSolver,
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    KnotPoint,
    Mode,
    MultiFingerPushingProblem,
    add_knot_points,
    add_mode_constraints,
    drop_repeated_knot_points,
    mode_name,
    solve_mode_sequence_with_snopt,
)

GcsVertex = GraphOfConvexSets.Vertex
GcsEdge = GraphOfConvexSets.Edge


class GcsVertexProgram(NamedTuple):
    """A GCS vertex, its mode, and the relaxation whose decision variables are the vertex's x()."""

    vertex: GcsVertex
    mode: Mode
    knots: list[KnotPoint]
    relaxation: MathematicalProgram

    def first_moments(self, result: MathematicalProgramResult) -> list[npt.NDArray[np.float64]]:
        """Returns the first moments of every knot point, ordered as KnotPoint.full()."""
        vertex_values = result.GetSolution(self.vertex.x())
        return [
            knot.evaluate(
                lambda var: vertex_values[self.relaxation.FindDecisionVariableIndex(var)]
            )
            for knot in self.knots
        ]


class PushingGcs(NamedTuple):
    gcs: GraphOfConvexSets
    source: GcsVertex
    target: GcsVertex
    vertex_programs: list[GcsVertexProgram]
    num_knot_points_per_vertex: int


class PlanResult(NamedTuple):
    """The outcome of each step of a plan, with each solver's own verdict and time.

    The knot points of the path list each instant once, ordered as KnotPoint.full().
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    path_modes: list[Mode]
    restricted_cost: float
    restricted_success: bool
    restricted_knot_points: list[npt.NDArray[np.float64]]
    rounded_cost: float
    rounded_success: bool
    rounding_wall_time: float
    rounded_knot_points: list[npt.NDArray[np.float64]]


def build_pushing_gcs(
    problem: MultiFingerPushingProblem,
    num_knot_points_per_vertex: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    multiply_linear_constraints: bool,
) -> PushingGcs:
    """Returns the GCS with one vertex per mode.

    The source, a point, fixes the first object pose and finger positions of every mode with all
    fingers free. Every vertex connects to the target, a point that fixes the last object pose.
    """
    gcs = GraphOfConvexSets()
    vertex_programs = [
        _add_vertex(gcs, problem, mode, num_knot_points_per_vertex, multiply_linear_constraints)
        for mode in _all_modes(problem)
    ]
    by_mode = {vp.mode: vp for vp in vertex_programs}
    for vp in vertex_programs:
        for next_mode in _modes_after_one_finger_changes(problem, vp.mode):
            _add_edge(gcs, vp, by_mode[next_mode])

    initial_values = np.concatenate([_pose_values(initial_pose), initial_finger_positions.flatten()])
    source = gcs.AddVertex(Point(initial_values), "source")
    for vp in vertex_programs:
        if not any(state.is_contact for state in vp.mode):
            edge = gcs.AddEdge(source, vp.vertex, f"source_{mode_name(vp.mode)}")
            first = _vertex_indices(vp, vp.knots[0].object_pose_and_fingers())
            _add_equalities(edge, edge.xu(), edge.xv()[first])

    target = gcs.AddVertex(Point(_pose_values(target_pose)), "target")
    for vp in vertex_programs:
        edge = gcs.AddEdge(vp.vertex, target, f"{mode_name(vp.mode)}_target")
        last = _vertex_indices(vp, vp.knots[-1].object_pose())
        _add_equalities(edge, edge.xu()[last], edge.xv())

    return PushingGcs(gcs, source, target, vertex_programs, num_knot_points_per_vertex)


def plan(
    problem: MultiFingerPushingProblem, pushing_gcs: PushingGcs, num_mosek_threads: int
) -> PlanResult:
    """Solves the relaxed shortest path problem, restricts it to one path and rounds that path."""
    options = GraphOfConvexSetsOptions()
    options.convex_relaxation = True
    options.preprocessing = False
    options.max_rounded_paths = 0
    options.solver = MosekSolver()
    options.solver_options = SolverOptions()
    options.solver_options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    gcs, source, target = pushing_gcs.gcs, pushing_gcs.source, pushing_gcs.target

    relaxed_result = gcs.SolveShortestPath(source, target, options)
    path_edges = _follow_largest_flow(gcs, source, target, relaxed_result)
    restricted_result = gcs.SolveConvexRestriction(path_edges, options)

    by_vertex = {vp.vertex.id(): vp for vp in pushing_gcs.vertex_programs}
    path = [by_vertex[edge.v().id()] for edge in path_edges[:-1]]
    restricted_knot_points = [z for vp in path for z in vp.first_moments(restricted_result)]
    rounded = solve_mode_sequence_with_snopt(
        problem,
        [vp.mode for vp in path],
        pushing_gcs.num_knot_points_per_vertex,
        pushing_gcs.source.set().x(),
        pushing_gcs.target.set().x(),
        target_finger_positions=None,
        initial_guess=restricted_knot_points,
    )
    n = pushing_gcs.num_knot_points_per_vertex

    return PlanResult(
        relaxed_cost=relaxed_result.get_optimal_cost(),
        relaxed_success=relaxed_result.is_success(),
        relaxed_mosek_time=relaxed_result.get_solver_details().optimizer_time,
        path_modes=[vp.mode for vp in path],
        restricted_cost=restricted_result.get_optimal_cost(),
        restricted_success=restricted_result.is_success(),
        restricted_knot_points=drop_repeated_knot_points(restricted_knot_points, n),
        rounded_cost=rounded.cost,
        rounded_success=rounded.success,
        rounding_wall_time=rounded.wall_time,
        rounded_knot_points=drop_repeated_knot_points(rounded.knot_points, n),
    )


def _all_modes(problem: MultiFingerPushingProblem) -> list[Mode]:
    finger_states = [
        FingerState(face_idx, is_contact)
        for face_idx in range(problem.num_faces)
        for is_contact in (False, True)
    ]
    return list(itertools.product(finger_states, repeat=problem.num_fingers))


def _modes_after_one_finger_changes(problem: MultiFingerPushingProblem, mode: Mode) -> list[Mode]:
    """Returns the modes where one finger goes between free and contact on the same face, or
    from free beyond a face to free beyond a neighbouring face."""
    next_modes = []
    for j, state in enumerate(mode):
        next_states = [state._replace(is_contact=not state.is_contact)]
        if not state.is_contact:
            next_states += [
                FingerState((state.face_idx + step) % problem.num_faces, False) for step in (-1, 1)
            ]
        next_modes += [mode[:j] + (next_state,) + mode[j + 1 :] for next_state in next_states]
    return next_modes


def _add_vertex(
    gcs: GraphOfConvexSets,
    problem: MultiFingerPushingProblem,
    mode: Mode,
    num_knot_points: int,
    multiply_linear_constraints: bool,
) -> GcsVertexProgram:
    """Adds the vertex whose set is the relaxation of the mode's program, with its cost."""
    prog = MathematicalProgram()
    knots = add_knot_points(prog, mode, num_knot_points, mode_name(mode))
    add_mode_constraints(prog, problem, knots, mode)

    variable_groups = [
        Variables(np.concatenate([knot.decision_variables(), next_knot.decision_variables()]))
        for knot, next_knot in zip(knots[:-1], knots[1:])
    ]
    options = SemidefiniteRelaxationOptions()
    if not multiply_linear_constraints:
        options.set_to_weakest()
    relaxation = MakeSemidefiniteRelaxation(prog, variable_groups, options)
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    vertex = gcs.AddVertex(Spectrahedron(relaxation), mode_name(mode))
    vertex_program = GcsVertexProgram(vertex, mode, knots, relaxation)
    for cost in costs:
        _add_linear_cost_to_vertex(vertex_program, cost)
    return vertex_program


def _add_linear_cost_to_vertex(vertex_program: GcsVertexProgram, cost) -> None:
    evaluator = cost.evaluator()
    if not isinstance(evaluator, LinearCost):
        raise ValueError(
            f"The relaxation has a cost of type {type(evaluator).__name__}. Only linear costs "
            "can be moved onto a GCS vertex."
        )
    indices = vertex_program.relaxation.FindDecisionVariableIndices(cost.variables())
    vertex_x = vertex_program.vertex.x()
    vertex_program.vertex.AddCost(evaluator.a() @ vertex_x[indices] + evaluator.b())


def _add_edge(gcs: GraphOfConvexSets, u: GcsVertexProgram, v: GcsVertexProgram) -> None:
    """Adds the edge u → v with the last object pose and finger positions of u equal to v's first."""
    edge = gcs.AddEdge(u.vertex, v.vertex, f"{mode_name(u.mode)}__{mode_name(v.mode)}")
    last = _vertex_indices(u, u.knots[-1].object_pose_and_fingers())
    first = _vertex_indices(v, v.knots[0].object_pose_and_fingers())
    _add_equalities(edge, edge.xu()[last], edge.xv()[first])


def _add_equalities(
    edge: GcsEdge, lhs: npt.NDArray[np.object_], rhs: npt.NDArray[np.object_]
) -> None:
    for left, right in zip(lhs, rhs):
        edge.AddConstraint(left == right)


def _vertex_indices(
    vertex_program: GcsVertexProgram, variables: npt.NDArray[np.object_]
) -> list[int]:
    return vertex_program.relaxation.FindDecisionVariableIndices(variables)


def _follow_largest_flow(
    gcs: GraphOfConvexSets,
    source: GcsVertex,
    target: GcsVertex,
    result: MathematicalProgramResult,
) -> list[GcsEdge]:
    """Returns the path from source that takes the unvisited outgoing edge with the most flow φₑ."""
    path: list[GcsEdge] = []
    visited = {source.id()}
    vertex = source
    while vertex.id() != target.id():
        candidates = [
            e for e in gcs.Edges() if e.u().id() == vertex.id() and e.v().id() not in visited
        ]
        if not candidates:
            raise RuntimeError(f"The path following the largest flow is stuck at {vertex.name()}.")
        edge = max(candidates, key=lambda e: result.GetSolution(e.phi()))
        path.append(edge)
        vertex = edge.v()
        visited.add(vertex.id())
    return path


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])
