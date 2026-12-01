"""A graph of convex sets (GCS) for pushing a convex polygon with one finger.

Each vertex is the semidefinite relaxation of a few knot points in one region of finger positions,
either without contact or in contact, as in separating_hyperplane_pushing. The relaxation has one
moment matrix per pair of consecutive knot points, and optionally the products of every pair of
linear constraints within a pair. Each vertex exists once per contact phase, so that a path can return to
a region. An edge requires the object pose and the finger position at the last knot point of its
first vertex to equal those at the first knot point of its second.

A plan solves the convex relaxation of the shortest path problem, takes the path with the most
flow at each vertex, solves the convex restriction to that path, and rounds it by solving the nonconvex program
of that path with SNOPT, started from the restriction's first moments.
"""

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
from pydrake.symbolic import Variables

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.separating_hyperplane_pushing import (
    KnotPointVariables,
    PushingProblem,
    Region,
    add_contact_constraints,
    add_knot_point_variables,
    add_no_contact_constraints,
)

GcsVertex = GraphOfConvexSets.Vertex
GcsEdge = GraphOfConvexSets.Edge


class VertexMode(NamedTuple):
    """The region index, whether the finger is in contact, and the contact phase of a vertex."""

    region_idx: int
    is_contact: bool
    phase: int

    def name(self) -> str:
        contact = "contact" if self.is_contact else "no_contact"
        return f"region_{self.region_idx}_{contact}_phase_{self.phase}"


class GcsVertexProgram(NamedTuple):
    """A GCS vertex, its mode, and the relaxation whose decision variables are the vertex's x()."""

    vertex: GcsVertex
    mode: VertexMode
    knots: list[KnotPointVariables]
    relaxation: MathematicalProgram

    def first_moments(
        self, result: MathematicalProgramResult
    ) -> list[npt.NDArray[np.float64]]:
        """Returns the first moments of every knot point, ordered as KnotPointVariables.all()."""
        vertex_values = result.GetSolution(self.vertex.x())
        return [
            vertex_values[self.relaxation.FindDecisionVariableIndices(knot.all())]
            for knot in self.knots
        ]


class PushingGcs(NamedTuple):
    gcs: GraphOfConvexSets
    regions: list[Region]
    source: GcsVertex
    target: GcsVertex
    vertex_programs: list[GcsVertexProgram]


class PlanResult(NamedTuple):
    """The outcome of each step of a plan, with each solver's own verdict and time."""

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    path_modes: list[VertexMode]
    restricted_cost: float
    restricted_success: bool
    restricted_knot_points: list[npt.NDArray[np.float64]]
    rounded_cost: float
    rounded_success: bool
    rounding_wall_time: float
    rounded_knot_points: list[npt.NDArray[np.float64]]


def build_pushing_gcs(
    problem: PushingProblem,
    regions: list[Region],
    neighbouring_regions: list[tuple[int, int]],
    num_knot_points_per_vertex: int,
    num_contact_phases: int,
    initial_pose: PlanarPose,
    initial_finger_position: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    multiply_linear_constraints: bool,
) -> PushingGcs:
    """Returns the GCS with a no-contact and a contact vertex per region and contact phase.

    The edges go from no contact to contact in the same region and phase, from contact to no
    contact in the same or a neighbouring region in the next phase, and in both directions
    between no-contact vertices of neighbouring regions in the same phase. The source, a point,
    fixes the first object pose and finger position of the no-contact vertices of phase 0. Every
    vertex connects to the target, a point that fixes the last object pose. If
    multiply_linear_constraints, each relaxation has the products of every pair of linear
    constraints within a pair of consecutive knot points.
    """
    gcs = GraphOfConvexSets()
    vertex_programs = [
        _add_vertex(
            gcs,
            problem,
            regions[mode.region_idx],
            mode,
            num_knot_points_per_vertex,
            multiply_linear_constraints,
        )
        for mode in _all_modes(len(regions), num_contact_phases)
    ]
    by_mode = {vp.mode: vp for vp in vertex_programs}
    neighbours = _neighbours_by_region(len(regions), neighbouring_regions)

    for vp in vertex_programs:
        mode = vp.mode
        if not mode.is_contact:
            _add_edge(gcs, vp, by_mode[mode._replace(is_contact=True)])
            for i in neighbours[mode.region_idx]:
                _add_edge(gcs, vp, by_mode[mode._replace(region_idx=i)])
        elif mode.phase + 1 < num_contact_phases:
            for i in [mode.region_idx, *neighbours[mode.region_idx]]:
                next_mode = VertexMode(i, is_contact=False, phase=mode.phase + 1)
                _add_edge(gcs, vp, by_mode[next_mode])

    initial_values = np.concatenate(
        [
            _pose_values(initial_pose),
            initial_finger_position,
        ]
    )
    source = gcs.AddVertex(Point(initial_values), "source")
    for vp in vertex_programs:
        if not vp.mode.is_contact and vp.mode.phase == 0:
            edge = gcs.AddEdge(source, vp.vertex, f"source_{vp.mode.name()}")
            first = _vertex_indices(vp, vp.knots[0].object_pose_and_finger())
            _add_equalities(edge, edge.xu(), edge.xv()[first])

    target = gcs.AddVertex(Point(_pose_values(target_pose)), "target")
    for vp in vertex_programs:
        edge = gcs.AddEdge(vp.vertex, target, f"{vp.mode.name()}_target")
        last = _vertex_indices(vp, vp.knots[-1].object_pose())
        _add_equalities(edge, edge.xu()[last], edge.xv())

    return PushingGcs(gcs, regions, source, target, vertex_programs)


def plan(problem: PushingProblem, pushing_gcs: PushingGcs) -> PlanResult:
    """Solves the relaxed shortest path problem, restricts it to one path and rounds that path."""
    options = GraphOfConvexSetsOptions()
    options.convex_relaxation = True
    options.preprocessing = False
    options.max_rounded_paths = 0
    options.solver = MosekSolver()
    options.solver_options = _single_thread_mosek_options()
    gcs, source, target = pushing_gcs.gcs, pushing_gcs.source, pushing_gcs.target

    relaxed_result = gcs.SolveShortestPath(source, target, options)
    path_edges = _follow_largest_flow(gcs, source, target, relaxed_result)
    restricted_result = gcs.SolveConvexRestriction(path_edges, options)

    by_vertex = {vp.vertex.id(): vp for vp in pushing_gcs.vertex_programs}
    path = [by_vertex[edge.v().id()] for edge in path_edges[:-1]]
    restricted_knot_points = [
        z for vp in path for z in vp.first_moments(restricted_result)
    ]
    rounded = _round_path(problem, pushing_gcs, path, restricted_knot_points)

    return PlanResult(
        relaxed_cost=relaxed_result.get_optimal_cost(),
        relaxed_success=relaxed_result.is_success(),
        relaxed_mosek_time=relaxed_result.get_solver_details().optimizer_time,
        path_modes=[vp.mode for vp in path],
        restricted_cost=restricted_result.get_optimal_cost(),
        restricted_success=restricted_result.is_success(),
        restricted_knot_points=restricted_knot_points,
        rounded_cost=rounded.cost,
        rounded_success=rounded.success,
        rounding_wall_time=rounded.wall_time,
        rounded_knot_points=rounded.knot_points,
    )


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
        candidates = [e for e in gcs.Edges() if e.u().id() == vertex.id() and e.v().id() not in visited]
        if not candidates:
            raise RuntimeError(f"The path following the largest flow is stuck at {vertex.name()}.")
        edge = max(candidates, key=lambda e: result.GetSolution(e.phi()))
        path.append(edge)
        vertex = edge.v()
        visited.add(vertex.id())
    return path


class _RoundedPath(NamedTuple):
    cost: float
    success: bool
    wall_time: float
    knot_points: list[npt.NDArray[np.float64]]


def _round_path(
    problem: PushingProblem,
    pushing_gcs: PushingGcs,
    path: list[GcsVertexProgram],
    initial_guess: list[npt.NDArray[np.float64]],
) -> _RoundedPath:
    """Solves the nonconvex program of the path with SNOPT, started from initial_guess."""
    prog = MathematicalProgram()
    knots_per_vertex = [
        add_knot_point_variables(prog, len(vp.knots), vp.mode.name()) for vp in path
    ]
    for vp, knots in zip(path, knots_per_vertex):
        region = _region_of(pushing_gcs, vp)
        add_constraints = add_contact_constraints if vp.mode.is_contact else add_no_contact_constraints
        add_constraints(prog, problem, knots, region)
    for knots, next_knots in zip(knots_per_vertex[:-1], knots_per_vertex[1:]):
        prog.AddLinearEqualityConstraint(
            next_knots[0].object_pose_and_finger() - knots[-1].object_pose_and_finger(),
            np.zeros(6),
        )
    prog.AddLinearEqualityConstraint(
        knots_per_vertex[0][0].object_pose_and_finger(), pushing_gcs.source.set().x()
    )
    prog.AddLinearEqualityConstraint(
        knots_per_vertex[-1][-1].object_pose(), pushing_gcs.target.set().x()
    )

    all_knots = [knot for knots in knots_per_vertex for knot in knots]
    all_variables = np.concatenate([knot.all() for knot in all_knots])
    start = time.time()
    result = SnoptSolver().Solve(prog, _guess_for(prog, all_variables, initial_guess))
    wall_time = time.time() - start
    return _RoundedPath(
        cost=result.get_optimal_cost(),
        success=result.is_success(),
        wall_time=wall_time,
        knot_points=[result.GetSolution(knot.all()) for knot in all_knots],
    )


def _guess_for(
    prog: MathematicalProgram,
    variables: npt.NDArray[np.object_],
    values: list[npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    guess = np.zeros(prog.num_vars())
    guess[prog.FindDecisionVariableIndices(variables)] = np.concatenate(values)
    return guess


def _region_of(pushing_gcs: PushingGcs, vp: GcsVertexProgram) -> Region:
    return pushing_gcs.regions[vp.mode.region_idx]


def _all_modes(num_regions: int, num_contact_phases: int) -> list[VertexMode]:
    return [
        VertexMode(region_idx, is_contact, phase)
        for phase in range(num_contact_phases)
        for region_idx in range(num_regions)
        for is_contact in (False, True)
    ]


def _neighbours_by_region(
    num_regions: int, neighbouring_regions: list[tuple[int, int]]
) -> list[list[int]]:
    neighbours: list[list[int]] = [[] for _ in range(num_regions)]
    for i, j in neighbouring_regions:
        neighbours[i].append(j)
        neighbours[j].append(i)
    return neighbours


def _add_vertex(
    gcs: GraphOfConvexSets,
    problem: PushingProblem,
    region: Region,
    mode: VertexMode,
    num_knot_points: int,
    multiply_linear_constraints: bool,
) -> GcsVertexProgram:
    """Adds the vertex whose set is the relaxation of the mode's program, with its cost."""
    prog = MathematicalProgram()
    knots = add_knot_point_variables(prog, num_knot_points, mode.name())
    add_constraints = add_contact_constraints if mode.is_contact else add_no_contact_constraints
    add_constraints(prog, problem, knots, region)

    variable_groups = [
        Variables(np.concatenate([knot.all(), next_knot.all()]))
        for knot, next_knot in zip(knots[:-1], knots[1:])
    ]
    options = SemidefiniteRelaxationOptions()
    if not multiply_linear_constraints:
        options.set_to_weakest()
    relaxation = MakeSemidefiniteRelaxation(prog, variable_groups, options)
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    vertex = gcs.AddVertex(Spectrahedron(relaxation), mode.name())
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
    """Adds the edge u → v with the last object pose and finger position of u equal to v's first."""
    edge = gcs.AddEdge(u.vertex, v.vertex, f"{u.mode.name()}_{v.mode.name()}")
    last = _vertex_indices(u, u.knots[-1].object_pose_and_finger())
    first = _vertex_indices(v, v.knots[0].object_pose_and_finger())
    _add_equalities(edge, edge.xu()[last], edge.xv()[first])


def _add_equalities(edge: GcsEdge, lhs: npt.NDArray[np.object_], rhs: npt.NDArray[np.object_]) -> None:
    for left, right in zip(lhs, rhs):
        edge.AddConstraint(left == right)


def _vertex_indices(
    vertex_program: GcsVertexProgram, variables: npt.NDArray[np.object_]
) -> list[int]:
    return vertex_program.relaxation.FindDecisionVariableIndices(variables)


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


def _single_thread_mosek_options() -> SolverOptions:
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)
    return options
