"""A time-expanded graph for the object's table states and one per finger, coupled linearly.

The object, as in vertical_plane_manipulation, and each finger, as in
multi_finger_pushing_time_expanded, have their own time-expanded graph (time_expanded_graph) over
the same segments. A vertex set of the object is the semidefinite relaxation of the object's
program in one state over one segment, with one moment matrix per pair of consecutive knot points.
Its variables include the summed finger force F and torque τ, which enter the force balance
linearly.

Coupling. At every knot point that carries forces, the object's F, summed over the copies on the
incoming edges of the segment's object vertices, equals the fingers' forces, summed over the
fingers and the copies on the incoming edges of their vertices. The same holds for τ. Both sums
are linear, since each copy is scaled by its edge's flow and the flows into a segment sum to 1.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SolverOptions,
)
from pydrake.symbolic import Variable, Variables

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    FORCE_COMPONENT_BOUND,
    add_finger_graph_relaxation,
    summed_finger_force_and_torque,
)
from planning_through_contact.planning.planar.time_expanded_graph import (
    StateProgram,
    VertexCopy,
    add_time_expanded_graph_relaxation,
    follow_largest_flow,
    incoming_copies,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    VerticalPlaneProblem,
    add_object_segment_constraints,
    add_object_segment_variables,
    all_object_states,
    knot_point_values,
    object_next_states,
    solve_state_sequence_with_snopt,
)


class PlanResult(NamedTuple):
    """The outcome of the relaxation and of rounding it, with each solver's own verdict and time.

    The knot points list one entry per segment and knot point, ordered as knot_point_values.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    relaxed_knot_points: list[npt.NDArray[np.float64]]
    rounded_cost: float
    rounded_success: bool
    rounding_wall_time: float
    rounded_knot_points: list[npt.NDArray[np.float64]]


def plan(
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    num_mosek_threads: int,
) -> PlanResult:
    """Solves the relaxation, follows the largest flow in each graph, and rounds with SNOPT.

    The object's table contacts can slide if allow_sliding, and only stick otherwise.
    """
    prog = MathematicalProgram()
    object_states = all_object_states(problem, allow_sliding)
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        object_states,
        num_segments,
        {state: _object_state_program(problem, state, n) for state in object_states},
        lambda state: object_next_states(problem, state, allow_sliding),
        object_states,
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=_pose_values(initial_pose),
        final_values=_pose_values(target_pose),
    )
    finger_graphs = [
        add_finger_graph_relaxation(prog, problem, num_segments, n, initial_finger_positions[j])
        for j in range(problem.num_fingers)
    ]
    for segment in range(num_segments):
        object_copies = incoming_copies(object_edges, segment)
        for k in range(n - 1):
            finger_force, finger_torque = summed_finger_force_and_torque(finger_graphs, segment, k)
            for row in range(2):
                object_force = sum(c.scaled(c.variables.finger_forces[k][row]) for c in object_copies)
                prog.AddLinearEqualityConstraint(object_force - finger_force[row] == 0)
            object_torque = sum(c.scaled(c.variables.finger_torques[k]) for c in object_copies)
            prog.AddLinearEqualityConstraint(object_torque - finger_torque == 0)

    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    result = MosekSolver().Solve(prog, solver_options=options)

    object_path = follow_largest_flow(object_edges, result)
    finger_paths = [follow_largest_flow(edges, result) for edges in finger_graphs]
    chosen_object_states = [copy.state for copy in object_path]
    chosen_finger_states = [
        tuple(path[s].state for path in finger_paths) for s in range(num_segments)
    ]
    relaxed_knot_points = _first_moments(result, object_path, finger_paths, n)
    rounded = solve_state_sequence_with_snopt(
        problem,
        chosen_object_states,
        chosen_finger_states,
        n,
        _pose_values(initial_pose),
        initial_finger_positions,
        _pose_values(target_pose),
        relaxed_knot_points,
    )
    return PlanResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        object_states=chosen_object_states,
        finger_states=chosen_finger_states,
        relaxed_knot_points=relaxed_knot_points,
        rounded_cost=rounded.cost,
        rounded_success=rounded.success,
        rounding_wall_time=rounded.wall_time,
        rounded_knot_points=rounded.knot_points,
    )


def _object_state_program(
    problem: VerticalPlaneProblem, state: ObjectState, n: int
) -> StateProgram:
    """Returns the object's variables over a segment and the semidefinite relaxation of its program.

    F and τ are bounded by what the fingers can apply, so that the set is bounded. The costs are
    removed from the relaxation and returned.
    """
    prog = MathematicalProgram()
    variables = add_object_segment_variables(prog, problem, state, n)
    add_object_segment_constraints(prog, problem, state, variables)
    force_bound = problem.num_fingers * FORCE_COMPONENT_BOUND
    torque_bound = 2 * problem.workspace_half_width * force_bound
    for k in range(n - 1):
        prog.AddBoundingBoxConstraint(-force_bound, force_bound, variables.finger_forces[k])
        prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, variables.finger_torques[k])

    def knot_point_variables(k: int) -> list[Variable]:
        entries = np.concatenate(
            [
                variables.poses[k],
                variables.table_forces[k].flatten(),
                variables.edge_forces[k],
                variables.finger_forces[k],
                [variables.finger_torques[k]],
            ]
        )
        return [e for e in entries if isinstance(e, Variable)]

    variable_groups = [
        Variables(knot_point_variables(k) + knot_point_variables(k + 1)) for k in range(n - 1)
    ]
    relaxation = MakeSemidefiniteRelaxation(prog, variable_groups)
    costs = relaxation.GetAllCosts()
    for cost in costs:
        relaxation.RemoveCost(cost)
    return StateProgram(variables, relaxation, costs)


def _first_moments(
    result: MathematicalProgramResult,
    object_path: list[VertexCopy],
    finger_paths: list[list[VertexCopy]],
    n: int,
) -> list[npt.NDArray[np.float64]]:
    """Returns the relaxed knot points of the chosen states, ordered as knot_point_values.

    Each value is the scaled variable of the copy on the path divided by its edge's flow.
    """
    knot_points = []
    for segment, object_copy in enumerate(object_path):
        obj = object_copy.variables
        for k in range(n):
            pose = [object_copy.unscaled_value(result, e) for e in obj.poses[k]]
            table_forces = [
                [object_copy.unscaled_value(result, e) for e in force] for force in obj.table_forces[k]
            ]
            edge_force = [object_copy.unscaled_value(result, e) for e in obj.edge_forces[k]]
            xs = [[path[segment].unscaled_value(result, e) for e in path[segment].variables.xs[k]] for path in finger_paths]
            fs = [[path[segment].unscaled_value(result, e) for e in path[segment].variables.fs[k]] for path in finger_paths]
            knot_points.append(
                knot_point_values(
                    np.array(pose), np.array(xs), np.array(fs), np.array(table_forces), np.array(edge_force)
                )
            )
    return knot_points


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])
