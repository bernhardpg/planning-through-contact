"""Pushing a convex polygon with several fingers, with one time-expanded graph of states per finger.

The trajectory has T segments of n knot points, and consecutive segments share their boundary
instant. The instants are i = 0, …, M with M = T(n − 1), and segment s covers the instants
s(n − 1), …, (s + 1)(n − 1). Each finger is in one state (contact with a face, or free beyond a
face, as in multi_finger_pushing) per segment.

Object. The pose (pᵢ, cos θᵢ, sin θᵢ) per instant follows the quasi-static dynamics written in the
object frame,

    Rᵢᵀ(pᵢ₊₁ − pᵢ)/h = c_f s Fᵢ
    (cos θᵢ sin θᵢ₊₁ − sin θᵢ cos θᵢ₊₁)/h = c_τ s τᵢ

where Fᵢ ∈ ℝ² and τᵢ are the summed force and torque of the fingers at instant i, in the object
frame and divided by the force scale s. The left sides involve only the object, so the object has
its own relaxation, with one moment matrix per pair of consecutive instants.

Fingers. Each finger has a time-expanded graph (time_expanded_graph) with one vertex per segment
and state. The vertex's set comes from the finger's own program in that state over the segment:
its positions xₖ, forces fₖ and torques τₖ = (xₖ − r nᵢ) × fₖ about the contact point on face i.
In contact the torque is bilinear, and the set is the program's semidefinite relaxation. Free, the
program is already convex, and the set is its feasible set. Consecutive segments share the
finger's position at their shared instant.

Coupling. Fᵢ and τᵢ equal the sums over fingers and states of the force and torque entries of the
vertices' scaled variables, which is linear. No product of a finger's and the object's variables
appears.
"""

from typing import Callable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import (
    MakeSemidefiniteRelaxation,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    SolverOptions,
)
from pydrake.symbolic import Variables

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerModel,
    FingerState,
    Mode,
    MultiFingerPushingProblem,
    add_contact_force_constraints,
    add_contact_position_constraints,
    add_free_constraints,
    drop_repeated_knot_points,
    solve_mode_sequence_with_snopt,
)
from planning_through_contact.planning.planar.time_expanded_graph import (
    GraphEdge,
    StateProgram,
    VertexCopy,
    add_time_expanded_graph_relaxation,
    follow_largest_flow,
    holds_values,
    incoming_copies,
)

# Bound on each component of a scaled contact force, so that every vertex set is bounded, which the
# GCS relaxation needs.
FORCE_COMPONENT_BOUND = 20.0


class FingerSegmentVariables(NamedTuple):
    """A finger's x, f and τ at the n knot points of a segment: decision variables, or 0."""

    xs: npt.NDArray[np.object_]
    fs: npt.NDArray[np.object_]
    taus: npt.NDArray[np.object_]


class PlanResult(NamedTuple):
    """The outcome of the relaxation and of rounding it, with each solver's own verdict and time.

    The knot points list each instant once, ordered as KnotPoint.full().
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    modes: list[Mode]
    relaxed_knot_points: list[npt.NDArray[np.float64]]
    rounded_cost: float
    rounded_success: bool
    rounding_wall_time: float
    rounded_knot_points: list[npt.NDArray[np.float64]]


def plan(
    problem: MultiFingerPushingProblem,
    num_segments: int,
    num_knot_points_per_segment: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    num_mosek_threads: int,
) -> PlanResult:
    """Solves the relaxation, follows the largest flow of each finger, and rounds with SNOPT."""
    n = num_knot_points_per_segment
    num_instants = num_segments * (n - 1) + 1
    prog = MathematicalProgram()
    poses, forces, torques = _add_object_relaxation(
        prog, problem, num_instants, initial_pose, target_pose
    )
    graphs = [
        add_finger_graph_relaxation(
            prog,
            *finger_graph_states(problem, n, initial_finger_positions[j]),
            lambda state: finger_next_states(problem, state),
            num_segments,
            initial_finger_positions[j],
            lambda state: finger_segment_program(problem, state, n),
            is_vertex=lambda segment, state: True,
        )
        for j in range(problem.num_fingers)
    ]
    _add_coupling(prog, graphs, forces, torques, n)

    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    result = MosekSolver().Solve(prog, solver_options=options)

    paths = [follow_largest_flow(edges, result) for edges in graphs]
    modes = [tuple(path[s].state for path in paths) for s in range(num_segments)]
    relaxed_knot_points = _first_moments(result, poses, paths, n)
    rounded = solve_mode_sequence_with_snopt(
        problem,
        modes,
        n,
        np.concatenate([_pose_values(initial_pose), initial_finger_positions.flatten()]),
        _pose_values(target_pose),
        relaxed_knot_points,
    )
    return PlanResult(
        relaxed_cost=result.get_optimal_cost(),
        relaxed_success=result.is_success(),
        relaxed_mosek_time=result.get_solver_details().optimizer_time,
        modes=modes,
        relaxed_knot_points=drop_repeated_knot_points(relaxed_knot_points, n),
        rounded_cost=rounded.cost,
        rounded_success=rounded.success,
        rounding_wall_time=rounded.wall_time,
        rounded_knot_points=drop_repeated_knot_points(rounded.knot_points, n),
    )


def add_finger_graph_relaxation(
    prog: MathematicalProgram,
    states: list[FingerState],
    initial_states: list[FingerState],
    next_states: Callable[[FingerState], list[FingerState]],
    num_segments: int,
    initial_finger_position: npt.NDArray[np.float64],
    segment_program: Callable[[FingerState], StateProgram],
    is_vertex: Callable[[int, FingerState], bool],
) -> list[GraphEdge]:
    """Adds the relaxation of one finger's time-expanded graph to prog and returns its edges.

    The graph has the given states, starts in initial_states at initial_finger_position, and goes
    from a state σ to next_states(σ). segment_program(σ) returns the variables and the convex
    program of state σ over one segment. is_vertex(s, σ) says whether the graph may have the vertex
    of σ in segment s.
    """
    return add_time_expanded_graph_relaxation(
        prog,
        states,
        num_segments,
        {state: segment_program(state) for state in states},
        next_states,
        initial_states,
        states,
        is_vertex,
        lambda variables: (variables.xs[0], variables.xs[-1]),
        initial_values=initial_finger_position,
        final_values=None,
    )


def finger_graph_states(
    finger_model: FingerModel, n: int, initial_finger_position: npt.NDArray[np.float64]
) -> tuple[list[FingerState], list[FingerState]]:
    """Returns the states of a finger's graph, in contact with or free beyond each face, and its
    initial states: the free states whose constraints on x at the first knot point hold at
    initial_finger_position."""
    states = [
        FingerState(face_idx, is_contact)
        for face_idx in range(finger_model.num_faces)
        for is_contact in (False, True)
    ]
    initial_states = [
        state
        for state in states
        if not state.is_contact
        and _holds_initial_position(finger_model, state, n, initial_finger_position)
    ]
    return states, initial_states


def _holds_initial_position(
    finger_model: FingerModel, state: FingerState, n: int, position: npt.NDArray[np.float64]
) -> bool:
    prog = MathematicalProgram()
    variables = add_finger_segment_constraints(
        prog, finger_model, state, n, with_forces_at_last_knot_point=False
    )
    return holds_values(prog, variables.xs[0], position)


def finger_segment_program(
    finger_model: FingerModel,
    state: FingerState,
    n: int,
    contact_margin_from_face_ends: float = 0.0,
) -> StateProgram:
    """Returns the finger's variables over a segment of n knot points, and a convex program for them.

    The program is that of add_finger_segment_constraints, with the contact point at least
    contact_margin_from_face_ends from both ends of the face. In contact, the convex program is its
    semidefinite relaxation. Free, the program is already convex, and the convex program is the
    program itself. The costs are removed from the convex program and returned, so that it has
    only constraints.
    """
    prog = MathematicalProgram()
    variables = add_finger_segment_constraints(
        prog,
        finger_model,
        state,
        n,
        with_forces_at_last_knot_point=False,
        contact_margin_from_face_ends=contact_margin_from_face_ends,
    )
    convex_program = MakeSemidefiniteRelaxation(prog) if state.is_contact else prog
    costs = convex_program.GetAllCosts()
    for cost in costs:
        convex_program.RemoveCost(cost)
    return StateProgram(variables, convex_program, costs)


def add_finger_segment_constraints(
    prog: MathematicalProgram,
    finger_model: FingerModel,
    state: FingerState,
    n: int,
    with_forces_at_last_knot_point: bool,
    contact_margin_from_face_ends: float = 0.0,
) -> FingerSegmentVariables:
    """Adds the finger's variables, constraints and cost over a segment of n knot points.

    Forces act at the first n − 1 knot points, and also at the last if
    with_forces_at_last_knot_point. In contact with face i, x is fixed, with the contact point at
    least contact_margin_from_face_ends from both ends of the face, and at each knot point k with
    forces, fₖ is in the friction cone and τₖ = (x − r nᵢ) × fₖ, where r is the finger radius and nᵢ
    the normal of face i. At a knot point without forces, f = τ = 0. Free beyond face i, xₖ is
    beyond the face and f = τ = 0. The cost is the weighted sum of ‖xₖ₊₁ − xₖ‖² and ‖s fₖ‖², where s
    is the force scale.
    """
    if state.is_contact:
        x = prog.NewContinuousVariables(2, "x")
        add_contact_position_constraints(
            prog,
            finger_model,
            x,
            state.face_idx,
            contact_margin_from_face_ends=contact_margin_from_face_ends,
        )
        _, _, normal = finger_model.face(state.face_idx)
        contact_point = x - finger_model.finger_radius * normal
        torque_bound = 2 * finger_model.workspace_half_width * FORCE_COMPONENT_BOUND
        num_knot_points_with_forces = n if with_forces_at_last_knot_point else n - 1
        fs, taus = [], []
        for k in range(num_knot_points_with_forces):
            f = prog.NewContinuousVariables(2, f"f_{k}")
            tau = prog.NewContinuousVariables(1, f"tau_{k}")[0]
            add_contact_force_constraints(prog, finger_model, f, state.face_idx)
            prog.AddBoundingBoxConstraint(-FORCE_COMPONENT_BOUND, FORCE_COMPONENT_BOUND, f)
            prog.AddBoundingBoxConstraint(-torque_bound, torque_bound, tau)
            prog.AddConstraint(tau - (contact_point[0] * f[1] - contact_point[1] * f[0]) == 0)
            prog.AddQuadraticCost(
                finger_model.force_weight * finger_model.force_scale**2 * (f @ f), is_convex=True
            )
            fs.append(f)
            taus.append(tau)
        variables = FingerSegmentVariables(
            xs=np.array([x] * n),
            fs=np.array(fs + [np.zeros(2)] * (n - num_knot_points_with_forces), dtype=object),
            taus=np.array(taus + [0.0] * (n - num_knot_points_with_forces), dtype=object),
        )
    else:
        xs = [prog.NewContinuousVariables(2, f"x_{k}") for k in range(n)]
        for x in xs:
            add_free_constraints(prog, finger_model, x, state.face_idx)
        for x, next_x in zip(xs[:-1], xs[1:]):
            prog.AddQuadraticCost(
                finger_model.finger_displacement_weight * ((next_x - x) @ (next_x - x)),
                is_convex=True,
            )
        variables = FingerSegmentVariables(
            xs=np.array(xs),
            fs=np.zeros((n, 2), dtype=object),
            taus=np.zeros(n, dtype=object),
        )
    return variables


def finger_next_states(finger_model: FingerModel, state: FingerState) -> list[FingerState]:
    """Returns the state itself, the other state on the same face, and, when free, free beyond a
    neighbouring face."""
    next_states = [state, state._replace(is_contact=not state.is_contact)]
    if not state.is_contact:
        next_states += [
            FingerState((state.face_idx + step) % finger_model.num_faces, False) for step in (-1, 1)
        ]
    return next_states


def summed_finger_force_and_torque(
    graphs: list[list[GraphEdge]], segment: int, k: int
) -> tuple[list[object], object]:
    """Returns the scaled force (two entries) and torque at knot point k of the segment, summed over
    the fingers and their states."""
    copies = [c for edges in graphs for c in incoming_copies(edges, segment)]
    force = [sum(c.scaled(c.variables.fs[k][row]) for c in copies) for row in range(2)]
    torque = sum(c.scaled(c.variables.taus[k]) for c in copies)
    return force, torque


def _add_object_relaxation(
    prog: MathematicalProgram,
    problem: MultiFingerPushingProblem,
    num_instants: int,
    initial_pose: PlanarPose,
    target_pose: PlanarPose,
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.object_], npt.NDArray[np.object_]]:
    """Adds the relaxation of the object's program to prog and returns its poses, Fᵢ and τᵢ.

    The poses are rows (p, cos θ, sin θ). The cost is the weighted sum of ‖pᵢ₊₁ − pᵢ‖² and the
    change in (cos θ, sin θ).
    """
    object_prog = MathematicalProgram()
    poses = object_prog.NewContinuousVariables(num_instants, 4, "pose")
    forces = object_prog.NewContinuousVariables(num_instants - 1, 2, "F")
    torques = object_prog.NewContinuousVariables(num_instants - 1, "tau")
    h, s = problem.time_step, problem.force_scale
    bound = problem.workspace_half_width
    for pose in poses:
        object_prog.AddConstraint(pose[2] ** 2 + pose[3] ** 2 == 1)
        object_prog.AddBoundingBoxConstraint(-1, 1, pose[2:])
        object_prog.AddBoundingBoxConstraint(-bound, bound, pose[:2])
    for i in range(num_instants - 1):
        p, cos_th, sin_th = poses[i, :2], poses[i, 2], poses[i, 3]
        next_p, next_cos_th, next_sin_th = poses[i + 1, :2], poses[i + 1, 2], poses[i + 1, 3]
        R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
        translation = R.T @ (next_p - p) / h - problem.c_f * s * forces[i]
        for row in translation:
            object_prog.AddConstraint(row == 0)
        angular_velocity = (cos_th * next_sin_th - sin_th * next_cos_th) / h
        object_prog.AddConstraint(angular_velocity - problem.c_tau * s * torques[i] == 0)
        displacement = next_p - p
        rotation_change = np.array([next_cos_th - cos_th, next_sin_th - sin_th])
        object_prog.AddQuadraticCost(
            problem.object_displacement_weight * (displacement @ displacement)
            + problem.rotation_change_weight * (rotation_change @ rotation_change),
            is_convex=True,
        )
    object_prog.AddLinearEqualityConstraint(poses[0], _pose_values(initial_pose))
    object_prog.AddLinearEqualityConstraint(poses[-1], _pose_values(target_pose))

    variable_groups = [
        Variables(np.concatenate([poses[i], poses[i + 1], forces[i], [torques[i]]]))
        for i in range(num_instants - 1)
    ]
    relaxation = MakeSemidefiniteRelaxation(object_prog, variable_groups)
    prog.AddDecisionVariables(relaxation.decision_variables())
    for binding in relaxation.GetAllConstraints():
        prog.AddConstraint(binding.evaluator(), binding.variables())
    for binding in relaxation.GetAllCosts():
        prog.AddCost(binding.evaluator(), binding.variables())
    return poses, forces, torques


def _add_coupling(
    prog: MathematicalProgram,
    graphs: list[list[GraphEdge]],
    forces: npt.NDArray[np.object_],
    torques: npt.NDArray[np.object_],
    n: int,
) -> None:
    """Adds Fᵢ = Σ over fingers and states of the scaled fₖ, and the same for τᵢ."""
    for i in range(len(forces)):
        segment, k = divmod(i, n - 1)
        force, torque = summed_finger_force_and_torque(graphs, segment, k)
        for row in range(2):
            prog.AddLinearEqualityConstraint(forces[i][row] - force[row] == 0)
        prog.AddLinearEqualityConstraint(torques[i] - torque == 0)


def _first_moments(
    result: MathematicalProgramResult,
    poses: npt.NDArray[np.object_],
    paths: list[list[VertexCopy]],
    n: int,
) -> list[npt.NDArray[np.float64]]:
    """Returns the relaxed knot points of the chosen states, one per segment and knot point.

    A finger's values are the scaled variables of the copy on the path, divided by the flow of its
    edge, which gives a point in the vertex set. They are ordered as KnotPoint.full().
    """
    knot_points = []
    for segment in range(len(paths[0])):
        for k in range(n):
            pose = result.GetSolution(poses[segment * (n - 1) + k])
            xs = [[path[segment].unscaled_value(result, e) for e in path[segment].variables.xs[k]] for path in paths]
            fs = [[path[segment].unscaled_value(result, e) for e in path[segment].variables.fs[k]] for path in paths]
            knot_points.append(np.concatenate([pose, np.ravel(xs), np.ravel(fs)]))
    return knot_points


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])
