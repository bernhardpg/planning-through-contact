"""Planar pushing of a convex polygon by several fingers, one face or one region per finger.

All finger positions are in the object frame B, whose origin is the object's center of mass. Let
the object have vertices v₀, …, v_{F−1}, counterclockwise, and let face i go from vᵢ to vᵢ₊₁ with
outward unit normal nᵢ and unit tangent tᵢ = (vᵢ₊₁ − vᵢ)/‖vᵢ₊₁ − vᵢ‖. Each finger is a disk of
radius r with center x ∈ ℝ².

At knot point k the quantities are the object's position pₖ ∈ ℝ² and orientation
(cos θₖ, sin θₖ) in the world frame, and for each finger j its position xⱼₖ and the force fⱼₖ it
applies to the object, in frame B and divided by a constant force scale s.

Each finger is in one state for all knot points of a mode:
- in contact with face i: xⱼ = vᵢ + λ(vᵢ₊₁ − vᵢ) + r nᵢ for some λ ∈ [0, 1], fixed in B, and
  fⱼ = −c_n nᵢ + c_t tᵢ with c_n ≥ 0 and |c_t| ≤ ν c_n, where ν is the friction coefficient
  between the finger and the object. All of this is linear in (xⱼ, fⱼ).
- free beyond face i: nᵢᵀxⱼ ≥ nᵢᵀvᵢ + r and fⱼ = 0. The half-plane excludes the object, since the
  object is convex.

The object moves by the quasi-static dynamics with the summed force and torque. The torque of
finger j is (xⱼ − r nᵢ) × fⱼ, about the contact point on face i, which is bilinear. The rotation
Rₖ fⱼₖ is bilinear too, so every mode is a QCQP.

A mode has decision variables only for the quantities that can change: a finger in contact has
one position for all knot points, a free finger has no force variables (fⱼ = 0), and a mode with
no finger in contact has one object pose for all knot points. The force at the last knot point acts
over no time step, so it is 0.
"""

import time
from dataclasses import dataclass
from typing import Callable, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
from pydrake.solvers import MathematicalProgram, SnoptSolver
from pydrake.symbolic import Variable


class FingerModel(Protocol):
    """What the finger constraints and costs need: the object's faces, the finger, and the weights.

    force_scale s is the constant the forces are divided by, and the cost weights multiply
    ‖xₖ₊₁ − xₖ‖² and ‖s fₖ‖².
    """

    finger_radius: float
    finger_object_friction_coeff: float
    workspace_half_width: float
    finger_displacement_weight: float
    force_weight: float
    force_scale: float

    @property
    def num_faces(self) -> int: ...

    def face(
        self, i: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...


@dataclass(frozen=True)
class MultiFingerPushingProblem:
    """A convex polygon on a table, pushed by num_fingers fingers, with quasi-static dynamics.

    With time step h and force scale s, (pₖ₊₁ − pₖ)/h = c_f s Rₖ Σⱼ fⱼₖ and
    ω̂ₖ = c_τ s Σⱼ τⱼₖ, where Rₖ is the object's orientation, τⱼₖ the torque of finger j and ω̂ₖ the
    first-order approximation (cos θₖ sin θₖ₊₁ − sin θₖ cos θₖ₊₁)/h of the angular velocity.
    Positions are bounded by workspace_half_width in each coordinate. The cost weights multiply
    the squared terms of the cost between consecutive knot points, summed over the fingers.
    """

    object_vertices: npt.NDArray[np.float64]
    num_fingers: int
    finger_radius: float
    finger_object_friction_coeff: float
    c_f: float
    c_tau: float
    force_scale: float
    time_step: float
    workspace_half_width: float
    object_displacement_weight: float
    rotation_change_weight: float
    finger_displacement_weight: float
    force_weight: float

    @property
    def num_faces(self) -> int:
        return len(self.object_vertices)

    def face(
        self, i: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Returns (vᵢ, vᵢ₊₁, nᵢ), the ends and the outward unit normal of face i."""
        return polygon_face(self.object_vertices, i)


def polygon_face(
    vertices: npt.NDArray[np.float64], i: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns (vᵢ, vᵢ₊₁, nᵢ), the ends and the outward unit normal of face i of the polygon with
    the given vertices, counterclockwise."""
    start = vertices[i]
    end = vertices[(i + 1) % len(vertices)]
    tangent = (end - start) / np.linalg.norm(end - start)
    normal = np.array([tangent[1], -tangent[0]])
    return start, end, normal


class FingerState(NamedTuple):
    """Whether a finger touches face face_idx, or is free beyond it.

    beyond_table_edge is used only with a table in a vertical plane: whether the finger is past the
    table's edge, where it may go below the table top, instead of above the table.
    """

    face_idx: int
    is_contact: bool
    beyond_table_edge: bool = False

    def name(self) -> str:
        name = f"{'contact' if self.is_contact else 'free'}_{self.face_idx}"
        return name + "_beyond_edge" if self.beyond_table_edge else name


Mode = tuple[FingerState, ...]


def mode_name(mode: Mode) -> str:
    return "_".join(f"finger{j}_{state.name()}" for j, state in enumerate(mode))


class KnotPoint(NamedTuple):
    """The object pose and, per finger, x and f at one knot point.

    Entries are decision variables, or the constant 0 for the force of a free finger. Knot points
    of one mode share the variables of quantities that do not change within it.
    """

    p: npt.NDArray[np.object_]
    cos_th: object
    sin_th: object
    xs: npt.NDArray[np.object_]
    fs: npt.NDArray[np.object_]

    def full(self) -> npt.NDArray[np.object_]:
        """Returns (p, cos θ, sin θ, x₀, …, f₀, …), with constants where a quantity is fixed."""
        return np.concatenate([self.object_pose(), self.xs.flatten(), self.fs.flatten()])

    def object_pose(self) -> npt.NDArray[np.object_]:
        """Returns (p, cos θ, sin θ)."""
        return np.concatenate([self.p, [self.cos_th, self.sin_th]])

    def object_pose_and_fingers(self) -> npt.NDArray[np.object_]:
        """Returns (p, cos θ, sin θ, x₀, …)."""
        return np.concatenate([self.object_pose(), self.xs.flatten()])

    def decision_variables(self) -> npt.NDArray[np.object_]:
        """Returns the entries of full() that are decision variables."""
        return np.array([entry for entry in self.full() if isinstance(entry, Variable)])

    def evaluate(self, value_of: Callable[[Variable], float]) -> npt.NDArray[np.float64]:
        """Returns full() with each decision variable replaced by value_of(variable)."""
        return np.array(
            [value_of(entry) if isinstance(entry, Variable) else float(entry) for entry in self.full()]
        )


def add_knot_points(
    prog: MathematicalProgram, mode: Mode, num_knot_points: int, name: str
) -> list[KnotPoint]:
    """Returns num_knot_points knot points of the mode, with new variables named after name."""
    has_contact = any(state.is_contact for state in mode)
    shared_pose = None if has_contact else prog.NewContinuousVariables(4, f"{name}_pose")
    shared_xs = [prog.NewContinuousVariables(2, f"{name}_x{j}") if state.is_contact else None
                 for j, state in enumerate(mode)]

    def knot_point(k: int) -> KnotPoint:
        pose = prog.NewContinuousVariables(4, f"{name}_pose_{k}") if has_contact else shared_pose
        xs = np.array(
            [
                shared_xs[j] if state.is_contact else prog.NewContinuousVariables(2, f"{name}_x{j}_{k}")
                for j, state in enumerate(mode)
            ]
        )
        fs = np.array(
            [
                prog.NewContinuousVariables(2, f"{name}_f{j}_{k}")
                if state.is_contact and k < num_knot_points - 1
                else np.zeros(2)
                for j, state in enumerate(mode)
            ],
            dtype=object,
        )
        return KnotPoint(p=pose[:2], cos_th=pose[2], sin_th=pose[3], xs=xs, fs=fs)

    return [knot_point(k) for k in range(num_knot_points)]


def add_mode_constraints(
    prog: MathematicalProgram,
    problem: MultiFingerPushingProblem,
    knots: list[KnotPoint],
    mode: Mode,
) -> None:
    """Adds the constraints and the cost of the mode, for the knot points of add_knot_points."""
    has_contact = any(state.is_contact for state in mode)
    for k, knot in enumerate(knots):
        if has_contact or k == 0:
            _add_pose_constraints(prog, problem, knot)
        for j, state in enumerate(mode):
            if state.is_contact:
                if k == 0:
                    add_contact_position_constraints(prog, problem, knot.xs[j], state.face_idx)
                if k < len(knots) - 1:
                    add_contact_force_constraints(prog, problem, knot.fs[j], state.face_idx)
            else:
                add_free_constraints(prog, problem, knot.xs[j], state.face_idx)

    for knot, next_knot in zip(knots[:-1], knots[1:]):
        if has_contact:
            _add_quasi_static_dynamics(prog, problem, knot, next_knot, mode)
        _add_cost_between_knot_points(prog, problem, knot, next_knot)


class SnoptSolution(NamedTuple):
    """SNOPT's verdict, cost and wall time, and the knot points ordered as KnotPoint.full()."""

    cost: float
    success: bool
    wall_time: float
    knot_points: list[npt.NDArray[np.float64]]


def build_mode_sequence_program(
    problem: MultiFingerPushingProblem,
    modes: list[Mode],
    num_knot_points_per_mode: int,
    initial_pose_and_fingers: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    target_finger_positions: npt.NDArray[np.float64] | None,
) -> tuple[MathematicalProgram, list[list[KnotPoint]]]:
    """Returns the nonconvex program of a sequence of modes and its knot points, per mode.

    The last knot point of each mode and the first of the next have the same object pose and
    finger positions. The first knot point has the values (p, cos θ, sin θ, x₀, …) of
    initial_pose_and_fingers, and the last has the object pose (p, cos θ, sin θ) of target_pose
    and, if given, the finger positions (x₀, …) of target_finger_positions.
    """
    prog = MathematicalProgram()
    knots_per_mode = [
        add_knot_points(prog, mode, num_knot_points_per_mode, f"{mode_name(mode)}_{i}")
        for i, mode in enumerate(modes)
    ]
    for mode, knots in zip(modes, knots_per_mode):
        add_mode_constraints(prog, problem, knots, mode)
    for knots, next_knots in zip(knots_per_mode[:-1], knots_per_mode[1:]):
        difference = next_knots[0].object_pose_and_fingers() - knots[-1].object_pose_and_fingers()
        prog.AddLinearEqualityConstraint(difference, np.zeros(len(difference)))
    prog.AddLinearEqualityConstraint(
        knots_per_mode[0][0].object_pose_and_fingers(), initial_pose_and_fingers
    )
    prog.AddLinearEqualityConstraint(knots_per_mode[-1][-1].object_pose(), target_pose)
    if target_finger_positions is not None:
        prog.AddLinearEqualityConstraint(
            knots_per_mode[-1][-1].xs.flatten(), target_finger_positions.flatten()
        )
    return prog, knots_per_mode


def solve_mode_sequence_with_snopt(
    problem: MultiFingerPushingProblem,
    modes: list[Mode],
    num_knot_points_per_mode: int,
    initial_pose_and_fingers: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    target_finger_positions: npt.NDArray[np.float64] | None,
    initial_guess: list[npt.NDArray[np.float64]],
) -> SnoptSolution:
    """Solves the program of build_mode_sequence_program with SNOPT, started from initial_guess.

    initial_guess has one entry per knot point, ordered as KnotPoint.full().
    """
    prog, knots_per_mode = build_mode_sequence_program(
        problem,
        modes,
        num_knot_points_per_mode,
        initial_pose_and_fingers,
        target_pose,
        target_finger_positions,
    )
    all_knots = [knot for knots in knots_per_mode for knot in knots]
    guess = np.zeros(prog.num_vars())
    for knot, values in zip(all_knots, initial_guess):
        for entry, value in zip(knot.full(), values):
            if isinstance(entry, Variable):
                guess[prog.FindDecisionVariableIndex(entry)] = value
    start = time.time()
    result = SnoptSolver().Solve(prog, guess)
    wall_time = time.time() - start
    return SnoptSolution(
        cost=result.get_optimal_cost(),
        success=result.is_success(),
        wall_time=wall_time,
        knot_points=[knot.evaluate(result.GetSolution) for knot in all_knots],
    )


def drop_repeated_knot_points(
    knot_points: list[npt.NDArray[np.float64]], num_knot_points_per_mode: int
) -> list[npt.NDArray[np.float64]]:
    """Returns the knot points of a path with the last knot point of each mode but the last left out.

    That knot point is the same instant as the first knot point of the next mode, with the same
    object pose and finger positions, and with zero force.
    """
    n = num_knot_points_per_mode
    num_modes = len(knot_points) // n
    return [
        z
        for i in range(num_modes)
        for z in knot_points[i * n : (i + 1) * n if i == num_modes - 1 else (i + 1) * n - 1]
    ]


def _add_pose_constraints(
    prog: MathematicalProgram, problem: MultiFingerPushingProblem, knot: KnotPoint
) -> None:
    bound = problem.workspace_half_width
    prog.AddConstraint(knot.cos_th**2 + knot.sin_th**2 == 1)
    prog.AddBoundingBoxConstraint(-1, 1, np.array([knot.cos_th, knot.sin_th]))
    prog.AddBoundingBoxConstraint(-bound, bound, knot.p)


def add_contact_position_constraints(
    prog: MathematicalProgram,
    finger_model: FingerModel,
    x: npt.NDArray[np.object_],
    face_idx: int,
) -> None:
    """Adds x on face i, offset by r along nᵢ, and beyond each face that meets face i at a reflex
    vertex, as add_free_constraints describes."""
    start, end, normal = finger_model.face(face_idx)
    tangent = np.array([-normal[1], normal[0]])
    prog.AddLinearEqualityConstraint(normal @ x, normal @ start + finger_model.finger_radius)
    prog.AddLinearConstraint(tangent @ x >= tangent @ start)
    prog.AddLinearConstraint(tangent @ x <= tangent @ end)
    for other_face_idx in faces_across_reflex_vertices(finger_model, face_idx):
        _add_beyond_face_constraint(prog, finger_model, x, other_face_idx)


def add_contact_force_constraints(
    prog: MathematicalProgram,
    finger_model: FingerModel,
    f: npt.NDArray[np.object_],
    face_idx: int,
) -> None:
    """Adds f = −c_n nᵢ + c_t tᵢ with c_n ≥ 0 and |c_t| ≤ ν c_n."""
    _, _, normal = finger_model.face(face_idx)
    tangent = np.array([-normal[1], normal[0]])
    nu = finger_model.finger_object_friction_coeff
    normal_force = -(normal @ f)
    tangential_force = tangent @ f
    prog.AddLinearConstraint(normal_force >= 0)
    prog.AddLinearConstraint(tangential_force <= nu * normal_force)
    prog.AddLinearConstraint(-nu * normal_force <= tangential_force)


def add_free_constraints(
    prog: MathematicalProgram,
    finger_model: FingerModel,
    x: npt.NDArray[np.object_],
    face_idx: int,
) -> None:
    """Adds nⱼᵀx ≥ nⱼᵀvⱼ + r for face j = i and each face j that meets face i at a reflex vertex,
    and the workspace bounds on x.

    For a convex polygon, the half-plane of face i excludes the object. For a polygon whose
    reflex vertices each join two faces whose half-planes together exclude it, such as a T, the
    intersection with the half-planes across the reflex vertices does.
    """
    bound = finger_model.workspace_half_width
    for other_face_idx in [face_idx, *faces_across_reflex_vertices(finger_model, face_idx)]:
        _add_beyond_face_constraint(prog, finger_model, x, other_face_idx)
    prog.AddBoundingBoxConstraint(-bound, bound, x)


def faces_across_reflex_vertices(finger_model: FingerModel, face_idx: int) -> list[int]:
    """Returns the neighbouring faces of face i that meet it at a reflex vertex, one where the
    counterclockwise boundary turns clockwise."""
    num_faces = finger_model.num_faces
    previous_idx, next_idx = (face_idx - 1) % num_faces, (face_idx + 1) % num_faces

    def turns_clockwise(first_idx: int, second_idx: int) -> bool:
        first_start, first_end, _ = finger_model.face(first_idx)
        second_start, second_end, _ = finger_model.face(second_idx)
        a, b = first_end - first_start, second_end - second_start
        return a[0] * b[1] - a[1] * b[0] < 0

    return [
        other_idx
        for other_idx, is_reflex in (
            (previous_idx, turns_clockwise(previous_idx, face_idx)),
            (next_idx, turns_clockwise(face_idx, next_idx)),
        )
        if is_reflex
    ]


def _add_beyond_face_constraint(
    prog: MathematicalProgram, finger_model: FingerModel, x: npt.NDArray[np.object_], face_idx: int
) -> None:
    start, _, normal = finger_model.face(face_idx)
    prog.AddLinearConstraint(normal @ x >= normal @ start + finger_model.finger_radius)


def _add_quasi_static_dynamics(
    prog: MathematicalProgram,
    problem: MultiFingerPushingProblem,
    knot: KnotPoint,
    next_knot: KnotPoint,
    mode: Mode,
) -> None:
    """Adds (pₖ₊₁ − pₖ)/h = c_f s Rₖ Σⱼ fⱼₖ and ω̂ₖ = c_τ s Σⱼ (xⱼₖ − r nᵢ) × fⱼₖ over fingers in contact."""
    h = problem.time_step
    s = problem.force_scale
    R = np.array([[knot.cos_th, -knot.sin_th], [knot.sin_th, knot.cos_th]])
    in_contact = [j for j, state in enumerate(mode) if state.is_contact]
    total_force = sum(knot.fs[j] for j in in_contact)
    translation = (next_knot.p - knot.p) / h - problem.c_f * s * (R @ total_force)
    for i in range(2):
        prog.AddConstraint(translation[i] == 0)

    torque = 0
    for j in in_contact:
        _, _, normal = problem.face(mode[j].face_idx)
        contact_point = knot.xs[j] - problem.finger_radius * normal
        torque = torque + contact_point[0] * knot.fs[j][1] - contact_point[1] * knot.fs[j][0]
    angular_velocity = (
        knot.cos_th * next_knot.sin_th - knot.sin_th * next_knot.cos_th
    ) / h
    prog.AddConstraint(angular_velocity - problem.c_tau * s * torque == 0)


def _add_cost_between_knot_points(
    prog: MathematicalProgram,
    problem: MultiFingerPushingProblem,
    knot: KnotPoint,
    next_knot: KnotPoint,
) -> None:
    """Adds the weighted sum of ‖pₖ₊₁ − pₖ‖², the change in (cos θ, sin θ), ‖xⱼₖ₊₁ − xⱼₖ‖² and ‖s fⱼₖ‖²."""
    object_displacement = next_knot.p - knot.p
    rotation_change = np.array(
        [next_knot.cos_th - knot.cos_th, next_knot.sin_th - knot.sin_th]
    )
    finger_displacements = (next_knot.xs - knot.xs).flatten()
    forces = knot.fs.flatten()
    prog.AddQuadraticCost(
        problem.object_displacement_weight * (object_displacement @ object_displacement)
        + problem.rotation_change_weight * (rotation_change @ rotation_change)
        + problem.finger_displacement_weight * (finger_displacements @ finger_displacements)
        + problem.force_weight * problem.force_scale**2 * (forces @ forces),
        is_convex=True,
    )
