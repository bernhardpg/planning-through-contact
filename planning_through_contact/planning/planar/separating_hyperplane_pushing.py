"""Planar pushing of a convex polygon by one finger, with a separating hyperplane between them.

All finger positions are in the object frame B, whose origin is the object's center of mass. Let
the finger be a disk of radius r with center x ∈ ℝ², and let P be the object grown by r: its edges
moved outward by r, with sharp corners. The finger does not penetrate the object if x lies outside
the interior of P. Write P = {z : G z ≤ g} with one row per edge, and let w₁, …, w_M be the
vertices of P.

At knot point k the variables are the object's position pₖ ∈ ℝ² and orientation
(cos θₖ, sin θₖ) in the world frame, the finger position xₖ, the hyperplane coefficients
aₖ ∈ ℝ², the force on the object fₖ ∈ ℝ² in frame B divided by a constant force scale s, and
scalars μₖ ≥ 0 and βₖ for its normal and tangential parts.

The separating hyperplane is normalized at the origin of B, which lies in the interior of P, so

    aₖᵀ(0 − wₘ) ≤ 1        for every vertex wₘ of P
    aₖᵀ(0 − xₖ) ≥ 1

hold for some aₖ if and only if xₖ lies outside the interior of P. If xₖ also lies in P, it lies on
the boundary of P, and −aₖ is an outward normal of P there. The force is then

    fₖ = μₖ aₖ + βₖ S aₖ,   −ν μₖ ≤ βₖ ≤ ν μₖ

with S the rotation by π/2 and ν the friction coefficient between the finger and the object.

A trajectory is a sequence of knot points in one of three forms:
- no contact: f = 0, the object is still, and the finger moves in a region {z : D z ≤ e}
- in contact: x ∈ P and x fixed in B, the object moves by the quasi-static dynamics
- complementarity: contact and no contact in one program, through μₖ (g − G xₖ) ≥ 0

Every constraint is at most bilinear.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import MathematicalProgram

S = np.array([[0.0, -1.0], [1.0, 0.0]])


@dataclass(frozen=True)
class PushingProblem:
    """A convex polygon on a table, pushed by one finger, with quasi-static dynamics.

    With time step h and force scale s, (pₖ₊₁ − pₖ)/h = c_f s Rₖ fₖ and ω̂ₖ = c_τ s xₖ × fₖ, where
    Rₖ is the object's orientation and ω̂ₖ the first-order approximation
    (cos θₖ sin θₖ₊₁ − sin θₖ cos θₖ₊₁)/h of its angular velocity. The object's vertices are given
    counterclockwise in frame B, with the origin in the interior. Positions are bounded by
    workspace_half_width in each coordinate. The cost weights multiply the squared terms of the
    cost between consecutive knot points.
    """

    object_vertices: npt.NDArray[np.float64]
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
    def grown_object_halfspaces(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Returns (G, g) with P = {z : G z ≤ g}, the object grown by the finger radius.

        Each row of G is the outward unit normal nₑ of an edge from vᵢ to vᵢ₊₁, and
        gₑ = nₑᵀvᵢ + r.
        """
        edges = np.roll(self.object_vertices, -1, axis=0) - self.object_vertices
        normals = -(edges @ S.T)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        offsets = np.sum(normals * self.object_vertices, axis=1) + self.finger_radius
        return normals, offsets

    @property
    def grown_object_vertices(self) -> npt.NDArray[np.float64]:
        """Returns the vertices of P as rows, each the intersection of two consecutive edge lines."""
        G, g = self.grown_object_halfspaces
        return np.array(
            [
                np.linalg.solve(np.vstack([G[i - 1], G[i]]), np.array([g[i - 1], g[i]]))
                for i in range(len(G))
            ]
        )


class Region(NamedTuple):
    """The convex polygon {z : D z ≤ e} of finger positions in frame B."""

    D: npt.NDArray[np.float64]
    e: npt.NDArray[np.float64]


class KnotPointVariables(NamedTuple):
    """The decision variables of one knot point, named as in the module docstring."""

    p: npt.NDArray[np.object_]
    cos_th: object
    sin_th: object
    x: npt.NDArray[np.object_]
    a: npt.NDArray[np.object_]
    f: npt.NDArray[np.object_]
    mu: object
    beta: object

    def all(self) -> npt.NDArray[np.object_]:
        return np.concatenate(
            [self.p, [self.cos_th, self.sin_th], self.x, self.a, self.f, [self.mu, self.beta]]
        )

    def object_pose(self) -> npt.NDArray[np.object_]:
        """Returns (p, cos θ, sin θ)."""
        return np.concatenate([self.p, [self.cos_th, self.sin_th]])

    def object_pose_and_finger(self) -> npt.NDArray[np.object_]:
        """Returns (p, cos θ, sin θ, x)."""
        return np.concatenate([self.object_pose(), self.x])


def add_knot_point_variables(
    prog: MathematicalProgram, num_knot_points: int, name: str
) -> list[KnotPointVariables]:
    """Returns new variables for num_knot_points knot points, with names that start with name."""
    return [
        KnotPointVariables(
            p=prog.NewContinuousVariables(2, f"{name}_p_{k}"),
            cos_th=prog.NewContinuousVariables(1, f"{name}_cos_th_{k}")[0],
            sin_th=prog.NewContinuousVariables(1, f"{name}_sin_th_{k}")[0],
            x=prog.NewContinuousVariables(2, f"{name}_x_{k}"),
            a=prog.NewContinuousVariables(2, f"{name}_a_{k}"),
            f=prog.NewContinuousVariables(2, f"{name}_f_{k}"),
            mu=prog.NewContinuousVariables(1, f"{name}_mu_{k}")[0],
            beta=prog.NewContinuousVariables(1, f"{name}_beta_{k}")[0],
        )
        for k in range(num_knot_points)
    ]


def add_no_contact_constraints(
    prog: MathematicalProgram,
    problem: PushingProblem,
    knots: list[KnotPointVariables],
    region: Region,
) -> None:
    """Adds f = μ = β = 0, a still object, and the finger in region and outside P, with the cost."""
    for knot in knots:
        _add_pose_and_hyperplane_constraints(prog, problem, knot)
        _add_region_constraints(prog, knot, region)
        prog.AddBoundingBoxConstraint(0, 0, np.concatenate([knot.f, [knot.mu, knot.beta]]))
    for knot, next_knot in zip(knots[:-1], knots[1:]):
        prog.AddLinearEqualityConstraint(
            next_knot.object_pose() - knot.object_pose(), np.zeros(4)
        )
        _add_cost_between_knot_points(prog, problem, knot, next_knot)


def add_contact_constraints(
    prog: MathematicalProgram,
    problem: PushingProblem,
    knots: list[KnotPointVariables],
    region: Region,
) -> None:
    """Adds the finger on the boundary of P and fixed in B, pushing the object, with the cost.

    x ∈ P is linear, and with the separating hyperplane it puts x on the boundary of P.
    """
    G, g = problem.grown_object_halfspaces
    for knot in knots:
        _add_pose_and_hyperplane_constraints(prog, problem, knot)
        _add_region_constraints(prog, knot, region)
        prog.AddLinearConstraint(G, np.full(len(g), -np.inf), g, knot.x)
        _add_force_constraints(prog, problem, knot)
    for knot, next_knot in zip(knots[:-1], knots[1:]):
        prog.AddLinearEqualityConstraint(next_knot.x - knot.x, np.zeros(2))
        _add_quasi_static_dynamics(prog, problem, knot, next_knot)
        _add_cost_between_knot_points(prog, problem, knot, next_knot)


def add_complementarity_constraints(
    prog: MathematicalProgram, problem: PushingProblem, knots: list[KnotPointVariables]
) -> None:
    """Adds contact and no contact in one program, with the finger anywhere outside P, and the cost.

    Contact is μₖ (g − G xₖ) ≥ 0 row by row, and sticking is μₖ (xₖ₊₁ − xₖ) = 0.
    """
    G, g = problem.grown_object_halfspaces
    for knot in knots:
        _add_pose_and_hyperplane_constraints(prog, problem, knot)
        _add_force_constraints(prog, problem, knot)
        for G_row, g_row in zip(G, g):
            prog.AddConstraint(knot.mu * (g_row - G_row @ knot.x) >= 0)
    for knot, next_knot in zip(knots[:-1], knots[1:]):
        for i in range(2):
            prog.AddConstraint(knot.mu * (next_knot.x[i] - knot.x[i]) == 0)
        _add_quasi_static_dynamics(prog, problem, knot, next_knot)
        _add_cost_between_knot_points(prog, problem, knot, next_knot)


def compute_depth_inside_grown_object(
    problem: PushingProblem, finger_position: npt.NDArray[np.float64]
) -> float:
    """Returns how far x lies inside P, the minimum over edges of g − G x, or 0 outside P."""
    G, g = problem.grown_object_halfspaces
    return max(0.0, float(np.min(g - G @ finger_position)))


def _add_pose_and_hyperplane_constraints(
    prog: MathematicalProgram, problem: PushingProblem, knot: KnotPointVariables
) -> None:
    bound = problem.workspace_half_width
    prog.AddConstraint(knot.cos_th**2 + knot.sin_th**2 == 1)
    prog.AddBoundingBoxConstraint(-1, 1, np.array([knot.cos_th, knot.sin_th]))
    prog.AddBoundingBoxConstraint(-bound, bound, knot.p)
    prog.AddBoundingBoxConstraint(-bound, bound, knot.x)

    # aᵀ(0 − wₘ) ≤ 1 and aᵀ(0 − x) ≥ 1.
    W = problem.grown_object_vertices
    prog.AddLinearConstraint(-W, np.full(len(W), -np.inf), np.ones(len(W)), knot.a)
    prog.AddConstraint(-knot.a @ knot.x >= 1)


def _add_region_constraints(
    prog: MathematicalProgram, knot: KnotPointVariables, region: Region
) -> None:
    prog.AddLinearConstraint(region.D, np.full(len(region.e), -np.inf), region.e, knot.x)


def _add_force_constraints(
    prog: MathematicalProgram, problem: PushingProblem, knot: KnotPointVariables
) -> None:
    """Adds f = μ a + β S a, with μ ≥ 0 and −ν μ ≤ β ≤ ν μ."""
    nu = problem.finger_object_friction_coeff
    prog.AddBoundingBoxConstraint(0, np.inf, knot.mu)
    prog.AddLinearConstraint(knot.beta <= nu * knot.mu)
    prog.AddLinearConstraint(-nu * knot.mu <= knot.beta)
    force = knot.mu * knot.a + knot.beta * (S @ knot.a)
    for i in range(2):
        prog.AddConstraint(knot.f[i] - force[i] == 0)


def _add_quasi_static_dynamics(
    prog: MathematicalProgram,
    problem: PushingProblem,
    knot: KnotPointVariables,
    next_knot: KnotPointVariables,
) -> None:
    """Adds (pₖ₊₁ − pₖ)/h = c_f s Rₖ fₖ and (cos θₖ sin θₖ₊₁ − sin θₖ cos θₖ₊₁)/h = c_τ s xₖ × fₖ."""
    h = problem.time_step
    s = problem.force_scale
    R = np.array([[knot.cos_th, -knot.sin_th], [knot.sin_th, knot.cos_th]])
    translation = (next_knot.p - knot.p) / h - problem.c_f * s * (R @ knot.f)
    for i in range(2):
        prog.AddConstraint(translation[i] == 0)

    angular_velocity = (
        knot.cos_th * next_knot.sin_th - knot.sin_th * next_knot.cos_th
    ) / h
    torque = knot.x[0] * knot.f[1] - knot.x[1] * knot.f[0]
    prog.AddConstraint(angular_velocity - problem.c_tau * s * torque == 0)


def _add_cost_between_knot_points(
    prog: MathematicalProgram,
    problem: PushingProblem,
    knot: KnotPointVariables,
    next_knot: KnotPointVariables,
) -> None:
    """Adds the weighted sum of ‖pₖ₊₁ − pₖ‖², ‖(cos θ, sin θ)ₖ₊₁ − (cos θ, sin θ)ₖ‖², ‖xₖ₊₁ − xₖ‖² and ‖s fₖ‖²."""
    object_displacement = next_knot.p - knot.p
    rotation_change = np.array(
        [next_knot.cos_th - knot.cos_th, next_knot.sin_th - knot.sin_th]
    )
    finger_displacement = next_knot.x - knot.x
    prog.AddQuadraticCost(
        problem.object_displacement_weight * (object_displacement @ object_displacement)
        + problem.rotation_change_weight * (rotation_change @ rotation_change)
        + problem.finger_displacement_weight * (finger_displacement @ finger_displacement)
        + problem.force_weight * problem.force_scale**2 * (knot.f @ knot.f),
        is_convex=True,
    )
