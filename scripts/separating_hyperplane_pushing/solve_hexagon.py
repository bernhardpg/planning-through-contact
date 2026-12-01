"""Pushes a hexagon with one finger, with the GCS over regions and with SNOPT alone.

The GCS has four regions of finger positions (left, right, above and below the hexagon), each with
a no-contact and a contact vertex. SNOPT alone solves the program with complementarity
constraints, started from a straight line and from random guesses. The script prints the costs,
times and success of each, and saves a GIF of each.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/separating_hyperplane_pushing/solve_hexagon.py
"""

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydrake.solvers import MathematicalProgram, SnoptSolver

from planning_through_contact.experiments.utils import get_default_plan_config
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.separating_hyperplane_gcs import (
    build_pushing_gcs,
    plan,
)
from planning_through_contact.planning.planar.separating_hyperplane_pushing import (
    PushingProblem,
    Region,
    add_complementarity_constraints,
    add_knot_point_variables,
    compute_depth_inside_grown_object,
)
from planning_through_contact.visualize.separating_hyperplane_pushing import (
    animate_trajectories,
)

HEXAGON_CIRCUMRADIUS = 0.1
TIME_STEP = 0.5
WORKSPACE_HALF_WIDTH = 0.5
# The weights of the published planner (experiments/utils.py), applied to squared terms.
OBJECT_DISPLACEMENT_WEIGHT = 100.0
ROTATION_CHANGE_WEIGHT = 100.0
FINGER_DISPLACEMENT_WEIGHT = 10.0
FORCE_WEIGHT = 1e5
# Each region is a cone around a direction, with this half angle, so neighbouring regions overlap.
REGION_HALF_ANGLE = np.deg2rad(60)
REGION_DIRECTIONS = [np.pi, 0.0, np.pi / 2, -np.pi / 2]  # left, right, above, below
NEIGHBOURING_REGIONS = [(0, 2), (0, 3), (1, 2), (1, 3)]
NUM_KNOT_POINTS_PER_VERTEX = 3
NUM_CONTACT_PHASES = 1
NUM_KNOT_POINTS_WITHOUT_GCS = 7
NUM_RANDOM_GUESSES = 3
MULTIPLY_LINEAR_CONSTRAINTS = False
INITIAL_POSE = PlanarPose(0.0, 0.0, 0.0)
INITIAL_FINGER_POSITION = np.array([-0.2, 0.0])
TARGET_POSE = PlanarPose(0.1, 0.0, 0.0)
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/separating_hyperplane_pushing")
OTHER_SOLVES_LOG = Path(
    "/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/"
    "37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/other_solves.log"
)


def main() -> None:
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")
    start = datetime.now()
    problem = _make_problem()

    pushing_gcs = build_pushing_gcs(
        problem,
        _make_regions(),
        NEIGHBOURING_REGIONS,
        NUM_KNOT_POINTS_PER_VERTEX,
        NUM_CONTACT_PHASES,
        INITIAL_POSE,
        INITIAL_FINGER_POSITION,
        TARGET_POSE,
        multiply_linear_constraints=MULTIPLY_LINEAR_CONSTRAINTS,
    )
    result = plan(problem, pushing_gcs)
    max_depth = max(
        compute_depth_inside_grown_object(problem, z[4:6])
        for z in result.restricted_knot_points
    )
    print(
        f"GCS: relaxed_success={result.relaxed_success} L={result.relaxed_cost:.4g} "
        f"mosek_time={result.relaxed_mosek_time:.2f}s\n"
        f"  path: {[mode.name() for mode in result.path_modes]}\n"
        f"  restriction: success={result.restricted_success} cost={result.restricted_cost:.4g} "
        f"max_depth_inside_P={1000 * max_depth:.1f}mm\n"
        f"  rounded: success={result.rounded_success} U={result.rounded_cost:.4g} "
        f"gap={100 * (result.rounded_cost - result.relaxed_cost) / result.relaxed_cost:.1f}% "
        f"snopt_wall_time={result.rounding_wall_time:.2f}s",
        flush=True,
    )
    animate_trajectories(
        problem.object_vertices,
        problem.finger_radius,
        TARGET_POSE,
        [
            ("restriction (first moments)", result.restricted_knot_points),
            ("rounded (SNOPT)", result.rounded_knot_points),
        ],
        output_dir / "gcs.gif",
    )

    best_knot_points = _solve_with_snopt_only(problem)
    animate_trajectories(
        problem.object_vertices,
        problem.finger_radius,
        TARGET_POSE,
        [("SNOPT only, best", best_knot_points)],
        output_dir / "snopt_only.gif",
    )
    with OTHER_SOLVES_LOG.open("a") as log:
        log.write(f"{start:%H:%M:%S} {datetime.now():%H:%M:%S} solve_hexagon.py\n")


def _solve_with_snopt_only(problem: PushingProblem) -> list[npt.NDArray[np.float64]]:
    """Solves the complementarity program with SNOPT from each guess and returns the best solution.

    The guesses are a straight line (the object pose interpolated, the finger still at its start)
    and random knot point values in the workspace.
    """
    prog = MathematicalProgram()
    knots = add_knot_point_variables(prog, NUM_KNOT_POINTS_WITHOUT_GCS, "knot")
    add_complementarity_constraints(prog, problem, knots)
    prog.AddLinearEqualityConstraint(
        knots[0].object_pose_and_finger(),
        np.concatenate([_pose_values(INITIAL_POSE), INITIAL_FINGER_POSITION]),
    )
    prog.AddLinearEqualityConstraint(knots[-1].object_pose(), _pose_values(TARGET_POSE))

    all_variables = np.concatenate([knot.all() for knot in knots])
    rng = np.random.default_rng(0)
    guesses = [("straight line", _straight_line_guess(len(knots)))] + [
        (f"random {i}", rng.uniform(-WORKSPACE_HALF_WIDTH, WORKSPACE_HALF_WIDTH, all_variables.size))
        for i in range(NUM_RANDOM_GUESSES)
    ]
    best_cost, best_knot_points = np.inf, None
    for name, guess_values in guesses:
        guess = np.zeros(prog.num_vars())
        guess[prog.FindDecisionVariableIndices(all_variables)] = guess_values
        start = time.time()
        result = SnoptSolver().Solve(prog, guess)
        wall_time = time.time() - start
        print(
            f"SNOPT only, {name}: success={result.is_success()} "
            f"cost={result.get_optimal_cost():.4g} wall_time={wall_time:.2f}s",
            flush=True,
        )
        if result.is_success() and result.get_optimal_cost() < best_cost:
            best_cost = result.get_optimal_cost()
            best_knot_points = [result.GetSolution(knot.all()) for knot in knots]
    if best_knot_points is None:
        raise RuntimeError("SNOPT found no feasible solution from any guess.")
    return best_knot_points


def _straight_line_guess(num_knot_points: int) -> npt.NDArray[np.float64]:
    """Returns knot point values with the object pose interpolated and the finger still.

    The hyperplane coefficients are a = −x₀/‖x₀‖², which give aᵀ(0 − x₀) = 1, and all forces are 0.
    """
    x0 = INITIAL_FINGER_POSITION
    a0 = -x0 / (x0 @ x0)
    values = []
    for s in np.linspace(0, 1, num_knot_points):
        p = (1 - s) * np.array([INITIAL_POSE.x, INITIAL_POSE.y]) + s * np.array(
            [TARGET_POSE.x, TARGET_POSE.y]
        )
        theta = (1 - s) * INITIAL_POSE.theta + s * TARGET_POSE.theta
        values.append(
            np.concatenate([p, [np.cos(theta), np.sin(theta)], x0, a0, np.zeros(4)])
        )
    return np.concatenate(values)


def _make_problem() -> PushingProblem:
    dynamics_config = get_default_plan_config(slider_type="box").dynamics_config
    angles = np.deg2rad(np.arange(0, 360, 60))
    hexagon = HEXAGON_CIRCUMRADIUS * np.column_stack([np.cos(angles), np.sin(angles)])
    tau_max = dynamics_config.f_max * HEXAGON_CIRCUMRADIUS * dynamics_config.integration_constant
    return PushingProblem(
        object_vertices=hexagon,
        finger_radius=dynamics_config.pusher_radius,
        finger_object_friction_coeff=dynamics_config.friction_coeff_slider_pusher,
        c_f=dynamics_config.f_max**-2,
        c_tau=tau_max**-2,
        force_scale=dynamics_config.force_scale,
        time_step=TIME_STEP,
        workspace_half_width=WORKSPACE_HALF_WIDTH,
        object_displacement_weight=OBJECT_DISPLACEMENT_WEIGHT,
        rotation_change_weight=ROTATION_CHANGE_WEIGHT,
        finger_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
        force_weight=FORCE_WEIGHT,
    )


def _make_regions() -> list[Region]:
    """Returns one cone per direction φ: the points within REGION_HALF_ANGLE of the ray at φ.

    The cone is {z : (S u₊)ᵀz ≤ 0, −(S u₋)ᵀz ≤ 0}, with u± the unit vectors at φ ± the half angle
    and S the rotation by π/2.
    """
    S = np.array([[0.0, -1.0], [1.0, 0.0]])

    def unit(angle: float) -> npt.NDArray[np.float64]:
        return np.array([np.cos(angle), np.sin(angle)])

    return [
        Region(
            D=np.vstack([S @ unit(phi + REGION_HALF_ANGLE), -S @ unit(phi - REGION_HALF_ANGLE)]),
            e=np.zeros(2),
        )
        for phi in REGION_DIRECTIONS
    ]


def _pose_values(pose: PlanarPose) -> npt.NDArray[np.float64]:
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


if __name__ == "__main__":
    main()
