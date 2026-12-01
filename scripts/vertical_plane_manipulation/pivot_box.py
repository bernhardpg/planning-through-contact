"""Pivots a box lying flat on the table by 90° onto its short side, with NUM_FINGERS fingers.

The box is 0.2 m wide and 0.1 m high, lying on its long face with its center at (0, 0.05). The
target has the box standing on its short side, rotated by −90° about its bottom right corner. The
script plans with one time-expanded graph for the object's table states and one per finger, rounds
with SNOPT, prints the costs, times and states, and saves a GIF of the relaxed and the rounded
trajectory. Fixed state sequences of this and other tasks are solved by solve_cases.py.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/vertical_plane_manipulation/pivot_box.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    VerticalPlaneProblem,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    plan,
)
from planning_through_contact.visualize.multi_finger_pushing import animate_trajectories

BOX_WIDTH = 0.2
BOX_HEIGHT = 0.1
MASS = 0.1
GRAVITY = 9.81
TABLE_FRICTION_COEFF = 0.5
FINGER_RADIUS = 0.015
FINGER_OBJECT_FRICTION_COEFF = 0.5
WORKSPACE_HALF_WIDTH = 0.5
OBJECT_DISPLACEMENT_WEIGHT = 100.0
ROTATION_CHANGE_WEIGHT = 100.0
FINGER_DISPLACEMENT_WEIGHT = 10.0
FORCE_WEIGHT = 1.0
TABLE_FORCE_WEIGHT = 0.1
NUM_FINGERS = 2
NUM_SEGMENTS = 4
ALLOW_SLIDING = False
NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_MOSEK_THREADS = 8
INITIAL_POSE = PlanarPose(0.0, BOX_HEIGHT / 2, 0.0)
# Finger j starts at row j, in the box frame: left of the box, then above it.
INITIAL_FINGER_POSITIONS = np.array([[-0.2, 0.0], [0.0, 0.15]])
TARGET_POSE = PlanarPose(BOX_WIDTH / 2 + BOX_HEIGHT / 2, BOX_WIDTH / 2, -np.pi / 2)
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation")


def main() -> None:
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")
    problem = _make_problem()
    relaxed_knot_points, rounded_knot_points, rounded_success = _plan_time_expanded(problem)
    n = NUM_KNOT_POINTS_PER_SEGMENT
    animate_trajectories(
        problem.object_vertices,
        NUM_FINGERS,
        FINGER_RADIUS,
        TARGET_POSE,
        [
            ("relaxed (first moments)", drop_repeated_knot_points(relaxed_knot_points, n)),
            (
                f"rounded (SNOPT {'succeeded' if rounded_success else 'FAILED'})",
                drop_repeated_knot_points(rounded_knot_points, n),
            ),
        ],
        output_dir / "pivot_box.gif",
        table_height=0.0,
    )


def _plan_time_expanded(problem: VerticalPlaneProblem) -> tuple[list, list, bool]:
    result = plan(
        problem,
        NUM_SEGMENTS,
        NUM_KNOT_POINTS_PER_SEGMENT,
        INITIAL_POSE,
        INITIAL_FINGER_POSITIONS[:NUM_FINGERS],
        TARGET_POSE,
        ALLOW_SLIDING,
        NUM_MOSEK_THREADS,
    )
    gap = (result.rounded_cost - result.relaxed_cost) / result.relaxed_cost
    print(
        f"relaxed: success={result.relaxed_success} L={result.relaxed_cost:.4g} "
        f"mosek_time={result.relaxed_mosek_time:.2f}s\n"
        f"object states: {[state.name() for state in result.object_states]}\n"
        f"finger states: {[[state.name() for state in states] for states in result.finger_states]}\n"
        f"rounded: success={result.rounded_success} U={result.rounded_cost:.4g} "
        f"gap={100 * gap:.1f}% snopt_wall_time={result.rounding_wall_time:.2f}s",
        flush=True,
    )
    return result.relaxed_knot_points, result.rounded_knot_points, result.rounded_success


def _pose_values(pose: PlanarPose) -> np.ndarray:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


def _make_problem() -> VerticalPlaneProblem:
    half_width, half_height = BOX_WIDTH / 2, BOX_HEIGHT / 2
    return VerticalPlaneProblem(
        object_vertices=np.array(
            [
                [half_width, -half_height],
                [half_width, half_height],
                [-half_width, half_height],
                [-half_width, -half_height],
            ]
        ),
        mass=MASS,
        gravity=GRAVITY,
        table_friction_coeff=TABLE_FRICTION_COEFF,
        table_edge_x=np.inf,
        num_fingers=NUM_FINGERS,
        finger_radius=FINGER_RADIUS,
        finger_object_friction_coeff=FINGER_OBJECT_FRICTION_COEFF,
        workspace_half_width=WORKSPACE_HALF_WIDTH,
        object_displacement_weight=OBJECT_DISPLACEMENT_WEIGHT,
        rotation_change_weight=ROTATION_CHANGE_WEIGHT,
        finger_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
        force_weight=FORCE_WEIGHT,
        table_force_weight=TABLE_FORCE_WEIGHT,
    )


if __name__ == "__main__":
    main()
