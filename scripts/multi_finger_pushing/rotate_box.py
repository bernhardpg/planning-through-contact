"""Moves the default box with two fingers from the origin to each of a list of target poses.

METHOD chooses the relaxation: "product_graph" is the GCS with one vertex per pair of finger
states, and "time_expanded" has one time-expanded graph per finger. The script plans, prints the
costs, times and modes per target, and saves a GIF of the relaxed and the rounded trajectory.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/multi_finger_pushing/rotate_box.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np

from planning_through_contact.experiments.utils import get_default_plan_config
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    MultiFingerPushingProblem,
    mode_name,
)
from planning_through_contact.planning.planar import multi_finger_pushing_time_expanded
from planning_through_contact.planning.planar.multi_finger_pushing_gcs import (
    build_pushing_gcs,
    plan,
)
from planning_through_contact.visualize.multi_finger_pushing import animate_trajectories

TIME_STEP = 1.0
WORKSPACE_HALF_WIDTH = 0.5
# The weights of the published planner (experiments/utils.py), applied to squared terms.
OBJECT_DISPLACEMENT_WEIGHT = 100.0
ROTATION_CHANGE_WEIGHT = 100.0
FINGER_DISPLACEMENT_WEIGHT = 10.0
FORCE_WEIGHT = 1e5
METHOD = "time_expanded"
NUM_FINGERS = 2
NUM_KNOT_POINTS_PER_VERTEX = 3
NUM_SEGMENTS = 6
MULTIPLY_LINEAR_CONSTRAINTS = False
NUM_MOSEK_THREADS = 8
INITIAL_POSE = PlanarPose(0.0, 0.0, 0.0)
# Finger j starts at row j: left of the box, then right of it.
INITIAL_FINGER_POSITIONS = np.array([[-0.2, 0.0], [0.2, 0.0]])
TARGET_POSES = [
    PlanarPose(0.0, 0.0, np.pi / 2),
    PlanarPose(0.0, 0.0, -np.pi / 2),
    PlanarPose(0.0, 0.0, np.pi / 4),
    PlanarPose(0.1, 0.0, 0.0),
    PlanarPose(0.0, 0.1, 0.0),
    PlanarPose(0.1, 0.1, np.pi / 4),
    PlanarPose(-0.1, 0.05, np.pi / 3),
    PlanarPose(0.05, -0.1, -np.pi / 3),
]
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/multi_finger_pushing")
OTHER_SOLVES_LOG = Path(
    "/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/"
    "37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/other_solves.log"
)


def main() -> None:
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")
    start = datetime.now()
    for idx, target_pose in enumerate(TARGET_POSES):
        print(f"case {idx}: target {target_pose}")
        gif_path = output_dir / f"case_{idx}_{METHOD}.gif"
        if METHOD == "product_graph":
            _plan_with_product_graph(NUM_FINGERS, target_pose, gif_path)
        elif METHOD == "time_expanded":
            _plan_with_time_expanded_graphs(NUM_FINGERS, target_pose, gif_path)
        else:
            raise ValueError(f"Unknown METHOD {METHOD!r}. Use 'product_graph' or 'time_expanded'.")
    with OTHER_SOLVES_LOG.open("a") as log:
        log.write(f"{start:%H:%M:%S} {datetime.now():%H:%M:%S} rotate_box.py\n")


def _plan_with_time_expanded_graphs(
    num_fingers: int, target_pose: PlanarPose, gif_path: Path
) -> None:
    problem = _make_problem(num_fingers)
    result = multi_finger_pushing_time_expanded.plan(
        problem,
        NUM_SEGMENTS,
        NUM_KNOT_POINTS_PER_VERTEX,
        INITIAL_POSE,
        INITIAL_FINGER_POSITIONS[:num_fingers],
        target_pose,
        NUM_MOSEK_THREADS,
    )
    gap = (result.rounded_cost - result.relaxed_cost) / result.relaxed_cost
    print(
        f"time-expanded, {num_fingers} fingers, {NUM_SEGMENTS} segments:\n"
        f"  relaxed: success={result.relaxed_success} L={result.relaxed_cost:.4g} "
        f"mosek_time={result.relaxed_mosek_time:.2f}s\n"
        f"  modes: {[mode_name(mode) for mode in result.modes]}\n"
        f"  rounded: success={result.rounded_success} U={result.rounded_cost:.4g} "
        f"gap={100 * gap:.1f}% snopt_wall_time={result.rounding_wall_time:.2f}s",
        flush=True,
    )
    animate_trajectories(
        problem.object_vertices,
        num_fingers,
        problem.finger_radius,
        target_pose,
        [
            ("relaxed (first moments)", result.relaxed_knot_points),
            ("rounded (SNOPT)", result.rounded_knot_points),
        ],
        gif_path,
    )


def _plan_with_product_graph(num_fingers: int, target_pose: PlanarPose, gif_path: Path) -> None:
    problem = _make_problem(num_fingers)
    pushing_gcs = build_pushing_gcs(
        problem,
        NUM_KNOT_POINTS_PER_VERTEX,
        INITIAL_POSE,
        INITIAL_FINGER_POSITIONS[:num_fingers],
        target_pose,
        multiply_linear_constraints=MULTIPLY_LINEAR_CONSTRAINTS,
    )
    print(
        f"{num_fingers} finger(s): {len(pushing_gcs.vertex_programs)} vertices, "
        f"{len(pushing_gcs.gcs.Edges())} edges",
        flush=True,
    )
    result = plan(problem, pushing_gcs, NUM_MOSEK_THREADS)
    gap = (result.rounded_cost - result.relaxed_cost) / result.relaxed_cost
    print(
        f"  relaxed: success={result.relaxed_success} L={result.relaxed_cost:.4g} "
        f"mosek_time={result.relaxed_mosek_time:.2f}s\n"
        f"  path: {[mode_name(mode) for mode in result.path_modes]}\n"
        f"  restriction: success={result.restricted_success} cost={result.restricted_cost:.4g}\n"
        f"  rounded: success={result.rounded_success} U={result.rounded_cost:.4g} "
        f"gap={100 * gap:.1f}% snopt_wall_time={result.rounding_wall_time:.2f}s",
        flush=True,
    )
    animate_trajectories(
        problem.object_vertices,
        num_fingers,
        problem.finger_radius,
        target_pose,
        [
            ("restriction (first moments)", result.restricted_knot_points),
            ("rounded (SNOPT)", result.rounded_knot_points),
        ],
        gif_path,
    )


def _make_problem(num_fingers: int) -> MultiFingerPushingProblem:
    dynamics_config = get_default_plan_config(slider_type="box").dynamics_config
    box = dynamics_config.slider.geometry
    half_width, half_height = box.width / 2, box.height / 2
    box_vertices = np.array(
        [[half_width, -half_height], [half_width, half_height], [-half_width, half_height], [-half_width, -half_height]]
    )
    return MultiFingerPushingProblem(
        object_vertices=box_vertices,
        num_fingers=num_fingers,
        finger_radius=dynamics_config.pusher_radius,
        finger_object_friction_coeff=dynamics_config.friction_coeff_slider_pusher,
        c_f=dynamics_config.f_max**-2,
        c_tau=dynamics_config.tau_max**-2,
        force_scale=dynamics_config.force_scale,
        time_step=TIME_STEP,
        workspace_half_width=WORKSPACE_HALF_WIDTH,
        object_displacement_weight=OBJECT_DISPLACEMENT_WEIGHT,
        rotation_change_weight=ROTATION_CHANGE_WEIGHT,
        finger_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
        force_weight=FORCE_WEIGHT,
    )


if __name__ == "__main__":
    main()
