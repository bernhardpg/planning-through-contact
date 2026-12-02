"""Plans Push-T for plans 0 to 2 of get_default_experiment_plans(0, 8) with the time-expanded graph
of one_finger_pushing_time_expanded, prints the bound, the rounding and the times per plan, and
saves a GIF of the restriction and the SNOPT solution of the best candidate.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/push_t_graph/plan_push_t_with_graph.py <output folder> [plan index ...]
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np

from planning_through_contact.experiments.utils import (
    get_default_experiment_plans,
    get_default_plan_config,
)
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar import one_finger_pushing_time_expanded
from planning_through_contact.planning.planar.multi_finger_pushing import (
    MultiFingerPushingProblem,
    drop_repeated_knot_points,
)
from planning_through_contact.visualize.multi_finger_pushing import animate_trajectories

logging.getLogger("drake").setLevel(logging.WARNING)

# The time step of a contact mode of the published planner: 4 s over 3 knot points.
TIME_STEP = 2.0
WORKSPACE_HALF_WIDTH = 0.6
# The weights of the published planner (experiments/utils.py), applied to squared terms, as in
# scripts/multi_finger_pushing/rotate_box.py.
OBJECT_DISPLACEMENT_WEIGHT = 100.0
ROTATION_CHANGE_WEIGHT = 100.0
FINGER_DISPLACEMENT_WEIGHT = 10.0
FORCE_WEIGHT = 1e5
NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_SEGMENTS = 12
NUM_SAMPLED_PATHS = 20
NUM_MOSEK_THREADS = 2


def main() -> None:
    output_dir = Path(sys.argv[1])
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_indices = [int(a) for a in sys.argv[2:]] or [0, 1, 2]
    config = get_default_plan_config(slider_type="tee", pusher_radius=0.015, use_case="normal")
    plans = get_default_experiment_plans(0, 8, config)
    problem = _make_problem(config)
    for idx in plan_indices:
        start_and_goal = plans[idx]
        initial_pose = start_and_goal.slider_initial_pose
        target_pose = start_and_goal.slider_target_pose
        initial_finger_position = _in_object_frame(start_and_goal.pusher_initial_pose, initial_pose)
        target_finger_position = _in_object_frame(start_and_goal.pusher_target_pose, target_pose)
        print(f"plan {idx}: start {initial_pose}, target {target_pose}", flush=True)
        wall_start = time.time()
        result = one_finger_pushing_time_expanded.plan(
            problem,
            NUM_SEGMENTS,
            NUM_KNOT_POINTS_PER_SEGMENT,
            initial_pose,
            initial_finger_position,
            target_pose,
            target_finger_position,
            NUM_SAMPLED_PATHS,
            NUM_MOSEK_THREADS,
        )
        wall_time = time.time() - wall_start
        best = result.best
        num_rounded = sum(c.rounded.success for c in result.candidates)
        gap = (best.rounded.cost - result.relaxed_cost) / result.relaxed_cost
        print(
            f"plan {idx}: L={result.relaxed_cost:.4f} status={result.relaxed_status} "
            f"mosek_time={result.relaxed_mosek_time:.1f}s build_time={result.graph_build_wall_time:.1f}s\n"
            f"  candidates: {len(result.candidates)} tried, {num_rounded} rounded by SNOPT\n"
            + "".join(
                f"    restriction={c.restriction.cost:.4f} ({c.restriction.success}, "
                f"{c.restriction.mosek_time:.2f}s) snopt U={c.rounded.cost:.4f} ({c.rounded.success}, "
                f"{c.rounded.wall_time:.2f}s) states={[s.name() for s in c.finger_states]}\n"
                for c in result.candidates
            )
            + f"  best U={best.rounded.cost:.4f} success={best.rounded.success} gap={100 * gap:.1f}% "
            f"wall_time={wall_time:.1f}s",
            flush=True,
        )
        animate_trajectories(
            problem.object_vertices,
            1,
            problem.finger_radius,
            target_pose,
            [
                ("restriction (first moments)", drop_repeated_knot_points(best.restriction.knot_points, NUM_KNOT_POINTS_PER_SEGMENT)),
                ("rounded (SNOPT)", drop_repeated_knot_points(best.rounded.knot_points, NUM_KNOT_POINTS_PER_SEGMENT)),
            ],
            output_dir / f"plan_{idx}.gif",
        )


def _make_problem(config) -> MultiFingerPushingProblem:
    dynamics_config = config.dynamics_config
    # The T's vertices are clockwise, and MultiFingerPushingProblem takes them counterclockwise.
    vertices = np.array([v.flatten() for v in dynamics_config.slider.geometry.vertices])[::-1]
    return MultiFingerPushingProblem(
        object_vertices=vertices,
        num_fingers=1,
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


def _in_object_frame(point: PlanarPose, object_pose: PlanarPose) -> np.ndarray:
    """Returns the point's position in the frame of the object at object_pose."""
    c, s = np.cos(object_pose.theta), np.sin(object_pose.theta)
    R = np.array([[c, -s], [s, c]])
    return R.T @ (np.array([point.x, point.y]) - np.array([object_pose.x, object_pose.y]))


if __name__ == "__main__":
    main()
