"""Plans Push-T for 8 start and goal poses (seed 0) with a chosen set of constraints in
the SDP relaxations of the contact modes, and saves the costs and solve times of each plan."""

import argparse
import logging
import subprocess
import time
import traceback
from dataclasses import replace
from pathlib import Path

from planning_through_contact.experiments.utils import (
    get_default_experiment_plans,
    get_default_plan_config,
    get_default_solver_params,
)
from planning_through_contact.planning.planar.utils import do_one_run_get_path

logging.getLogger("drake").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("output_dir", type=Path)
parser.add_argument("--remove-duplicate-constraints", action="store_true")
parser.add_argument(
    "--multiply-constraints-within-knot-point",
    action=argparse.BooleanOptionalAction,
    default=True,
)
parser.add_argument(
    "--multiply-constraints-across-knot-points",
    action=argparse.BooleanOptionalAction,
    default=True,
)
parser.add_argument(
    "--multiply-bounding-box-constraints",
    action=argparse.BooleanOptionalAction,
    default=True,
)
parser.add_argument(
    "--add-redundant-dynamics-constraints",
    action=argparse.BooleanOptionalAction,
    default=True,
)
args = parser.parse_args()

output_dir: Path = args.output_dir
output_dir.mkdir(parents=True, exist_ok=True)

config = get_default_plan_config(
    slider_type="tee", pusher_radius=0.015, use_case="normal"
)
config.contact_config = replace(
    config.contact_config,
    remove_duplicate_constraints=args.remove_duplicate_constraints,
    multiply_constraints_within_knot_point=args.multiply_constraints_within_knot_point,
    multiply_constraints_across_knot_points=args.multiply_constraints_across_knot_points,
    multiply_bounding_box_constraints=args.multiply_bounding_box_constraints,
    add_redundant_dynamics_constraints=args.add_redundant_dynamics_constraints,
)
solver_params = get_default_solver_params(False, clarabel=False)
plans = get_default_experiment_plans(0, 8, config)

commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True
).stdout
patch = subprocess.run(["git", "diff"], capture_output=True, text=True).stdout
(output_dir / "run_details.txt").write_text(
    f"commit: {commit}\nargs: {vars(args)}\n\nconfig:\n{config}\n\npatch:\n{patch}"
)

for idx, start_and_goal in enumerate(plans):
    wall_start = time.time()
    try:
        result, _ = do_one_run_get_path(
            config, solver_params, start_and_goal, save_cost_vals=True
        )
    except Exception:
        # A plan that fails is recorded and the remaining plans still run.
        (output_dir / f"error_{idx}.txt").write_text(traceback.format_exc())
        print(f"plan {idx}: failed, see error_{idx}.txt", flush=True)
        continue
    wall_time = time.time() - wall_start
    result.save_as_text(str(output_dir / f"solve_data_{idx}.txt"))
    print(
        f"plan {idx}: relaxed_cost={result.relaxed_gcs_cost:.4f} "
        f"relaxed_mosek_time={result.relaxed_gcs_time:.1f}s "
        f"feasible_cost={result.feasible_cost} "
        f"num_feasible_rounded_paths={result.num_feasible_rounded_paths} "
        f"wall_time={wall_time:.1f}s "
        f"start={time.strftime('%H:%M:%S', time.localtime(wall_start))} "
        f"end={time.strftime('%H:%M:%S')}",
        flush=True,
    )
