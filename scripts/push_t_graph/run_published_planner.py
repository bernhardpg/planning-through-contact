"""Plans Push-T with the published planner for plans 0 to 2 of get_default_experiment_plans(0, 8),
with 2 MOSEK threads, and prints the relaxed cost, the rounded cost, the success and the times.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/push_t_graph/run_published_planner.py <output folder>
"""

import logging
import sys
import time
from pathlib import Path

from pydrake.solvers import MosekSolver

from planning_through_contact.experiments.utils import (
    get_default_experiment_plans,
    get_default_plan_config,
    get_default_solver_params,
)
from planning_through_contact.planning.planar import planar_pushing_planner
from planning_through_contact.planning.planar.utils import do_one_run_get_path

logging.getLogger("drake").setLevel(logging.WARNING)

NUM_MOSEK_THREADS = 2
PLAN_INDICES = [0, 1, 2]

_get_mosek_params = planar_pushing_planner.PlanarPushingPlanner._get_mosek_params


def _get_mosek_params_with_threads(self, *args, **kwargs):
    options = _get_mosek_params(self, *args, **kwargs)
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", NUM_MOSEK_THREADS)
    return options


planar_pushing_planner.PlanarPushingPlanner._get_mosek_params = _get_mosek_params_with_threads

output_dir = Path(sys.argv[1])
output_dir.mkdir(parents=True, exist_ok=True)
config = get_default_plan_config(slider_type="tee", pusher_radius=0.015, use_case="normal")
solver_params = get_default_solver_params(False, clarabel=False)
plans = get_default_experiment_plans(0, 8, config)
for idx in PLAN_INDICES:
    start_and_goal = plans[idx]
    print(f"plan {idx}: {start_and_goal}", flush=True)
    wall_start = time.time()
    result, _ = do_one_run_get_path(config, solver_params, start_and_goal, save_cost_vals=True)
    wall_time = time.time() - wall_start
    result.save_as_text(str(output_dir / f"solve_data_{idx}.txt"))
    print(
        f"plan {idx}: relaxed_cost={result.relaxed_gcs_cost:.4f} "
        f"relaxed_success={result.relaxed_gcs_success} "
        f"relaxed_mosek_time={result.relaxed_gcs_time:.1f}s "
        f"feasible_cost={result.feasible_cost} feasible_success={result.feasible_success} "
        f"num_binary_rounded_paths={result.num_binary_rounded_paths} "
        f"num_feasible_rounded_paths={result.num_feasible_rounded_paths} "
        f"binary_flows_time={result.binary_flows_time} feasible_time={result.feasible_time} "
        f"gap={result.optimality_gap} wall_time={wall_time:.1f}s",
        flush=True,
    )
