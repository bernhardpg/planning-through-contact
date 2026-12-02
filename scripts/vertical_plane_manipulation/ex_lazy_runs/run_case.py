"""Runs plan on one case with the given options and prints one summary line per round as JSON.

Usage: run_case.py CASE KEY=VALUE ...   (values are Python literals)
"""
import ast
import json
import sys
import time

import cases
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import plan

name = sys.argv[1]
options = {k: ast.literal_eval(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
case = next(c for c in cases.all_cases() + cases.three_finger_cases() if c.name == name)
kwargs = dict(
    allow_sliding=True,
    relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
    pairwise_coupling=True,
    contact_face_sets=case.problem.num_fingers >= 2,
    num_sampled_paths=10,
    num_mosek_threads=2,
)
kwargs.update(options)
start = time.time()
result = plan(
    case.problem, len(case.object_states), 3, case.initial_pose, case.initial_finger_positions,
    case.target_pose, **kwargs,
)
succeeded = [c for c in result.candidates if c.rounded.success]
summary = {
    "case": name,
    "options": {k: str(v) for k, v in options.items()},
    "L": result.relaxed_cost,
    "success": result.relaxed_success,
    "mosek_time": result.relaxed_mosek_time,
    "build_time": result.graph_build_wall_time,
    "num_rounded": len(succeeded),
    "num_candidates": len(result.candidates),
    "best_U": min((c.rounded.cost for c in succeeded), default=None),
    "wall_time": time.time() - start,
    "rounds": [r._asdict() for r in result.rounds],
}
print("SUMMARY " + json.dumps(summary, default=str), flush=True)
