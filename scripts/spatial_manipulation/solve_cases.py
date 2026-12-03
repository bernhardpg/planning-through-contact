"""Solves the semidefinite relaxation of each test case in cases.py and rounds it with SNOPT.

The relaxation is RelaxationMethod.EQUALITY_COORDINATES. For each case this prints the relaxed cost
L, Mosek's reported solve time, SNOPT's verdict, the rounded cost U, the gap (U − L)/U, and the
largest distance of a relaxed rotation to SO(3). Name cases as arguments to run only those.

The output folder holds:
- <case>.gif: the relaxed and the rounded trajectory of each case.
- run.json: the problem, the knot point layout and, per case, the state sequence, the initial
  pose and finger positions, the target and both trajectories with their costs and solve times.
- run_details.json: the commit SHA, the problem, the relaxation method, the number of knot points
  per segment and the number of Mosek threads.
- uncommitted.patch: the output of git diff HEAD.

Run from the repo root:
    PYTHONPATH=.:scripts/spatial_manipulation .venv/bin/python \
        scripts/spatial_manipulation/solve_cases.py [case ...]
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from cases import INITIAL_POSE, PROBLEM, Case, all_cases
from planning_through_contact.planning.planar.multi_finger_pushing import drop_repeated_knot_points
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.spatial.spatial_manipulation import (
    distance_to_rotation,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.visualize.spatial_manipulation import animate_trajectories

NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_MOSEK_THREADS = 4
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/spatial_manipulation/solve_cases")


def main() -> None:
    names = sys.argv[1:]
    cases = [case for case in all_cases() if not names or case.name in names]
    if names and len(cases) != len(names):
        known = [case.name for case in all_cases()]
        raise ValueError(f"Unknown case in {names}. Known cases: {known}.")
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    _write_run_details(output_dir)
    run = {
        "problem": {
            "half_extents": PROBLEM.half_extents.tolist(),
            "corners": PROBLEM.corners.tolist(),
            "num_fingers": PROBLEM.num_fingers,
            "finger_radius": PROBLEM.finger_radius,
        },
        "knot_point_layout": "(p, R row by row, finger positions in B, finger forces in B, table "
        "forces in W, one per corner in the order of corners)",
        "cases": [_solve_and_save(case, output_dir) for case in cases],
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _solve_and_save(case: Case, output_dir: Path) -> dict:
    """Solves and rounds one case, saves its GIF, and returns its data."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    arguments = (
        PROBLEM,
        case.object_states,
        case.finger_states,
        n,
        INITIAL_POSE,
        case.initial_finger_positions,
        case.target_pose,
    )
    restriction, _, _ = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, NUM_MOSEK_THREADS
    )
    rounded = solve_state_sequence_with_snopt(*arguments, restriction.knot_points)
    gap = (rounded.cost - restriction.cost) / rounded.cost if rounded.success else None
    rotation_distance = max(distance_to_rotation(z[3:12].reshape(3, 3)) for z in restriction.knot_points)
    print(
        f"{case.name}: relaxation success={restriction.success} L={restriction.cost:.6g} "
        f"mosek_time={restriction.mosek_time:.2f}s | SNOPT success={rounded.success} "
        f"U={rounded.cost:.6g} gap (U-L)/U={'n/a' if gap is None else f'{100 * gap:.2f}%'} | "
        f"max distance of relaxed R to SO(3)={rotation_distance:.2g}",
        flush=True,
    )
    relaxed_knot_points = drop_repeated_knot_points(restriction.knot_points, n)
    rounded_knot_points = drop_repeated_knot_points(rounded.knot_points, n)
    animate_trajectories(
        PROBLEM,
        case.target_pose,
        case.object_states,
        case.finger_states,
        [
            ("relaxed (first moments)", relaxed_knot_points),
            (f"rounded (SNOPT {'succeeded' if rounded.success else 'FAILED'})", rounded_knot_points),
        ],
        output_dir / f"{case.name}.gif",
    )
    return {
        "name": case.name,
        "description": case.description,
        "object_states": [state.name() for state in case.object_states],
        "finger_states": [[finger.name() for finger in fingers] for fingers in case.finger_states],
        "initial_pose": INITIAL_POSE.tolist(),
        "initial_finger_positions": case.initial_finger_positions.tolist(),
        "target_pose": case.target_pose.tolist(),
        "relaxation": {
            "success": restriction.success,
            "cost": restriction.cost,
            "mosek_reported_solve_time": restriction.mosek_time,
            "build_wall_time": restriction.build_wall_time,
            "solve_wall_time": restriction.solve_wall_time,
            "max_distance_to_rotation": rotation_distance,
            "knot_points": [z.tolist() for z in relaxed_knot_points],
        },
        "rounding": {
            "success": rounded.success,
            "cost": rounded.cost,
            "rounding_wall_time": rounded.wall_time,
            "knot_points": [z.tolist() for z in rounded_knot_points],
        },
    }


def _write_run_details(output_dir: Path) -> None:
    """Writes the commit SHA, the problem, the settings and the uncommitted patch."""
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    patch = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True, check=True).stdout
    details = {
        "commit": sha.strip(),
        "problem": {key: getattr(value, "tolist", lambda: value)() for key, value in vars(PROBLEM).items()},
        "relaxation_method": RelaxationMethod.EQUALITY_COORDINATES.value,
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "num_mosek_threads": NUM_MOSEK_THREADS,
    }
    (output_dir / "run_details.json").write_text(json.dumps(details, indent=1))
    (output_dir / "uncommitted.patch").write_text(patch)


if __name__ == "__main__":
    main()
