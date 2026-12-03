"""Solves the convex restriction of each test case in cases.py and rounds it with SNOPT.

The restriction is solved once per relaxation method in SETTINGS. For each case and setting this
prints the relaxed cost, Mosek's time, SNOPT's verdict, the rounded cost and the gap, and saves a
GIF of the relaxed and the rounded trajectory. It writes everything to run.json in the output
folder: per case the problem, the state sequences, and per setting the costs, times and
trajectories. Name cases as arguments to run only those.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/solve_cases.py [case ...]
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from cases import Case, all_cases
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    RelaxationMethod,
    TableContact,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.visualize.vertical_plane_manipulation import animate_trajectories

NUM_KNOT_POINTS_PER_SEGMENT = 3
SETTINGS = [
    RelaxationMethod.ALL_PRODUCTS,
    RelaxationMethod.NO_PRODUCTS,
    RelaxationMethod.EQUALITY_COORDINATES,
]
NUM_MOSEK_THREADS = 1
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation")


def main() -> None:
    names = sys.argv[1:]
    cases = [case for case in all_cases() if not names or case.name in names]
    if names and len(cases) != len(names):
        known = [case.name for case in all_cases()]
        raise ValueError(f"Unknown case in {names}. Known cases: {known}.")
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")
    run = {
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "num_mosek_threads": NUM_MOSEK_THREADS,
        "settings": [method.value for method in SETTINGS],
        "cases": [_solve_and_save(case, output_dir) for case in cases],
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _solve_and_save(case: Case, output_dir: Path) -> dict:
    """Solves the case for every setting, saves one GIF per setting, and returns the case's data."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    initial_pose = _pose_values(case.initial_pose)
    target_pose = _pose_values(case.target_pose)
    results = {}
    for method in SETTINGS:
        setting_name = method.value
        restriction = solve_state_sequence_restriction(
            case.problem,
            case.object_states,
            case.finger_states,
            n,
            initial_pose,
            case.initial_finger_positions,
            target_pose,
            method,
            NUM_MOSEK_THREADS,
        )
        rounded = solve_state_sequence_with_snopt(
            case.problem,
            case.object_states,
            case.finger_states,
            n,
            initial_pose,
            case.initial_finger_positions,
            target_pose,
            restriction.knot_points,
        )
        gap = (rounded.cost - restriction.cost) / rounded.cost if rounded.success else None
        print(
            f"{case.name}, {setting_name}: relaxation success={restriction.success} "
            f"L={restriction.cost:.4g} mosek_time={restriction.mosek_time:.2f}s | SNOPT "
            f"success={rounded.success} U={rounded.cost:.4g} gap (U-L)/U="
            f"{'n/a' if gap is None else f'{100 * gap:.1f}%'}",
            flush=True,
        )
        relaxed_knot_points = drop_repeated_knot_points(restriction.knot_points, n)
        rounded_knot_points = drop_repeated_knot_points(rounded.knot_points, n)
        animate_trajectories(
            case.problem,
            case.target_pose,
            case.object_states,
            case.finger_states,
            [
                ("relaxed (first moments)", relaxed_knot_points),
                (
                    f"rounded (SNOPT {'succeeded' if rounded.success else 'FAILED'})",
                    rounded_knot_points,
                ),
            ],
            output_dir / f"{case.name}_{setting_name.replace(' ', '_')}.gif",
        )
        results[setting_name] = {
            "relaxation": {
                "success": restriction.success,
                "cost": _finite_or_none(restriction.cost),
                "mosek_reported_solve_time": restriction.mosek_time,
                "build_wall_time": restriction.build_wall_time,
                "solve_wall_time": restriction.solve_wall_time,
                "knot_points": [z.tolist() for z in relaxed_knot_points],
            },
            "rounding": {
                "success": rounded.success,
                "cost": _finite_or_none(rounded.cost),
                "rounding_wall_time": rounded.wall_time,
                "knot_points": [z.tolist() for z in rounded_knot_points],
            },
        }
    problem = case.problem
    return {
        "name": case.name,
        "description": case.description,
        "problem": {
            "object_vertices": problem.object_vertices.tolist(),
            "mass": problem.mass,
            "table_friction_coeff": problem.table_friction_coeff,
            "finger_object_friction_coeff": problem.finger_object_friction_coeff,
            "table_edge_x": problem.table_edge_x if np.isfinite(problem.table_edge_x) else None,
            "num_fingers": problem.num_fingers,
            "finger_radius": problem.finger_radius,
        },
        "initial_pose": _pose_values(case.initial_pose).tolist(),
        "target_pose": target_pose.tolist(),
        "segments": [
            {
                "object_state": object_state.name(),
                "corners_on_table": object_state.corners_on_table(problem.num_faces),
                "edge_contact": object_state.contact == TableContact.OVERHANG,
                "fingers": [
                    {
                        "state": finger.name(),
                        "face": finger.face_idx,
                        "is_contact": finger.is_contact,
                        "beyond_table_edge": finger.beyond_table_edge,
                    }
                    for finger in fingers
                ],
            }
            for object_state, fingers in zip(case.object_states, case.finger_states)
        ],
        "knot_point_layout": "(x, z, cos theta, sin theta, finger positions in the object frame, finger "
        "forces in the object frame, table forces in the world frame per corner, table edge "
        "force in the world frame)",
        "results": results,
    }


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _pose_values(pose: PlanarPose) -> np.ndarray:
    """Returns (x, z, cos θ, sin θ), with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


if __name__ == "__main__":
    main()
