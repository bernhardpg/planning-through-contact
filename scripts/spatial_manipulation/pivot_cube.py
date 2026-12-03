"""Pivots a cube by 90° about a bottom edge with one finger on its top face, for a fixed state sequence.

The cube has edge 0.1 m and mass 0.1 kg and starts flat on the table with its center above the origin. It pivots about
its bottom edge at x = 0.05, along y, until it lies on its +x face. Faces are numbered as in
spatial_manipulation: +x (0), −x (1), +y (2), −y (3), +z (4), −z (5). The finger is free above the
top face for two segments, then presses it for the rest.

For each relaxation method in RELAXATION_METHODS this solves the semidefinite relaxation of the
fixed state sequence, rounds it with SNOPT from the relaxation's
first moments, and prints L, U, the gap (U − L)/U, Mosek's reported solve time, and the largest
distance of a relaxed rotation to SO(3). For Drake's relaxation it also prints the largest standard
deviation of each kind of variable in the moment matrices. Per relaxation method, it saves a GIF and
a figure of some knot points of the relaxed and the rounded trajectory. It writes run.json and the
run details to the output folder. Name relaxation methods by index as arguments to run only those.
Drake's relaxation with all products takes about 18 minutes and 25 GB of memory.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/spatial_manipulation/pivot_cube.py [method index ...]
"""

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from pydrake.solvers import MathematicalProgram, MathematicalProgramResult

from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.spatial.spatial_manipulation import (
    ObjectState,
    SpatialManipulationProblem,
    distance_to_rotation,
    pose_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.visualize.spatial_manipulation import animate_trajectories, plot_knot_points

# The weights and constants of scripts/vertical_plane_manipulation/cases.py.
PROBLEM = SpatialManipulationProblem(
    half_extents=np.array([0.05, 0.05, 0.05]),
    mass=0.1,
    gravity=9.81,
    table_friction_coeff=0.5,
    num_fingers=1,
    finger_radius=0.015,
    finger_object_friction_coeff=0.5,
    workspace_half_width=0.5,
    object_displacement_weight=100.0,
    rotation_change_weight=100.0,
    finger_displacement_weight=10.0,
    force_weight=1.0,
    table_force_weight=0.1,
)
TOP_FACE = 4
OBJECT_STATES = [
    ObjectState((5,)),
    ObjectState((5,)),
    ObjectState((0, 5)),
    ObjectState((0, 5)),
    ObjectState((0,)),
]
FINGER_STATES = [
    (FingerState(TOP_FACE, False),),
    (FingerState(TOP_FACE, False),),
    (FingerState(TOP_FACE, True),),
    (FingerState(TOP_FACE, True),),
    (FingerState(TOP_FACE, True),),
]
INITIAL_POSE = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
# A rotation by 90° about y, which takes the top face to +x, about the edge at x = 0.05, z = 0.
TARGET_POSE = pose_values(np.array([0.1, 0.0, 0.05]), np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))
INITIAL_FINGER_POSITIONS = np.array([[0.0, 0.0, 0.15]])
NUM_KNOT_POINTS_PER_SEGMENT = 3
# The knot points in the figure: the start, the first contact, and every knot point of the pivot.
FIGURE_KNOT_POINTS = [0, 4, 5, 6, 7, 8]


RELAXATION_METHODS = [RelaxationMethod.EQUALITY_COORDINATES, RelaxationMethod.ALL_PRODUCTS]
NUM_MOSEK_THREADS = 4
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/spatial_manipulation/pivot_cube")
# Prefixes of the variable names of each kind of variable, as named in spatial_manipulation.
VARIABLE_KINDS = {
    "position p": r"pose\(\d+,[0-2]\)",
    "rotation R": r"pose\(\d+,([3-9]|1[01])\)",
    "finger position x in contact": r"x0\(",
    "free finger position x": r"x0_",
    "finger force f": r"f0",
    "table force": r"lambda",
}


def main() -> None:
    indices = [int(i) for i in sys.argv[1:]] or list(range(len(RELAXATION_METHODS)))
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    _write_run_details(output_dir)
    results = [_solve_and_save(RELAXATION_METHODS[i], output_dir) for i in indices]
    (output_dir / "run.json").write_text(json.dumps(results, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _solve_and_save(method: RelaxationMethod, output_dir: Path) -> dict:
    """Solves and rounds with one relaxation method, saves its GIF and figure, and returns its data."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    print(f"Solving with {method.value}", flush=True)
    restriction, relaxation, result = solve_state_sequence_restriction(
        PROBLEM,
        OBJECT_STATES,
        FINGER_STATES,
        n,
        INITIAL_POSE,
        INITIAL_FINGER_POSITIONS,
        TARGET_POSE,
        method,
        NUM_MOSEK_THREADS,
    )
    rounded = solve_state_sequence_with_snopt(
        PROBLEM,
        OBJECT_STATES,
        FINGER_STATES,
        n,
        INITIAL_POSE,
        INITIAL_FINGER_POSITIONS,
        TARGET_POSE,
        restriction.knot_points,
    )
    gap = (rounded.cost - restriction.cost) / rounded.cost if rounded.success else None
    rotation_distance = max(distance_to_rotation(z[3:12].reshape(3, 3)) for z in restriction.knot_points)
    print(
        f"{method.value}: relaxation success={restriction.success} L={restriction.cost:.6g} "
        f"mosek_time={restriction.mosek_time:.2f}s build={restriction.build_wall_time:.1f}s | SNOPT "
        f"success={rounded.success} U={rounded.cost:.6g} gap (U-L)/U="
        f"{'n/a' if gap is None else f'{100 * gap:.3f}%'} | max distance of relaxed R to SO(3)="
        f"{rotation_distance:.3g}",
        flush=True,
    )
    standard_deviations = (
        _largest_standard_deviations(relaxation, result) if method != RelaxationMethod.EQUALITY_COORDINATES else None
    )
    if standard_deviations is not None:
        print(f"  largest standard deviation per kind: {standard_deviations}", flush=True)
    relaxed_knot_points = drop_repeated_knot_points(restriction.knot_points, n)
    rounded_knot_points = drop_repeated_knot_points(rounded.knot_points, n)
    trajectories = [
        ("relaxed (first moments)", relaxed_knot_points),
        (f"rounded (SNOPT {'succeeded' if rounded.success else 'FAILED'})", rounded_knot_points),
    ]
    file_stem = method.value.replace(" ", "_")
    animate_trajectories(
        PROBLEM, TARGET_POSE, OBJECT_STATES, FINGER_STATES, trajectories, output_dir / f"{file_stem}.gif"
    )
    plot_knot_points(
        PROBLEM,
        TARGET_POSE,
        OBJECT_STATES,
        FINGER_STATES,
        trajectories,
        FIGURE_KNOT_POINTS,
        output_dir / f"{file_stem}.png",
    )
    return {
        "relaxation_method": method.value,
        "relaxation": {
            "success": restriction.success,
            "cost": restriction.cost,
            "mosek_reported_solve_time": restriction.mosek_time,
            "build_wall_time": restriction.build_wall_time,
            "solve_wall_time": restriction.solve_wall_time,
            "max_distance_to_rotation": rotation_distance,
            "largest_standard_deviations": standard_deviations,
            "knot_points": [z.tolist() for z in relaxed_knot_points],
        },
        "rounding": {
            "success": rounded.success,
            "cost": rounded.cost,
            "rounding_wall_time": rounded.wall_time,
            "knot_points": [z.tolist() for z in rounded_knot_points],
        },
        "knot_point_layout": "(p, R row by row, finger position in B, finger force in B, table force in W "
        "per corner)",
    }


def _largest_standard_deviations(relaxation: MathematicalProgram, result: MathematicalProgramResult) -> dict:
    """Returns, per kind of variable, the largest √(E[y²] − E[y]²) over the moment matrices of
    Drake's relaxation.

    Each moment matrix of MakeSemidefiniteRelaxation is

        [ Y   y ]
        [ yᵀ  1 ]

    with y the program's variables and Y = E[y yᵀ], so E[y²] is on the diagonal and E[y] in the
    last column.
    """
    largest = dict.fromkeys(VARIABLE_KINDS, 0.0)
    for binding in relaxation.positive_semidefinite_constraints():
        size = binding.evaluator().matrix_rows()
        matrix_variables = binding.variables().reshape(size, size)
        moments = result.GetSolution(matrix_variables)
        for i in range(size - 1):
            name = matrix_variables[i, -1].get_name()
            variance = max(moments[i, i] - moments[i, -1] ** 2, 0.0)
            for kind, pattern in VARIABLE_KINDS.items():
                if re.match(pattern, name):
                    largest[kind] = max(largest[kind], float(np.sqrt(variance)))
    return largest


def _write_run_details(output_dir: Path) -> None:
    """Writes the commit SHA, the problem, the state sequence and the uncommitted patch."""
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    patch = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True, check=True).stdout
    details = {
        "commit": sha.strip(),
        "problem": {key: np.asarray(value).tolist() for key, value in vars(PROBLEM).items()},
        "object_states": [state.name() for state in OBJECT_STATES],
        "finger_states": [[finger.name() for finger in fingers] for fingers in FINGER_STATES],
        "initial_pose": INITIAL_POSE.tolist(),
        "target_pose": TARGET_POSE.tolist(),
        "initial_finger_positions": INITIAL_FINGER_POSITIONS.tolist(),
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "num_mosek_threads": NUM_MOSEK_THREADS,
    }
    (output_dir / "run_details.json").write_text(json.dumps(details, indent=1))
    (output_dir / "uncommitted.patch").write_text(patch)


if __name__ == "__main__":
    main()
