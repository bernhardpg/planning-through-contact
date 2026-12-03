"""Solves the semidefinite relaxation of box stacking problems with fixed state sequences, and rounds
each with SNOPT.

The cases:
- place_box_on_fixed_box: box A (0.2 x 0.1 m) is fixed on the table. Two fingers grasp box B
  (0.1 x 0.1 m, 0.1 kg) next to it, lift it, and place it flat on A's top.
- push_box_with_box_on_top: box A (0.2 x 0.1 m, 0.2 kg) is movable, with B on its top. One finger
  pushes A's left face, A slides 0.1 m along the table, and B sticks to A's top.

The relaxation is solved once per setting in SETTINGS, each a relaxation method. For each case and
setting this prints the relaxed cost L, MOSEK's time, SNOPT's verdict, the rounded cost U and the
gap (U − L)/U, and saves a GIF of the relaxed and the rounded trajectory. It writes run.json, with
the problem, the states, the poses and the knot points of each case, and run_details.json, with the
commit, the git status, the uncommitted patch and the parameters. Name cases as arguments to run only those.

Faces of a box are numbered counterclockwise from the right face: right (0), top (1), left (2) and
bottom (3). Poses are (x, z, cos θ, sin θ), and finger positions are in the frame of the finger's
object.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/stack_boxes.py [case ...]
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from cases import box_problem
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    TableContact,
    VerticalPlaneProblem,
)
from planning_through_contact.planning.planar.vertical_plane_stacking import (
    Face,
    FingerSegmentState,
    ObjectSegmentState,
    StackingProblem,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.visualize.vertical_plane_stacking import animate_trajectories

NUM_KNOT_POINTS_PER_SEGMENT = 3
SETTINGS = [RelaxationMethod.EQUALITY_COORDINATES, RelaxationMethod.ALL_PRODUCTS]
NUM_MOSEK_THREADS = 2
FRICTION_COEFF = 0.5
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation/stack_boxes")

# Object 0 is box A and object 1 is box B.
A_RIGHT_FACE = Face(0, 0)
A_TOP_FACE = Face(0, 1)
FLAT_ON_BOTTOM = ObjectState(TableContact.FLAT, 3, 0)
SLIDING_RIGHT_ON_BOTTOM = ObjectState(TableContact.FLAT, 3, 1)
NO_CONTACT = ObjectState(TableContact.NONE, 0, 0)


class StackingCase(NamedTuple):
    """A stacking problem with one state per object and per finger per segment, and its start and goal."""

    name: str
    description: str
    problem: StackingProblem
    object_states: list[list[ObjectSegmentState | None]]
    finger_states: list[list[FingerSegmentState]]
    initial_poses: npt.NDArray[np.float64]
    initial_finger_positions: npt.NDArray[np.float64]
    target_poses: npt.NDArray[np.float64]


def main() -> None:
    names = sys.argv[1:]
    cases = [case for case in _all_cases() if not names or case.name in names]
    if names and len(cases) != len(names):
        known = [case.name for case in _all_cases()]
        raise ValueError(f"Unknown case in {names}. Known cases: {known}.")
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")
    _write_run_details(output_dir)
    run = {
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "num_mosek_threads": NUM_MOSEK_THREADS,
        "settings": [method.value for method in SETTINGS],
        "cases": [_solve_and_save(case, output_dir) for case in cases],
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _all_cases() -> list[StackingCase]:
    return [_place_box_on_fixed_box(), _push_box_with_box_on_top()]


def _place_box_on_fixed_box() -> StackingCase:
    a_pose = np.array([-0.1, 0.05, 1.0, 0.0])

    def fingers(is_contact: bool, beyond: Face) -> list[FingerSegmentState]:
        return [
            FingerSegmentState(1, FingerState(2, is_contact), (beyond,)),
            FingerSegmentState(1, FingerState(0, is_contact), (beyond,)),
        ]

    def box_b(
        contact: ObjectState, support: Face | None, beyond: tuple[Face, ...]
    ) -> list[ObjectSegmentState | None]:
        return [None, ObjectSegmentState(contact, support, beyond)]

    return StackingCase(
        name="place_box_on_fixed_box",
        description="Box A (0.2 x 0.1 m) is fixed on the table at x in [-0.2, 0]. Two fingers grasp "
        "box B (0.1 x 0.1 m, 0.1 kg) at x in [0.05, 0.15], lift it, and place it flat on A's top, "
        "centered on A.",
        problem=StackingProblem(
            objects=(_box(0.2, 0.1, 0.2, 2), _box(0.1, 0.1, 0.1, 2)),
            fixed_poses=(a_pose, None),
            object_friction_coeff=FRICTION_COEFF,
        ),
        object_states=[
            box_b(FLAT_ON_BOTTOM, None, (A_RIGHT_FACE,)),
            box_b(FLAT_ON_BOTTOM, None, (A_RIGHT_FACE,)),
            box_b(NO_CONTACT, None, (A_RIGHT_FACE,)),
            box_b(NO_CONTACT, None, (A_TOP_FACE,)),
            box_b(FLAT_ON_BOTTOM, A_TOP_FACE, ()),
            box_b(FLAT_ON_BOTTOM, A_TOP_FACE, ()),
        ],
        finger_states=[
            fingers(False, A_RIGHT_FACE),
            fingers(True, A_RIGHT_FACE),
            fingers(True, A_RIGHT_FACE),
            fingers(True, A_TOP_FACE),
            fingers(True, A_TOP_FACE),
            fingers(False, A_TOP_FACE),
        ],
        initial_poses=np.array([a_pose, [0.1, 0.05, 1.0, 0.0]]),
        initial_finger_positions=np.array([[-0.07, 0.0], [0.1, 0.0]]),
        target_poses=np.array([a_pose, [-0.1, 0.15, 1.0, 0.0]]),
    )


def _push_box_with_box_on_top() -> StackingCase:
    def states(a_contact: ObjectState) -> list[ObjectSegmentState | None]:
        return [
            ObjectSegmentState(a_contact, None, ()),
            ObjectSegmentState(FLAT_ON_BOTTOM, A_TOP_FACE, ()),
        ]

    # The finger stays beyond A's left face. B's corners on A's top lie within A's top, so the line
    # of A's left face also separates the finger from B.
    def finger(is_contact: bool) -> list[FingerSegmentState]:
        return [FingerSegmentState(0, FingerState(2, is_contact), ())]

    return StackingCase(
        name="push_box_with_box_on_top",
        description="Box A (0.2 x 0.1 m, 0.2 kg) on the table with box B (0.1 x 0.1 m, 0.1 kg) on "
        "its top. One finger pushes A's left face, A slides 0.1 m to the right, and B sticks to "
        "A's top.",
        problem=StackingProblem(
            objects=(_box(0.2, 0.1, 0.2, 1), _box(0.1, 0.1, 0.1, 1)),
            fixed_poses=(None, None),
            object_friction_coeff=FRICTION_COEFF,
        ),
        object_states=[
            states(FLAT_ON_BOTTOM),
            states(SLIDING_RIGHT_ON_BOTTOM),
            states(SLIDING_RIGHT_ON_BOTTOM),
        ],
        finger_states=[finger(False), finger(True), finger(True)],
        initial_poses=np.array([[0.0, 0.05, 1.0, 0.0], [0.0, 0.15, 1.0, 0.0]]),
        initial_finger_positions=np.array([[-0.15, 0.0]]),
        target_poses=np.array([[0.1, 0.05, 1.0, 0.0], [0.1, 0.15, 1.0, 0.0]]),
    )


def _box(width: float, height: float, mass: float, num_fingers: int) -> VerticalPlaneProblem:
    """Returns a box of the given size and mass, with FRICTION_COEFF at the table and the fingers,
    on a table without an edge."""
    return box_problem(width, height, mass, num_fingers, FRICTION_COEFF, FRICTION_COEFF, np.inf)


def _solve_and_save(case: StackingCase, output_dir: Path) -> dict:
    """Solves the case for every setting, saves one GIF per setting, and returns the case's data."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    results = {}
    for method in SETTINGS:
        args = (
            case.problem,
            case.object_states,
            case.finger_states,
            n,
            case.initial_poses,
            case.initial_finger_positions,
            case.target_poses,
        )
        setting_name = method.value
        print(f"{case.name}, {setting_name}: solving the relaxation", flush=True)
        restriction = solve_state_sequence_restriction(*args, method, NUM_MOSEK_THREADS)
        rounded = solve_state_sequence_with_snopt(*args, restriction.knot_points)
        gap = (rounded.cost - restriction.cost) / rounded.cost if rounded.success else None
        print(
            f"{case.name}, {setting_name}: relaxation success={restriction.success} "
            f"L={restriction.cost:.4g} mosek_time={restriction.mosek_time:.2f}s "
            f"build_time={restriction.build_wall_time:.2f}s | SNOPT success={rounded.success} "
            f"U={rounded.cost:.4g} gap (U-L)/U={'n/a' if gap is None else f'{100 * gap:.2f}%'}",
            flush=True,
        )
        relaxed_knot_points = drop_repeated_knot_points(restriction.knot_points, n)
        rounded_knot_points = drop_repeated_knot_points(rounded.knot_points, n)
        animate_trajectories(
            case.problem,
            case.target_poses,
            case.object_states,
            case.finger_states,
            [
                ("relaxed (first moments)", relaxed_knot_points),
                (f"rounded (SNOPT {'succeeded' if rounded.success else 'FAILED'})", rounded_knot_points),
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
    table_edge_x = problem.objects[0].table_edge_x
    return {
        "name": case.name,
        "description": case.description,
        "problem": {
            "objects": [
                {
                    "object_vertices": obj.object_vertices.tolist(),
                    "mass": obj.mass,
                    "fixed_pose": None if pose is None else pose.tolist(),
                }
                for obj, pose in zip(problem.objects, problem.fixed_poses)
            ],
            "table_friction_coeff": problem.objects[0].table_friction_coeff,
            "object_friction_coeff": problem.object_friction_coeff,
            "finger_object_friction_coeff": problem.objects[0].finger_object_friction_coeff,
            "table_edge_x": table_edge_x if np.isfinite(table_edge_x) else None,
            "num_fingers": problem.num_fingers,
            "finger_radius": problem.finger_radius,
        },
        "initial_poses": case.initial_poses.tolist(),
        "target_poses": case.target_poses.tolist(),
        "segments": [
            {
                "objects": [_object_state_data(problem, o, state) for o, state in enumerate(objects)],
                "fingers": [
                    {
                        "object": finger.object_index,
                        "state": finger.state.name(),
                        "face": finger.state.face_idx,
                        "is_contact": finger.state.is_contact,
                        "beyond_table_edge": finger.state.beyond_table_edge,
                    }
                    for finger in fingers
                ],
            }
            for objects, fingers in zip(case.object_states, case.finger_states)
        ],
        "knot_point_layout": "(poses (x, z, cos theta, sin theta) per object, finger positions and "
        "finger forces in the frame of the finger's object, table forces in the world frame per "
        "object and corner, table edge force per object, support forces in the world frame per "
        "object and corner)",
        "results": results,
    }


def _object_state_data(problem: StackingProblem, o: int, state: ObjectSegmentState | None) -> dict | None:
    """Returns the state of object o over a segment as stored in run.json, or None for a fixed object.

    corners_on_table and corners_on_support are the corners in contact with the table and with the
    support object, and support is the face of the support object, or None for the table.
    """
    if state is None:
        return None
    corners = state.contact.corners_on_table(problem.objects[o].num_faces)
    support = state.support
    on_table = support is None
    return {
        "state": state.contact.name(),
        "support": None if support is None else {"object": support.object_index, "face": support.face_index},
        "corners_on_table": corners if on_table else [],
        "corners_on_support": [] if on_table else corners,
        "edge_contact": on_table and state.contact.contact == TableContact.OVERHANG,
    }


def _write_run_details(output_dir: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    details = {
        "commit": git("rev-parse", "HEAD").strip(),
        "status": git("status", "--porcelain"),
        "patch": git("diff", "HEAD"),
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "settings": [method.value for method in SETTINGS],
        "num_mosek_threads": NUM_MOSEK_THREADS,
        "friction_coeff": FRICTION_COEFF,
    }
    (output_dir / "run_details.json").write_text(json.dumps(details, indent=1))


# TODO: Share with _finite_or_none of solve_cases.py.
def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


if __name__ == "__main__":
    main()
