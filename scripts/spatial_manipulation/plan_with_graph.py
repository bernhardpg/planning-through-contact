"""Plans each test case with the time-expanded graph of spatial_manipulation_time_expanded, which
picks the sequence of states, and compares it with the restriction to a hand-picked sequence.

Each case is planned in its problem, with one finger, or with two if the first argument is
--two-fingers. The one-finger cases are posed in PROBLEM of cases.py. With two fingers, the graph also has the sets of
couple_contact_faces, and the finger positions and hand-picked sequences are those of cases.py. The
graph has states that slide, overhang or are lifted only when the case's problem has table
sliding, sliding while turning or a table edge. Per
case this prints the graph's bound L, MOSEK's
status and reported solve time, the build wall time, the number of pairs per segment, and per
candidate sequence the states, the restriction's cost and SNOPT's verdict and cost U. It also
solves the restriction to the case's hand-picked sequence and SNOPT from it. It writes run.json in
the format of solve_cases.py, with the best candidate's relaxed and rounded trajectories, so that
show_cases_in_meshcat.py can draw them, and graph_results.json with every number printed. Name
cases as arguments to run only those, and write case=T to plan it with T segments instead of the
number set below.

Run from the repo root:
    PYTHONPATH=.:scripts/spatial_manipulation .venv/bin/python \
        scripts/spatial_manipulation/plan_with_graph.py [--two-fingers] [case[=T] ...]
"""

import dataclasses
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from cases import BOTTOM, INITIAL_POSE, PROBLEM, TOP, all_cases
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState, drop_repeated_knot_points
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.spatial.spatial_manipulation import (
    ObjectState,
    SpatialManipulationProblem,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.planning.spatial.spatial_manipulation_time_expanded import plan

NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_MOSEK_THREADS = 4
NUM_SAMPLED_PATHS = 100
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/spatial_manipulation/plan_with_graph")
KNOT_POINT_LAYOUT = (
    "(p, R row by row, finger positions in B, finger forces in B, table forces in W, one per corner in "
    "the order of corners, and with a table edge (s0, s1, lambda_e0, lambda_e1, gamma_e0, gamma_e1) of "
    "the two crossing edges of an overhang)"
)


class GraphCase(NamedTuple):
    """A start, a target, the graph's number of segments and state set, a hand-picked state
    sequence to compare with, and the problem the case is posed in. initial_finger_positions has one
    row per finger, and hand_picked_finger_states one state per finger per segment."""

    name: str
    description: str
    num_segments: int
    include_corner_states: bool
    initial_finger_positions: npt.NDArray[np.float64]
    target_pose: npt.NDArray[np.float64]
    hand_picked_object_states: list[ObjectState]
    hand_picked_finger_states: list[tuple[FingerState, ...]]
    problem: SpatialManipulationProblem = PROBLEM


def graph_cases(num_fingers: int) -> list[GraphCase]:
    """Returns the cases with one finger, which starts above the cube, or with the two fingers of
    cases.py. With two fingers, it also returns the cases of cases.py named in two_finger_only, with
    one segment per state and with the corner states when a state rests on a corner."""
    one_finger = _one_finger_cases()
    if num_fingers == 1:
        return one_finger
    cases = {case.name: case for case in all_cases()}
    source = {
        "pivot_onto_face_0": "pivot_onto_face_0",
        "flip_onto_top_face": "flip_about_y",
        "rotate_about_corner_onto_face_0": "rotate_about_corner_onto_face_0",
    }
    mapped = [
        case._replace(
            num_segments=len(cases[source[case.name]].object_states),
            initial_finger_positions=cases[source[case.name]].initial_finger_positions,
            hand_picked_object_states=cases[source[case.name]].object_states,
            hand_picked_finger_states=cases[source[case.name]].finger_states,
            problem=cases[source[case.name]].problem,
        )
        for case in one_finger
    ]
    two_finger_only = [
        "pivot_onto_x_then_y",
        "pivot_three_times_toward_x",
        "pivot_by_45_degrees_onto_edge",
        "pivot_onto_x_then_y_then_x",
        "pivot_onto_x_then_rotate_about_corner",
        "slide_along_y_then_pivot_onto_x",
        "push_and_turn_by_90_degrees",
        "push_over_table_edge_then_lift",
        "rotate_about_corner_onto_face_2",
    ]
    return mapped + [
        GraphCase(
            case.name,
            case.description,
            len(case.object_states),
            any(len(state.faces) == 3 for state in case.object_states),
            case.initial_finger_positions,
            case.target_pose,
            case.object_states,
            case.finger_states,
            case.problem,
        )
        for case in (cases[name] for name in two_finger_only)
    ]


def _one_finger_cases() -> list[GraphCase]:
    cases = {case.name: case for case in all_cases()}
    pivot = cases["pivot_onto_face_0"]
    flip = cases["flip_about_y"]
    corner = cases["rotate_about_corner_onto_face_0"]
    above = np.array([[0.0, 0.0, 0.15]])
    return [
        GraphCase(
            "pivot_onto_face_0",
            "Tips the cube by 90 degrees onto face 0 (+x). The graph picks the pivot edge and the "
            "finger's face.",
            len(pivot.object_states),
            False,
            above,
            pivot.target_pose,
            pivot.object_states,
            [fingers[:1] for fingers in pivot.finger_states],
        ),
        GraphCase(
            "flip_onto_top_face",
            "Tips the cube by 180 degrees onto the face opposite the start, with two pivots.",
            8,
            False,
            above,
            flip.target_pose,
            [
                ObjectState((BOTTOM,)),
                ObjectState((0, BOTTOM)),
                ObjectState((0, BOTTOM)),
                ObjectState((0,)),
                ObjectState((0,)),
                ObjectState((0, TOP)),
                ObjectState((0, TOP)),
                ObjectState((TOP,)),
            ],
            [
                (FingerState(TOP, False),),
                (FingerState(TOP, True),),
                (FingerState(TOP, True),),
                (FingerState(TOP, False),),
                (FingerState(1, False),),
                (FingerState(1, True),),
                (FingerState(1, True),),
                (FingerState(1, True),),
            ],
        ),
        GraphCase(
            "rotate_about_corner_onto_face_0",
            "Sets the cube down on its +x face, turned by 30 degrees about z, which needs a rotation "
            "about a bottom corner.",
            len(corner.object_states),
            True,
            above,
            corner.target_pose,
            corner.object_states,
            [fingers[:1] for fingers in corner.finger_states],
        ),
    ]


def main() -> None:
    arguments = sys.argv[1:]
    num_fingers = 2 if arguments[:1] == ["--two-fingers"] else 1
    arguments = arguments[num_fingers - 1 :]
    known = {case.name: case for case in graph_cases(num_fingers)}
    cases = list(known.values())
    if arguments:
        cases = []
        for argument in arguments:
            name, _, num_segments = argument.partition("=")
            if name not in known:
                raise ValueError(f"Unknown case {name}. Known cases: {list(known)}.")
            case = known[name]
            cases.append(case._replace(num_segments=int(num_segments)) if num_segments else case)
    base_problem = dataclasses.replace(PROBLEM, num_fingers=num_fingers)
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    write_run_details(
        output_dir,
        base_problem,
        {
            "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
            "num_mosek_threads": NUM_MOSEK_THREADS,
            "num_sampled_paths": NUM_SAMPLED_PATHS,
        },
    )
    results, drawn = [], []
    for case in cases:
        problem = dataclasses.replace(case.problem, num_fingers=num_fingers)
        result, page_case = _plan_case(problem, case)
        results.append(result)
        drawn.append(page_case)
        (output_dir / "graph_results.json").write_text(json.dumps(results, indent=1))
        run = {
            "problem": make_problem_values_for_run(base_problem),
            "knot_point_layout": KNOT_POINT_LAYOUT,
            "cases": drawn,
        }
        (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def write_run_details(output_dir: Path, problem: SpatialManipulationProblem, settings: dict) -> None:
    """Writes run_details.json with the commit SHA, the problem and settings, and
    uncommitted.patch with the uncommitted changes, into output_dir."""
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    patch = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True, check=True).stdout
    details = {
        "commit": sha.strip(),
        "problem": {key: _json_value(value) for key, value in vars(problem).items()},
    } | settings
    (output_dir / "run_details.json").write_text(json.dumps(details, indent=1))
    (output_dir / "uncommitted.patch").write_text(patch)


def _json_value(value: object) -> object:
    """Returns value as JSON can hold it: a NumPy array or scalar as a list or a number, a dataclass
    as a dict, and any other value as it is."""
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


def make_problem_values_for_run(problem: SpatialManipulationProblem) -> dict:
    """Returns the half extents, corners, number of fingers, finger radius and both friction
    coefficients of problem."""
    return {
        "half_extents": problem.half_extents.tolist(),
        "corners": problem.corners.tolist(),
        "num_fingers": problem.num_fingers,
        "finger_radius": problem.finger_radius,
        "table_friction_coeff": problem.table_friction_coeff,
        "finger_object_friction_coeff": problem.finger_object_friction_coeff,
    }


def make_case_problem_values(problem: SpatialManipulationProblem) -> dict:
    """Returns the table's edge, table_edge_x, and whether table sliding and sliding while turning
    are allowed, of the problem of one case."""
    return {
        "table_edge_x": problem.table_edge_x,
        "allow_table_sliding": problem.allow_table_sliding,
        "allow_table_sliding_while_turning": problem.allow_table_sliding_while_turning,
    }


def _plan_case(problem: SpatialManipulationProblem, case: GraphCase) -> tuple[dict, dict]:
    """Plans one case with the graph and with its hand-picked sequence, and returns the numbers and
    the best candidate's trajectories in the format of solve_cases.py."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    print(f"\n{case.name}: {case.num_segments} segments, corner states {case.include_corner_states}", flush=True)
    start = time.time()
    result = plan(
        problem,
        case.num_segments,
        n,
        INITIAL_POSE,
        case.initial_finger_positions,
        case.target_pose,
        case.include_corner_states,
        problem.num_fingers > 1,
        NUM_SAMPLED_PATHS,
        NUM_MOSEK_THREADS,
        object_state_sequence=None,
        program_cache=None,
        rounding_executor=None,
    )
    total_wall_time = time.time() - start
    print(
        f"  graph: L={result.relaxed_cost:.6g} status={result.relaxed_solution_result} "
        f"mosek rescode={result.relaxed_mosek_rescode} solution status={result.relaxed_mosek_solution_status} "
        f"mosek_time={result.relaxed_mosek_time:.1f}s build={result.graph_build_wall_time:.1f}s "
        f"total={total_wall_time:.1f}s pairs per segment={result.num_pairs_per_segment} "
        f"contact face sets per segment={result.num_contact_face_sets_per_segment}",
        flush=True,
    )
    candidates = []
    for candidate in result.candidates:
        sequence = _sequence_names(candidate.object_states, candidate.finger_states)
        print(
            f"  {'largest' if candidate.is_largest_weight else 'sampled'}: {sequence} | restriction "
            f"L={candidate.restriction.cost:.6g} | SNOPT {candidate.rounded.success} U={candidate.rounded.cost:.6g}",
            flush=True,
        )
        candidates.append(
            {
                "is_largest_weight": candidate.is_largest_weight,
                "sequence": sequence,
                "restriction_cost": candidate.restriction.cost,
                "snopt_success": candidate.rounded.success,
                "snopt_cost": candidate.rounded.cost,
            }
        )
    arguments = (
        problem,
        case.hand_picked_object_states,
        case.hand_picked_finger_states,
        n,
        INITIAL_POSE,
        case.initial_finger_positions,
        case.target_pose,
    )
    restriction, _, _ = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, NUM_MOSEK_THREADS
    )
    rounded = solve_state_sequence_with_snopt(*arguments, restriction.knot_points)
    hand_picked_sequence = _sequence_names(case.hand_picked_object_states, case.hand_picked_finger_states)
    print(
        f"  hand-picked: {hand_picked_sequence} | L={restriction.cost:.6g} mosek_time="
        f"{restriction.mosek_time:.2f}s | SNOPT {rounded.success} U={rounded.cost:.6g}",
        flush=True,
    )
    best = result.best
    numbers = {
        "name": case.name,
        "num_segments": case.num_segments,
        "include_corner_states": case.include_corner_states,
        "graph": {
            "cost": result.relaxed_cost,
            "success": result.relaxed_success,
            "solution_result": result.relaxed_solution_result,
            "mosek_rescode": result.relaxed_mosek_rescode,
            "mosek_solution_status": result.relaxed_mosek_solution_status,
            "mosek_reported_solve_time": result.relaxed_mosek_time,
            "build_wall_time": result.graph_build_wall_time,
            "plan_wall_time": total_wall_time,
            "num_pairs_per_segment": result.num_pairs_per_segment,
            "num_contact_face_sets_per_segment": result.num_contact_face_sets_per_segment,
            "candidates": candidates,
        },
        "hand_picked": {
            "sequence": hand_picked_sequence,
            "restriction_cost": restriction.cost,
            "restriction_mosek_time": restriction.mosek_time,
            "snopt_success": rounded.success,
            "snopt_cost": rounded.cost,
        },
    }
    page_case = {
        "name": case.name,
        "description": f"{case.description} Best candidate of the graph: {_sequence_names(best.object_states, best.finger_states)}. "
        f"Graph bound L = {result.relaxed_cost:.4g}. Relaxed: first moments of the graph's relaxation on the "
        "candidate's vertices.",
        "object_states": [state.name() for state in best.object_states],
        "finger_states": [[finger.name() for finger in fingers] for fingers in best.finger_states],
        "initial_pose": INITIAL_POSE.tolist(),
        "initial_finger_positions": case.initial_finger_positions.tolist(),
        "target_pose": case.target_pose.tolist(),
        **make_case_problem_values(problem),
        "relaxation": {
            "success": result.relaxed_success,
            "cost": result.relaxed_cost,
            "mosek_reported_solve_time": result.relaxed_mosek_time,
            "knot_points": [z.tolist() for z in drop_repeated_knot_points(best.relaxed_knot_points, n)],
        },
        "rounding": {
            "success": best.rounded.success,
            "cost": best.rounded.cost,
            "rounding_wall_time": best.rounded.wall_time,
            "knot_points": [z.tolist() for z in drop_repeated_knot_points(best.rounded.knot_points, n)],
        },
    }
    return numbers, page_case


def _sequence_names(object_states: list[ObjectState], finger_states: list[tuple[FingerState, ...]]) -> str:
    return ", ".join(
        "/".join([o.name()] + [f.name() for f in fingers]) for o, fingers in zip(object_states, finger_states)
    )


if __name__ == "__main__":
    main()
