"""Plans test cases of cases.py with the time-expanded graphs, which choose the states themselves.

The graph has the object's states of all_object_states, with sliding if ALLOW_SLIDING, and the
fingers' states, also past the table's edge when the table has one, over as many segments as the
case's hand-picked sequence. Each case is planned with the settings of PAIRWISE_COUPLING_SETTINGS
for the set per pair of states. With pairs and several fingers, each segment also has a set per
combination of an object state and every finger's contact face. Rounding tries the sequence of
largest weight and up to NUM_SAMPLED_PATHS sequences sampled from the weights, and keeps the best.
The script prints the graph's bound, every tried sequence and the rounding's wall time, saves a
GIF of the best rounded plan, and writes run.json, with one entry per case and pairs setting.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/plan_cases_with_graph.py [--no-tie-second-moments] \
        [--no-cut-paths-without-sliding-or-lifting] [--separate-kinematics-and-force-groups] \
        [--finger-displacement-in-world-frame] [--arm-rounding-options] \
        [--rotating-jaw-axis] [--num-mosek-threads N] [case ...]

Pairs tie the second moments across segments, as plan's tie_second_moments_across_segments, unless
--no-tie-second-moments is given. The relaxation has plan's cut on paths that never slide or lift
the object, as cut_paths_without_sliding_or_lifting, unless
--no-cut-paths-without-sliding-or-lifting is given. With --separate-kinematics-and-force-groups, the
cases are planned with plan's separate_kinematics_and_force_groups. With
--finger-displacement-in-world-frame, the cases' problems have finger_displacement_in_world_frame.
With --arm-rounding-options, SNOPT runs with ARM_ROUNDING_OPTIONS of cases.py. With
--rotating-jaw-axis, the cases' parallel-jaw grippers have a rotating jaw axis, as
with_rotating_jaw_axis of cases.py gives them, and every case named must have a gripper. MOSEK runs with
NUM_MOSEK_THREADS threads, or with N given by --num-mosek-threads.
"""

import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from cases import ARM_ROUNDING_OPTIONS, Case, all_cases, with_rotating_jaw_axis
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    RoundingOptions,
    TableContact,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    plan,
)
from planning_through_contact.visualize.vertical_plane_manipulation import animate_trajectories

CASES_IN_GRAPH = [
    "pivot_one_finger",
    "pivot_two_fingers",
    "slide_box",
    "grasp_and_lift_box",
    "pick_up_card",
]
ALLOW_SLIDING = True
PAIRWISE_COUPLING_SETTINGS = [True]
NUM_SAMPLED_PATHS = 100
NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_MOSEK_THREADS = 4
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation_graph")
SETTING = "graph"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", help=f"Cases to plan. Default: {CASES_IN_GRAPH}.")
    parser.add_argument(
        "--no-tie-second-moments",
        action="store_true",
        help="Plan with tie_second_moments_across_segments=False.",
    )
    parser.add_argument(
        "--no-cut-paths-without-sliding-or-lifting",
        action="store_true",
        help="Plan with cut_paths_without_sliding_or_lifting=False.",
    )
    parser.add_argument(
        "--separate-kinematics-and-force-groups",
        action="store_true",
        help="Plan with separate_kinematics_and_force_groups=True.",
    )
    parser.add_argument(
        "--finger-displacement-in-world-frame",
        action="store_true",
        help="Plan with the problems' finger_displacement_in_world_frame=True.",
    )
    parser.add_argument(
        "--arm-rounding-options",
        action="store_true",
        help="Run SNOPT with ARM_ROUNDING_OPTIONS of cases.py: a guess of the arms' angles from "
        "inverse kinematics, a cost on the change of each joint angle and a cap on each joint's turn "
        "between knot points.",
    )
    parser.add_argument(
        "--rotating-jaw-axis",
        action="store_true",
        help="Plan with the cases' parallel-jaw grippers given a rotating jaw axis by "
        "with_rotating_jaw_axis of cases.py.",
    )
    parser.add_argument(
        "--num-mosek-threads",
        type=int,
        default=NUM_MOSEK_THREADS,
        help=f"The number of MOSEK threads. Default: {NUM_MOSEK_THREADS}.",
    )
    arguments = parser.parse_args()
    tie_second_moments = not arguments.no_tie_second_moments
    cut_paths = not arguments.no_cut_paths_without_sliding_or_lifting
    names = arguments.cases or CASES_IN_GRAPH
    cases = [case for case in all_cases() if case.name in names]
    if arguments.finger_displacement_in_world_frame:
        cases = [
            case._replace(
                problem=dataclasses.replace(case.problem, finger_displacement_in_world_frame=True)
            )
            for case in cases
        ]
    if len(cases) != len(names):
        raise ValueError(f"Unknown case in {names}. Cases in the graph: {CASES_IN_GRAPH}.")
    if arguments.rotating_jaw_axis:
        without_gripper = [case.name for case in cases if case.problem.parallel_jaw_gripper is None]
        if without_gripper:
            raise ValueError(
                f"--rotating-jaw-axis needs cases with a parallel-jaw gripper, and {without_gripper} "
                "have none. Name only cases with a gripper."
            )
        cases = [with_rotating_jaw_axis(case) for case in cases]
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")
    separate_groups = arguments.separate_kinematics_and_force_groups
    rounding_options = (
        ARM_ROUNDING_OPTIONS if arguments.arm_rounding_options else RoundingOptions()
    )
    entries = [
        _plan_and_save(
            case,
            pairwise_coupling,
            tie_second_moments,
            cut_paths,
            separate_groups,
            rounding_options,
            arguments.num_mosek_threads,
            output_dir,
        )
        for case in cases
        for pairwise_coupling in PAIRWISE_COUPLING_SETTINGS
    ]
    run = {
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "num_mosek_threads": arguments.num_mosek_threads,
        "tie_second_moments_across_segments": tie_second_moments,
        "cut_paths_without_sliding_or_lifting": cut_paths,
        "separate_kinematics_and_force_groups": separate_groups,
        "finger_displacement_in_world_frame": arguments.finger_displacement_in_world_frame,
        "rounding_options": dataclasses.asdict(rounding_options),
        "rotating_jaw_axis": arguments.rotating_jaw_axis,
        "settings": [SETTING],
        "cases": entries,
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _plan_and_save(
    case: Case,
    pairwise_coupling: bool,
    tie_second_moments: bool,
    cut_paths: bool,
    separate_groups: bool,
    rounding_options: RoundingOptions,
    num_mosek_threads: int,
    output_dir: Path,
) -> dict:
    """Plans the case, prints and saves the outcome, and returns its run.json entry."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    contact_face_sets = pairwise_coupling and case.problem.num_fingers >= 2
    result = plan(
        case.problem,
        len(case.object_states),
        n,
        case.initial_pose,
        case.initial_finger_positions,
        case.target_pose,
        allow_sliding=ALLOW_SLIDING,
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        pairwise_coupling=pairwise_coupling,
        contact_face_sets=contact_face_sets,
        num_sampled_paths=NUM_SAMPLED_PATHS,
        num_mosek_threads=num_mosek_threads,
        tie_second_moments_across_segments=tie_second_moments and pairwise_coupling,
        cut_paths_without_sliding_or_lifting=cut_paths,
        separate_kinematics_and_force_groups=separate_groups,
        rounding_options=rounding_options,
    )
    pairs = "with pairs" if pairwise_coupling else "without pairs"
    print(
        f"{case.name}, {pairs}: graph success={result.relaxed_success} "
        f"L={result.relaxed_cost:.4g} mosek_time={result.relaxed_mosek_time:.2f}s "
        f"build_wall_time={result.graph_build_wall_time:.1f}s",
        flush=True,
    )
    for candidate in result.candidates:
        print(
            f"  {_source(candidate.is_largest_flow)}: "
            f"restriction success={candidate.restriction.success} "
            f"L={candidate.restriction.cost:.4g} | SNOPT success={candidate.rounded.success} "
            f"U={candidate.rounded.cost:.4g} | object {[s.name() for s in candidate.object_states]}"
            f" | fingers {[[f.name() for f in s] for s in candidate.finger_states]}",
            flush=True,
        )
    best = result.best
    succeeded = [c for c in result.candidates if c.rounded.success]
    print(
        f"  best: success={best.rounded.success} U={best.rounded.cost:.4g}, "
        f"{len(succeeded)} of {len(result.candidates)} sequences rounded, "
        f"rounding_wall_time={result.rounding_wall_time:.1f}s",
        flush=True,
    )
    name = f"{case.name}_{pairs.replace(' ', '_')}"
    restriction_knot_points = drop_repeated_knot_points(best.restriction.knot_points, n)
    rounded_knot_points = drop_repeated_knot_points(best.rounded.knot_points, n)
    is_restriction_infeasible = best.restriction.cost == np.inf
    animate_trajectories(
        case.problem,
        case.target_pose,
        best.object_states,
        best.finger_states,
        [
            (
                "restriction to the best sequence: infeasible"
                if is_restriction_infeasible
                else "restriction to the best sequence (first moments)",
                None if is_restriction_infeasible else restriction_knot_points,
            ),
            (
                f"rounded (SNOPT {'succeeded' if best.rounded.success else 'FAILED'})",
                rounded_knot_points,
            ),
        ],
        output_dir / f"{name}_{SETTING}.gif",
    )
    graph_status = "optimal" if result.relaxed_success else "MOSEK not optimal"
    return {
        "name": name,
        "description": (
            f"{case.description} Planned by the graph {pairs}: graph bound "
            f"L = {result.relaxed_cost:.4g} ({graph_status}), {len(succeeded)} of "
            f"{len(result.candidates)} tried sequences rounded, the best is shown."
        ),
        "problem": _problem_data(case),
        "initial_pose": _pose_values(case.initial_pose),
        "target_pose": _pose_values(case.target_pose),
        "segments": _segments_data(case, best.object_states, best.finger_states),
        "graph": {
            "pairwise_coupling": pairwise_coupling,
            "contact_face_sets": contact_face_sets,
            "cost": _finite_or_none(result.relaxed_cost),
            "success": result.relaxed_success,
            "mosek_reported_solve_time": result.relaxed_mosek_time,
            "build_wall_time": result.graph_build_wall_time,
            "rounding_wall_time": result.rounding_wall_time,
            "candidates": [
                {
                    "source": _source(c.is_largest_flow),
                    "object_states": [s.name() for s in c.object_states],
                    "finger_states": [[f.name() for f in s] for s in c.finger_states],
                    "restriction_cost": _finite_or_none(c.restriction.cost),
                    "restriction_success": c.restriction.success,
                    "rounded_cost": _finite_or_none(c.rounded.cost),
                    "rounded_success": c.rounded.success,
                }
                for c in result.candidates
            ],
        },
        "results": {
            SETTING: {
                "relaxation": {
                    "success": best.restriction.success,
                    "cost": _finite_or_none(best.restriction.cost),
                    "mosek_reported_solve_time": best.restriction.mosek_time,
                    "build_wall_time": best.restriction.build_wall_time,
                    "solve_wall_time": best.restriction.solve_wall_time,
                    "knot_points": [z.tolist() for z in restriction_knot_points],
                },
                "rounding": {
                    "success": best.rounded.success,
                    "cost": _finite_or_none(best.rounded.cost),
                    "rounding_options_cost": best.rounded.rounding_options_cost,
                    "rounding_wall_time": best.rounded.wall_time,
                    "solver": best.rounded.solver,
                    "solver_runs": [run._asdict() for run in best.rounded.solver_runs],
                    "knot_points": [z.tolist() for z in rounded_knot_points],
                },
            },
        },
    }


def _problem_data(case: Case) -> dict:
    problem = case.problem
    return {
        "object_vertices": problem.object_vertices.tolist(),
        "mass": problem.mass,
        "table_friction_coeff": problem.table_friction_coeff,
        "finger_object_friction_coeff": problem.finger_object_friction_coeff,
        "table_edge_x": problem.table_edge_x if np.isfinite(problem.table_edge_x) else None,
        "num_fingers": problem.num_fingers,
        "finger_radius": problem.finger_radius,
        "wall": None if problem.wall is None else problem.wall._asdict(),
        "arms": None if problem.arms is None else [dataclasses.asdict(arm) for arm in problem.arms],
        "hand": None if problem.hand is None else dataclasses.asdict(problem.hand),
        "parallel_jaw_gripper": (
            None
            if problem.parallel_jaw_gripper is None
            else dataclasses.asdict(problem.parallel_jaw_gripper)
        ),
    }


def _segments_data(
    case: Case,
    object_states: list[ObjectState],
    finger_states: list[tuple[FingerState, ...]],
) -> list[dict]:
    return [
        {
            "object_state": object_state.name(),
            "corners_on_table": object_state.corners_on_table(case.problem.num_faces),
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
        for object_state, fingers in zip(object_states, finger_states)
    ]


def _source(is_largest_flow: bool) -> str:
    return "largest flow" if is_largest_flow else "sampled"


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _pose_values(pose: PlanarPose) -> list[float]:
    """Returns (x, z, cos theta, sin theta), with PlanarPose.y as the height z."""
    return [pose.x, pose.y, float(np.cos(pose.theta)), float(np.sin(pose.theta))]


if __name__ == "__main__":
    main()
