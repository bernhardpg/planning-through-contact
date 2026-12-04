"""Plans test cases of cases.py with plan_object_states_then_fingers: takes sequences of object
states from the flow of the graph over the object's states only, places the fingers on each with
plan, and removes a sequence from the graph when that fails.

With --reference-run, the script first checks the bound: for every object sequence that plan
rounded in that run of plan_cases_with_graph.py, it solves the object graph restricted to that
sequence and prints its bound L next to the rounded cost U. L ≤ U must hold.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/plan_object_states_first.py [--threads T] \
        [--rounding-processes P] [--build-processes B] [--seconds-after-first-plan T] \
        [--max-seconds S] \
        [--reference-run RUN_FOLDER] [--only-check] [case ...]
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from cases import Case, all_cases
from plan_cases_with_graph import _finite_or_none, _pose_values, _problem_data, _segments_data
from planning_through_contact.planning.planar.multi_finger_pushing import (
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    all_object_states,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    ObjectStatesThenFingersResult,
    plan_object_states,
    plan_object_states_then_fingers,
)

ALLOW_SLIDING = True
NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_SAMPLED_PATHS = 10
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation_object_states_first")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", help="Cases to plan. Default: all of cases.py.")
    parser.add_argument("--threads", type=int, default=4, help="MOSEK threads.")
    parser.add_argument(
        "--rounding-processes",
        type=int,
        default=1,
        help="Worker processes that round the finger sequences, each with --threads MOSEK threads.",
    )
    parser.add_argument(
        "--build-processes",
        type=int,
        default=8,
        help="Worker processes that check which sets are infeasible, each with 1 MOSEK thread.",
    )
    parser.add_argument(
        "--seconds-after-first-plan",
        type=float,
        default=0.0,
        help="Seconds to keep searching after the first rounded plan.",
    )
    parser.add_argument("--max-seconds", type=float, default=600.0, help="Seconds to stop at.")
    parser.add_argument("--reference-run", type=Path, help="A run folder of plan_cases_with_graph.py.")
    parser.add_argument("--only-check", action="store_true", help="Only check the bound.")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cases = [c for c in all_cases() if not arguments.cases or c.name in arguments.cases]
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    entries = []
    for case in cases:
        entry: dict = {"name": f"{case.name}_object_first"}
        if arguments.reference_run is not None:
            entry["check"] = _check_bound(case, arguments.reference_run, arguments.threads)
        if not arguments.only_check:
            entry |= _plan(case, arguments)
        entries.append(entry)
        run = {"num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT, "cases": entries}
        (output_dir / "run.json").write_text(json.dumps(run, indent=1))


def _check_bound(case: Case, reference_run: Path, threads: int) -> list[dict]:
    """Returns, per object sequence that the reference run rounded, the object graph's bound
    restricted to it and the lowest rounded cost U."""
    run = json.loads((reference_run / "run.json").read_text())
    reference = next(c for c in run["cases"] if c["name"].startswith(case.name))
    lowest_cost: dict[tuple[str, ...], float] = {}
    for candidate in reference["graph"]["candidates"]:
        if candidate["rounded_success"]:
            key = tuple(candidate["object_states"])
            lowest_cost[key] = min(lowest_cost.get(key, float("inf")), candidate["rounded_cost"])
    states = {s.name(): s for s in all_object_states(case.problem, ALLOW_SLIDING)}
    checks = []
    for names, cost in lowest_cost.items():
        result = plan_object_states(
            case.problem,
            len(names),
            NUM_KNOT_POINTS_PER_SEGMENT,
            case.initial_pose,
            case.initial_finger_positions,
            case.target_pose,
            ALLOW_SLIDING,
            num_mosek_threads=threads,
            object_state_sequence=[states[name] for name in names],
        )
        print(
            f"{case.name} check: L={result.relaxed_cost:.4g} ({result.relaxed_success}) "
            f"U={cost:.4g} L<=U {result.relaxed_cost <= cost + 1e-6} | {list(names)}",
            flush=True,
        )
        checks.append(
            {
                "object_states": list(names),
                "L": result.relaxed_cost,
                "success": result.relaxed_success,
                "U": cost,
            }
        )
    return checks


def _plan(case: Case, arguments: argparse.Namespace) -> dict:
    """Plans the case and returns its run.json fields."""
    result = plan_object_states_then_fingers(
        case.problem,
        len(case.object_states),
        NUM_KNOT_POINTS_PER_SEGMENT,
        case.initial_pose,
        case.initial_finger_positions,
        case.target_pose,
        ALLOW_SLIDING,
        NUM_SAMPLED_PATHS,
        arguments.threads,
        arguments.rounding_processes,
        arguments.seconds_after_first_plan,
        arguments.max_seconds,
        arguments.build_processes,
    )
    root = result.root
    num_fine_solves = sum(t.finger_plan is not None for t in result.tried)
    print(
        f"{case.name}: U={result.best_cost:.4g} bound={root.relaxed_cost:.4g} "
        f"stop={result.stop_reason} | coarse_solves={result.num_coarse_solves} "
        f"fine_solves={num_fine_solves} | coarse_mosek={result.coarse_mosek_time:.1f}s "
        f"fine_mosek={result.fine_mosek_time:.1f}s | coarse_wall={result.coarse_wall_time:.1f}s "
        f"fine_wall={result.fine_wall_time:.1f}s | vertices={root.num_vertices} "
        f"edges={root.num_edges}",
        flush=True,
    )
    for tried in result.tried:
        print(
            f"  tried object L={tried.object_graph_cost:.4g} fine relaxation "
            f"{'infeasible' if tried.is_fine_relaxation_infeasible else 'feasible'} "
            f"U={tried.rounded_cost:.4g} | {_names(tried.object_states)}",
            flush=True,
        )
    best = result.best
    if best is None:
        raise ValueError(f"No sequence of {case.name} rounded.")
    gap = (result.best_cost - root.relaxed_cost) / result.best_cost
    print(f"  gap={100 * gap:.1f}%", flush=True)
    (best_plan,) = [
        tried.finger_plan
        for tried in result.tried
        if tried.finger_plan is not None and best in tried.finger_plan.candidates
    ]
    n = NUM_KNOT_POINTS_PER_SEGMENT
    return {
        "problem": _problem_data(case),
        "initial_pose": _pose_values(case.initial_pose),
        "target_pose": _pose_values(case.target_pose),
        "segments": _segments_data(case, best.object_states, best.finger_states),
        "results": {
            "object_first": {
                # plan's relaxation with the object's states fixed, and its first moments on the
                # sequence of the rounded plan.
                "relaxation": {
                    "success": best_plan.relaxed_success,
                    "cost": _finite_or_none(best_plan.relaxed_cost),
                    "knot_points": [
                        z.tolist() for z in drop_repeated_knot_points(best.relaxed_knot_points, n)
                    ],
                },
                "rounding": {
                    "success": best.rounded.success,
                    "cost": _finite_or_none(best.rounded.cost),
                    "rounding_wall_time": best.rounded.wall_time,
                    "knot_points": [
                        z.tolist() for z in drop_repeated_knot_points(best.rounded.knot_points, n)
                    ],
                },
            },
        },
        "object_graph": {
            "object_states": _names(root.object_state_sequence),
            # Rows (x, z, cos θ, sin θ, Fx, Fy, τ) with F and τ in B, n per segment.
            "knot_points": [z.tolist() for z in root.largest_flow_knot_points],
            "L": root.relaxed_cost,
            "success": root.relaxed_success,
            "mosek_time": root.relaxed_mosek_time,
            "build_wall_time": root.graph_build_wall_time,
            "num_vertices": root.num_vertices,
            "num_edges": root.num_edges,
        },
        "search": {
            "best_U": _finite_or_none(result.best_cost),
            "bound": root.relaxed_cost,
            "gap": gap,
            "stop_reason": result.stop_reason,
            "num_coarse_solves": result.num_coarse_solves,
            "num_fine_solves": num_fine_solves,
            "coarse_mosek_time": result.coarse_mosek_time,
            "fine_mosek_time": result.fine_mosek_time,
            "coarse_wall_time": result.coarse_wall_time,
            "fine_wall_time": result.fine_wall_time,
            "tried": [
                {
                    "object_states": _names(tried.object_states),
                    "object_L": tried.object_graph_cost,
                    "fine_relaxation_infeasible": tried.is_fine_relaxation_infeasible,
                    "best_U": _finite_or_none(tried.rounded_cost),
                }
                for tried in result.tried
            ],
            "timing": _timing(result, arguments.rounding_processes),
        },
    }


def _timing(result: ObjectStatesThenFingersResult, num_rounding_processes: int) -> dict:
    """Returns the solves' MOSEK times and the rounding steps of the search, without build times.

    A fine solve is plan's relaxation with the object's states fixed. A rounding step is one finger
    sequence's restriction and SNOPT solve. The rounding wall time sums, over the fine solves, the
    time from the end of the relaxation's solve until the last rounding step finishes.
    """
    finger_plans = [t.finger_plan for t in result.tried if t.finger_plan is not None]
    steps = [
        {
            "object_states": _names(c.object_states),
            "finger_states": [[state.name() for state in fingers] for fingers in c.finger_states],
            "restriction_mosek_time": c.restriction.mosek_time,
            "restriction_success": c.restriction.success,
            "snopt_wall_time": c.rounded.wall_time,
            "snopt_success": c.rounded.success,
            "snopt_cost": _finite_or_none(c.rounded.cost) if c.rounded.success else None,
        }
        for finger_plan in finger_plans
        for c in finger_plan.candidates
    ]
    restriction_times = [step["restriction_mosek_time"] for step in steps]
    snopt_times = [step["snopt_wall_time"] for step in steps]
    timing = {
        "num_coarse_solves": result.num_coarse_solves,
        "coarse_mosek_time": result.coarse_mosek_time,
        "num_fine_solves": len(finger_plans),
        "fine_relaxation_mosek_time": sum(
            finger_plan.relaxed_mosek_time for finger_plan in finger_plans
        ),
        "num_rounding_steps": len(steps),
        "rounding_steps": steps,
        "rounding_wall_time": sum(finger_plan.rounding_wall_time for finger_plan in finger_plans),
        "num_rounding_processes": num_rounding_processes,
    }
    print(
        f"  timing: coarse {timing['num_coarse_solves']} solves {timing['coarse_mosek_time']:.2f}s | "
        f"fine {timing['num_fine_solves']} solves, relaxation MOSEK "
        f"{timing['fine_relaxation_mosek_time']:.2f}s | rounding steps "
        f"{len(steps)}, restriction MOSEK mean/median {np.mean(restriction_times):.2f}/"
        f"{np.median(restriction_times):.2f}s, SNOPT mean/median {np.mean(snopt_times):.2f}/"
        f"{np.median(snopt_times):.2f}s, rounding wall {timing['rounding_wall_time']:.2f}s with "
        f"{num_rounding_processes} processes",
        flush=True,
    )
    return timing


def _names(sequence: list[ObjectState]) -> list[str]:
    return [state.name() for state in sequence]


if __name__ == "__main__":
    main()
