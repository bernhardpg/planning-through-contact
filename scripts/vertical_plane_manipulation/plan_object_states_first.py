"""Plans test cases of cases.py with plan_with_branch_and_bound_over_object_states: a best-first
search over sequences of object states, bounded by the graph over the object's states only, with
plan placing the fingers at each full sequence.

With --reference-run, the script first checks the bound: for every object sequence that plan
rounded in that run of plan_cases_with_graph.py, it solves the object graph restricted to that
sequence and prints its bound L next to the rounded cost U. L ≤ U must hold.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/plan_object_states_first.py [--threads T] \
        [--rounding-processes P] [--gap-tolerance G] [--max-nodes N] [--max-seconds S] \
        [--reference-run RUN_FOLDER] [--only-check] [case ...]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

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
    plan_object_states,
    plan_with_branch_and_bound_over_object_states,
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
    parser.add_argument("--gap-tolerance", type=float, default=0.01, help="Relative gap to stop at.")
    parser.add_argument("--max-nodes", type=int, default=1000, help="Expanded nodes to stop at.")
    parser.add_argument("--max-seconds", type=float, default=3600.0, help="Seconds to stop at.")
    parser.add_argument("--reference-run", type=Path, help="A run folder of plan_cases_with_graph.py.")
    parser.add_argument("--only-check", action="store_true", help="Only check the bound.")
    arguments = parser.parse_args()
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
    """Plans the case by branch-and-bound and returns its run.json fields."""
    result = plan_with_branch_and_bound_over_object_states(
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
        arguments.gap_tolerance,
        arguments.max_nodes,
        arguments.max_seconds,
    )
    root = result.root
    gap = (result.best_cost - result.lower_bound) / result.best_cost
    num_fine_solves = sum(leaf.finger_plan is not None for leaf in result.leaves)
    print(
        f"{case.name}: root L={root.relaxed_cost:.4g} mosek={root.relaxed_mosek_time:.2f}s "
        f"vertices={root.num_vertices} edges={root.num_edges} | best U={result.best_cost:.4g} "
        f"bound={result.lower_bound:.4g} gap={100 * gap:.2f}% stop={result.stop_reason} | "
        f"expanded={result.num_expanded_nodes} coarse_solves={result.num_coarse_solves} "
        f"leaves={len(result.leaves)} fine_solves={num_fine_solves} | "
        f"coarse={result.coarse_wall_time:.1f}s fine={result.fine_wall_time:.1f}s",
        flush=True,
    )
    for leaf in result.leaves:
        plan_result = leaf.finger_plan
        rounded = [] if plan_result is None else [c for c in plan_result.candidates if c.rounded.success]
        print(
            f"  leaf object L={leaf.object_graph_cost:.4g} "
            + (
                "no path through the graphs"
                if plan_result is None
                else f"fingers L={plan_result.relaxed_cost:.4g} rounded {len(rounded)} of "
                f"{len(plan_result.candidates)} best U="
                f"{min((c.rounded.cost for c in rounded), default=float('inf')):.4g}"
            )
            + f" | {_names(leaf.object_states)}",
            flush=True,
        )
    best = result.best
    if best is None:
        raise ValueError(f"No leaf of {case.name} rounded.")
    n = NUM_KNOT_POINTS_PER_SEGMENT
    return {
        "problem": _problem_data(case),
        "initial_pose": _pose_values(case.initial_pose),
        "target_pose": _pose_values(case.target_pose),
        "segments": _segments_data(case, best.object_states, best.finger_states),
        "results": {
            "object_first": {
                "relaxation": {
                    "success": best.restriction.success,
                    "cost": _finite_or_none(best.restriction.cost),
                    "knot_points": [
                        z.tolist() for z in drop_repeated_knot_points(best.restriction.knot_points, n)
                    ],
                },
                "rounding": {
                    "success": best.rounded.success,
                    "cost": _finite_or_none(best.rounded.cost),
                    "snopt_wall_time": best.rounded.wall_time,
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
        "branch_and_bound": {
            "best_U": _finite_or_none(result.best_cost),
            "lower_bound": result.lower_bound,
            "gap": gap,
            "stop_reason": result.stop_reason,
            "num_expanded_nodes": result.num_expanded_nodes,
            "num_coarse_solves": result.num_coarse_solves,
            "num_leaves": len(result.leaves),
            "num_fine_solves": num_fine_solves,
            "coarse_wall_time": result.coarse_wall_time,
            "fine_wall_time": result.fine_wall_time,
            "leaves": [
                {
                    "object_states": _names(leaf.object_states),
                    "object_L": leaf.object_graph_cost,
                    "fingers_L": None
                    if leaf.finger_plan is None
                    else _finite_or_none(leaf.finger_plan.relaxed_cost),
                    "best_U": None
                    if leaf.finger_plan is None
                    else _finite_or_none(
                        min(
                            (c.rounded.cost for c in leaf.finger_plan.candidates if c.rounded.success),
                            default=float("inf"),
                        )
                    ),
                }
                for leaf in result.leaves
            ],
        },
    }


def _names(sequence: list[ObjectState]) -> list[str]:
    return [state.name() for state in sequence]


if __name__ == "__main__":
    main()
