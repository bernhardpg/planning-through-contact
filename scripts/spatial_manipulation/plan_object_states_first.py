"""Plans cases of plan_with_graph.py in two steps: first the graph over the box's states only, with
the fingers replaced by their summed force and torque, then plan with the box's states fixed to
each of the first graph's best sequences.

With --reference-run, the script first checks the bound: for every box sequence that plan rounded
in that run of plan_with_graph.py, it solves the box graph restricted to that sequence and prints
its bound L next to the rounded cost U. L ≤ U must hold. It writes results.json with every number
printed, and run.json in the format of plan_with_graph.py, with the best rounded plan of each case.

Run from the repo root:
    PYTHONPATH=.:scripts/spatial_manipulation .venv/bin/python \
        scripts/spatial_manipulation/plan_object_states_first.py [--two-fingers] [--threads T] \
        [--reference-run RUN_FOLDER] [--only-check] [case[=T] ...]
"""

import argparse
import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path

from cases import INITIAL_POSE, PROBLEM
from plan_with_graph import NUM_KNOT_POINTS_PER_SEGMENT, GraphCase, _sequence_names, graph_cases
from planning_through_contact.planning.planar.multi_finger_pushing import drop_repeated_knot_points
from planning_through_contact.planning.spatial.spatial_manipulation import ObjectState, SpatialManipulationProblem
from planning_through_contact.planning.spatial.spatial_manipulation_time_expanded import (
    plan_object_states,
    plan_object_states_then_fingers,
)

NUM_OBJECT_STATE_SEQUENCES = 5
NUM_SAMPLED_PATHS = 10
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/spatial_manipulation/plan_object_states_first")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-fingers", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--only-check", action="store_true")
    parser.add_argument("cases", nargs="*")
    arguments = parser.parse_args()
    num_fingers = 2 if arguments.two_fingers else 1
    known = {case.name: case for case in graph_cases(num_fingers)}
    cases = list(known.values())
    if arguments.cases:
        cases = []
        for argument in arguments.cases:
            name, _, num_segments = argument.partition("=")
            cases.append(known[name]._replace(num_segments=int(num_segments)) if num_segments else known[name])
    problem = dataclasses.replace(PROBLEM, num_fingers=num_fingers)
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    results, drawn = [], []
    for case in cases:
        numbers: dict = {"name": case.name, "num_segments": case.num_segments, "num_threads": arguments.threads}
        if arguments.reference_run is not None:
            numbers["check"] = _check_bound(problem, case, arguments.reference_run, arguments.threads)
        if not arguments.only_check:
            plan_numbers, page_case = _plan_case(problem, case, arguments.threads)
            numbers |= plan_numbers
            if page_case is not None:
                drawn.append(page_case)
        results.append(numbers)
        (output_dir / "results.json").write_text(json.dumps(results, indent=1))
        run = {
            "problem": {
                "half_extents": problem.half_extents.tolist(),
                "corners": problem.corners.tolist(),
                "num_fingers": problem.num_fingers,
                "finger_radius": problem.finger_radius,
            },
            "knot_point_layout": "(p, R row by row, finger positions in B, finger forces in B, table "
            "forces in W, one per corner in the order of corners)",
            "cases": drawn,
        }
        (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _object_states_from_sequence(sequence: str) -> list[ObjectState]:
    """Returns the box states of a sequence written by _sequence_names, such as
    "flat_5/free_4, pivot_0_5/contact_1"."""
    names = [segment.split("/")[0] for segment in sequence.split(", ")]
    return [ObjectState(tuple(int(i) for i in name.split("_")[1:])) for name in names]


def _check_bound(
    problem: SpatialManipulationProblem, case: GraphCase, reference_run: Path, num_threads: int
) -> list[dict]:
    """Solves the box graph restricted to each box sequence that rounded in the reference run, and
    returns its bound L and the rounded cost U."""
    reference = {c["name"]: c for c in json.loads((reference_run / "graph_results.json").read_text())}
    if case.name not in reference or reference[case.name]["num_segments"] != case.num_segments:
        print(f"  check: no run of {case.name} with {case.num_segments} segments in {reference_run}")
        return []
    reference_case = reference[case.name]
    rounded = [(c["sequence"], c["snopt_cost"]) for c in reference_case["graph"]["candidates"] if c["snopt_success"]]
    rounded += [(reference_case["hand_picked"]["sequence"], reference_case["hand_picked"]["snopt_cost"])]
    rounded = [pair for pair in rounded if len(pair[0].split(", ")) == case.num_segments]
    checks = []
    for sequence in dict.fromkeys(_sequence_names(_object_states_from_sequence(s), [()] * case.num_segments) for s, _ in rounded):
        U = min(u for s, u in rounded if sequence == _sequence_names(_object_states_from_sequence(s), [()] * case.num_segments))
        result = plan_object_states(
            problem,
            case.num_segments,
            NUM_KNOT_POINTS_PER_SEGMENT,
            INITIAL_POSE,
            case.initial_finger_positions,
            case.target_pose,
            case.include_corner_states,
            1,
            num_threads,
            object_state_sequence=_object_states_from_sequence(sequence),
        )
        print(
            f"  check {sequence}: L={result.relaxed_cost:.6g} ({result.relaxed_success}) U={U:.6g} "
            f"L<=U {result.relaxed_cost <= U + 1e-6}",
            flush=True,
        )
        checks.append({"sequence": sequence, "L": result.relaxed_cost, "success": result.relaxed_success, "U": U})
    return checks


def _plan_case(problem: SpatialManipulationProblem, case: GraphCase, num_threads: int) -> tuple[dict, dict | None]:
    """Plans one case with the box graph first, then the fingers, and returns the numbers and the
    best rounded plan in the format of plan_with_graph.py, or None if no plan rounded."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    print(f"\n{case.name}: {case.num_segments} segments, corner states {case.include_corner_states}", flush=True)
    start = time.time()
    result = plan_object_states_then_fingers(
        problem,
        case.num_segments,
        n,
        INITIAL_POSE,
        case.initial_finger_positions,
        case.target_pose,
        case.include_corner_states,
        NUM_OBJECT_STATE_SEQUENCES,
        NUM_SAMPLED_PATHS,
        num_threads,
    )
    total_wall_time = time.time() - start
    graph = result.object_graph
    print(
        f"  box graph: L={graph.relaxed_cost:.6g} success={graph.relaxed_success} "
        f"mosek_time={graph.relaxed_mosek_time:.2f}s build={graph.graph_build_wall_time:.1f}s "
        f"vertices={graph.num_vertices} edges={graph.num_edges} sets={graph.num_sets} "
        f"sequences={graph.sequence_wall_time:.1f}s",
        flush=True,
    )
    sequences = []
    for sequence, cost, finger_plan in zip(graph.object_state_sequences, graph.sequence_costs, result.finger_plans):
        names = _sequence_names(sequence, [()] * len(sequence))
        entry: dict = {"object_states": names, "box_graph_cost": cost}
        if finger_plan is None:
            print(f"  {names}: box L={cost:.6g} | no finger path", flush=True)
        else:
            best = finger_plan.best
            entry |= {
                "L": finger_plan.relaxed_cost,
                "success": finger_plan.relaxed_success,
                "mosek_time": finger_plan.relaxed_mosek_time,
                "build_wall_time": finger_plan.graph_build_wall_time,
                "best_sequence": _sequence_names(best.object_states, best.finger_states),
                "snopt_success": best.rounded.success,
                "U": best.rounded.cost,
                "num_rounded": sum(c.rounded.success for c in finger_plan.candidates),
                "num_candidates": len(finger_plan.candidates),
            }
            print(
                f"  {names}: box L={cost:.6g} | L={finger_plan.relaxed_cost:.6g} ({finger_plan.relaxed_solution_result}) "
                f"mosek={finger_plan.relaxed_mosek_time:.1f}s build={finger_plan.graph_build_wall_time:.1f}s | "
                f"rounded {entry['num_rounded']} of {entry['num_candidates']}, best SNOPT {best.rounded.success} "
                f"U={best.rounded.cost:.6g} L<=U {cost <= best.rounded.cost + 1e-6 or not best.rounded.success}",
                flush=True,
            )
        sequences.append(entry)
    print(f"  total wall time {total_wall_time:.1f}s", flush=True)
    numbers = {
        "box_graph": {
            "cost": graph.relaxed_cost,
            "success": graph.relaxed_success,
            "mosek_reported_solve_time": graph.relaxed_mosek_time,
            "build_wall_time": graph.graph_build_wall_time,
            "num_vertices": graph.num_vertices,
            "num_edges": graph.num_edges,
            "num_sets": graph.num_sets,
            "sequence_wall_time": graph.sequence_wall_time,
        },
        "sequences": sequences,
        "total_wall_time": total_wall_time,
    }
    rounded = [
        (finger_plan, finger_plan.best)
        for finger_plan in result.finger_plans
        if finger_plan is not None and finger_plan.best.rounded.success
    ]
    if not rounded:
        return numbers, None
    finger_plan, best = min(rounded, key=lambda pair: pair[1].rounded.cost)
    page_case = {
        "name": case.name,
        "description": f"{case.description} Planned with the box graph first: "
        f"{_sequence_names(best.object_states, best.finger_states)}. Box graph bound L = {graph.relaxed_cost:.4g}. "
        "Relaxed: first moments of the relaxation with the box's states fixed, on the candidate's vertices.",
        "object_states": [state.name() for state in best.object_states],
        "finger_states": [[finger.name() for finger in fingers] for fingers in best.finger_states],
        "initial_pose": INITIAL_POSE.tolist(),
        "initial_finger_positions": case.initial_finger_positions.tolist(),
        "target_pose": case.target_pose.tolist(),
        "relaxation": {
            "success": finger_plan.relaxed_success,
            "cost": finger_plan.relaxed_cost,
            "mosek_reported_solve_time": finger_plan.relaxed_mosek_time,
            "knot_points": [z.tolist() for z in drop_repeated_knot_points(best.relaxed_knot_points, n)],
        },
        "rounding": {
            "success": best.rounded.success,
            "cost": best.rounded.cost,
            "snopt_wall_time": best.rounded.wall_time,
            "knot_points": [z.tolist() for z in drop_repeated_knot_points(best.rounded.knot_points, n)],
        },
    }
    return numbers, page_case


if __name__ == "__main__":
    main()
