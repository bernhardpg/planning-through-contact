"""Plans cases of plan_with_graph.py with plan_object_states_then_fingers: the graph over the
box's states only, with the fingers replaced by their summed force and torque, gives a sequence of
box states, plan places the fingers on it, and a sequence that does not round is removed from the
box graph before the next solve.

With --reference-run, the script first checks the bound, as _check_bound states, against every
sequence that rounded in that run of plan_with_graph.py. L ≤ U must hold. It writes results.json
with every number printed, run.json in the format of plan_with_graph.py, with the best rounded
plan of each case, and run_details.json and uncommitted.patch as plan_with_graph.py does.

Run from the repo root:
    PYTHONPATH=.:scripts/spatial_manipulation .venv/bin/python \
        scripts/spatial_manipulation/plan_object_states_first.py [--two-fingers] [--threads T] \
        [--rounding-processes P] [--seconds-after-first-plan S] [--max-seconds S] \
        [--reference-run RUN_FOLDER] [--only-check] [--distance-to-object D] [--allow-table-sliding] \
        [--allow-table-sliding-while-turning] [--faces-in-object-states I ...] \
        [--finger-contact-faces I ...] [--finger-object-friction-coeff MU] [case[=T] ...]

Each case is planned in its problem from cases.py, which sets the table's edge, table sliding and
sliding while turning where the case needs them. The flags below change that problem.
With --distance-to-object D, the problem's distance_to_object_cost is
DistanceToObjectCost(distance_to_object=D), with the default weight, which adds the cost of
add_distance_to_object_cost to free fingers. With --allow-table-sliding, the box's states include
flat on a face and sliding along ±x or ±y in every case, and with
--allow-table-sliding-while-turning, flat on a face and sliding while turning about z. With
--faces-in-object-states, the box's states are only those whose faces and overhang face are among
the given faces. With --finger-contact-faces, the fingers touch only the given faces. --finger-object-friction-coeff sets the fingers' friction
coefficient on the box.
"""

import argparse
import dataclasses
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from cases import INITIAL_POSE, PROBLEM
from plan_with_graph import (
    KNOT_POINT_LAYOUT,
    NUM_KNOT_POINTS_PER_SEGMENT,
    GraphCase,
    _sequence_names,
    graph_cases,
    make_case_problem_values,
    make_problem_values_for_run,
    write_run_details,
)
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState, drop_repeated_knot_points
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.spatial.spatial_manipulation import (
    DistanceToObjectCost,
    ObjectState,
    SpatialManipulationProblem,
    contact_faces,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.planning.spatial.spatial_manipulation_time_expanded import (
    ObjectStatesThenFingersResult,
    plan_object_states,
    plan_object_states_then_fingers,
)

NUM_SAMPLED_PATHS = 10
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/spatial_manipulation/plan_object_states_first")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-fingers", action="store_true")
    parser.add_argument("--threads", type=int, default=4, help="MOSEK threads.")
    parser.add_argument(
        "--rounding-processes",
        type=int,
        default=4,
        help="Worker processes that round the finger sequences, each with --threads MOSEK threads.",
    )
    parser.add_argument(
        "--seconds-after-first-plan", type=float, default=0.0, help="Seconds to keep searching after the first rounded plan."
    )
    parser.add_argument("--max-seconds", type=float, default=1200.0, help="Seconds to stop at.")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--only-check", action="store_true")
    parser.add_argument(
        "--distance-to-object",
        type=float,
        default=None,
        help="The distance_to_object of the problem's DistanceToObjectCost. Without it, free fingers "
        "have no distance-to-object cost.",
    )
    parser.add_argument("--allow-table-sliding", action="store_true")
    parser.add_argument("--allow-table-sliding-while-turning", action="store_true")
    parser.add_argument("--faces-in-object-states", type=int, nargs="+", default=None)
    parser.add_argument("--finger-contact-faces", type=int, nargs="+", default=None)
    parser.add_argument(
        "--finger-object-friction-coeff",
        type=float,
        default=PROBLEM.finger_object_friction_coeff,
        help=f"The fingers' friction coefficient on the box. Default: {PROBLEM.finger_object_friction_coeff}.",
    )
    parser.add_argument("cases", nargs="*")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    num_fingers = 2 if arguments.two_fingers else 1
    known = {case.name: case for case in graph_cases(num_fingers)}
    cases = list(known.values())
    if arguments.cases:
        cases = []
        for argument in arguments.cases:
            name, _, num_segments = argument.partition("=")
            cases.append(known[name]._replace(num_segments=int(num_segments)) if num_segments else known[name])
    base_problem = _apply_flags(PROBLEM, num_fingers, arguments)
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    write_run_details(
        output_dir,
        base_problem,
        {
            "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
            "num_sampled_paths": NUM_SAMPLED_PATHS,
            "arguments": {
                key: str(value) if isinstance(value, Path) else value for key, value in vars(arguments).items()
            },
        },
    )
    results, drawn = [], []
    for case in cases:
        problem = _apply_flags(case.problem, num_fingers, arguments)
        numbers: dict = {
            "name": case.name,
            "num_segments": case.num_segments,
            "num_threads": arguments.threads,
            **make_case_problem_values(problem),
            "faces_in_object_states": arguments.faces_in_object_states,
            "finger_contact_faces": arguments.finger_contact_faces,
        }
        if arguments.reference_run is not None:
            numbers["check"] = _check_bound(problem, case, arguments.reference_run, arguments.threads)
        if not arguments.only_check:
            plan_numbers, page_case = _plan_case(problem, case, arguments)
            numbers |= plan_numbers
            if page_case is not None:
                drawn.append(page_case)
        results.append(numbers)
        (output_dir / "results.json").write_text(json.dumps(results, indent=1))
        run = {
            "problem": make_problem_values_for_run(base_problem),
            "knot_point_layout": KNOT_POINT_LAYOUT,
            "cases": drawn,
        }
        (output_dir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def _apply_flags(
    problem: SpatialManipulationProblem, num_fingers: int, arguments: argparse.Namespace
) -> SpatialManipulationProblem:
    """Returns problem with num_fingers fingers and with distance_to_object_cost,
    finger_object_friction_coeff, finger_contact_faces and faces_in_object_states set by the
    flags. Table sliding and sliding while turning are allowed if problem or the flags allow
    them."""
    return dataclasses.replace(
        problem,
        num_fingers=num_fingers,
        distance_to_object_cost=(
            None
            if arguments.distance_to_object is None
            else DistanceToObjectCost(distance_to_object=arguments.distance_to_object)
        ),
        allow_table_sliding=problem.allow_table_sliding or arguments.allow_table_sliding,
        allow_table_sliding_while_turning=(
            problem.allow_table_sliding_while_turning or arguments.allow_table_sliding_while_turning
        ),
        finger_object_friction_coeff=arguments.finger_object_friction_coeff,
        finger_contact_faces=None if arguments.finger_contact_faces is None else tuple(arguments.finger_contact_faces),
        faces_in_object_states=(
            None if arguments.faces_in_object_states is None else tuple(arguments.faces_in_object_states)
        ),
    )


def _states_from_sequence(sequence: str) -> tuple[list[ObjectState], list[tuple[FingerState, ...]]]:
    """Returns the box and finger states of a sequence written by _sequence_names, such as
    "flat_5/free_4, pivot_0_5/contact_4"."""
    segments = [segment.split("/") for segment in sequence.split(", ")]
    object_states = [ObjectState.from_name(names[0]) for names in segments]
    finger_states = [tuple(FingerState.from_name(name) for name in names[1:]) for names in segments]
    return object_states, finger_states


def _check_bound(
    problem: SpatialManipulationProblem, case: GraphCase, reference_run: Path, num_threads: int
) -> list[dict]:
    """Checks the box graph's bound against the sequences that rounded in the reference run.

    A sequence whose contact faces the problem does not allow, as
    SpatialManipulationProblem.allows_contact_faces says, is skipped. Each other sequence is
    rounded again under the problem, which may differ from the reference run's, such as in
    contact_margin_from_face_ends, and the box graph restricted to its box states gives L. L ≤ U
    must hold for every sequence that rounds again.
    """
    reference = {c["name"]: c for c in json.loads((reference_run / "graph_results.json").read_text())}
    if case.name not in reference or reference[case.name]["num_segments"] != case.num_segments:
        print(f"  check: no run of {case.name} with {case.num_segments} segments in {reference_run}")
        return []
    reference_case = reference[case.name]
    rounded = [(c["sequence"], c["snopt_cost"]) for c in reference_case["graph"]["candidates"] if c["snopt_success"]]
    rounded += [(reference_case["hand_picked"]["sequence"], reference_case["hand_picked"]["snopt_cost"])]
    rounded = [pair for pair in dict.fromkeys(rounded) if len(pair[0].split(", ")) == case.num_segments]
    checks = []
    for sequence, reference_U in rounded:
        object_states, finger_states = _states_from_sequence(sequence)
        check: dict = {"sequence": sequence, "reference_U": reference_U}
        if not all(problem.allows_contact_faces(contact_faces(fingers)) for fingers in finger_states):
            check["allowed"] = False
            print(f"  check {sequence}: contact faces not allowed", flush=True)
            checks.append(check)
            continue
        arguments = (
            problem,
            object_states,
            finger_states,
            NUM_KNOT_POINTS_PER_SEGMENT,
            INITIAL_POSE,
            case.initial_finger_positions,
            case.target_pose,
        )
        restriction, _, _ = solve_state_sequence_restriction(
            *arguments, RelaxationMethod.EQUALITY_COORDINATES, num_threads
        )
        rounded_again = solve_state_sequence_with_snopt(*arguments, restriction.knot_points)
        result = plan_object_states(
            problem,
            case.num_segments,
            NUM_KNOT_POINTS_PER_SEGMENT,
            INITIAL_POSE,
            case.initial_finger_positions,
            case.target_pose,
            case.include_corner_states,
            num_threads,
            object_state_sequence=object_states,
        )
        U = rounded_again.cost if rounded_again.success else None
        print(
            f"  check {sequence}: L={result.relaxed_cost:.6g} ({result.relaxed_success}) U={U} "
            f"(reference U={reference_U:.6g}) L<=U {None if U is None else result.relaxed_cost <= U + 1e-6}",
            flush=True,
        )
        check |= {"allowed": True, "L": result.relaxed_cost, "success": result.relaxed_success, "U": U}
        checks.append(check)
    return checks


def _timing(result: ObjectStatesThenFingersResult, num_rounding_processes: int) -> dict:
    """Returns the solves' MOSEK times and the rounding steps of the search, without build times.

    A fine solve is plan's relaxation with the box's states fixed. A rounding step is one finger
    sequence's restriction and SNOPT solve. The rounding wall time sums, over the fine solves, the
    time from the end of the relaxation's solve until the last rounding step finishes.
    """
    finger_plans = [t.finger_plan for t in result.tried if t.finger_plan is not None]
    steps = [
        {
            "sequence": _sequence_names(c.object_states, c.finger_states),
            "restriction_mosek_time": c.restriction.mosek_time,
            "restriction_success": c.restriction.success,
            "snopt_wall_time": c.rounded.wall_time,
            "snopt_success": c.rounded.success,
            "snopt_cost": c.rounded.cost if c.rounded.success else None,
        }
        for finger_plan in finger_plans
        for c in finger_plan.candidates
    ]
    timing = {
        "num_coarse_solves": result.num_coarse_solves,
        "coarse_mosek_time": result.coarse_mosek_time,
        "num_fine_solves": len(finger_plans),
        "fine_relaxation_mosek_time": sum(finger_plan.relaxed_mosek_time for finger_plan in finger_plans),
        "num_rounding_steps": len(steps),
        "rounding_steps": steps,
        "rounding_wall_time": sum(finger_plan.rounding_wall_time for finger_plan in finger_plans),
        "num_rounding_processes": num_rounding_processes,
    }
    restriction_times = [step["restriction_mosek_time"] for step in steps]
    snopt_times = [step["snopt_wall_time"] for step in steps]
    print(
        f"  timing: coarse {timing['num_coarse_solves']} solves {timing['coarse_mosek_time']:.2f}s | "
        f"fine {timing['num_fine_solves']} solves {timing['fine_relaxation_mosek_time']:.2f}s | "
        f"rounding steps {len(steps)}, restriction MOSEK mean/median {_mean_and_median(restriction_times)}, "
        f"SNOPT mean/median {_mean_and_median(snopt_times)}, rounding wall "
        f"{timing['rounding_wall_time']:.2f}s with {num_rounding_processes} processes",
        flush=True,
    )
    return timing


def _mean_and_median(times: list[float]) -> str:
    """Returns "mean/median" of times in seconds, or "none" if times is empty."""
    return f"{np.mean(times):.2f}/{np.median(times):.2f}s" if times else "none"


def _plan_case(
    problem: SpatialManipulationProblem, case: GraphCase, arguments: argparse.Namespace
) -> tuple[dict, dict | None]:
    """Plans one case with plan_object_states_then_fingers, and returns the numbers and the best
    rounded plan in the format of plan_with_graph.py, or None if no plan rounded."""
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
        NUM_SAMPLED_PATHS,
        arguments.threads,
        arguments.rounding_processes,
        arguments.seconds_after_first_plan,
        arguments.max_seconds,
    )
    total_wall_time = time.time() - start
    root = result.root
    L, U = root.relaxed_cost, result.best_cost
    gap = (U - L) / U if result.best is not None else None
    print(
        f"  U={U:.6g} L={L:.6g} gap={gap if gap is None else f'{100 * gap:.1f}%'} "
        f"coarse mosek={result.coarse_mosek_time:.1f}s ({result.num_coarse_solves} solves) "
        f"fine mosek={result.fine_mosek_time:.1f}s coarse wall={result.coarse_wall_time:.1f}s "
        f"fine wall={result.fine_wall_time:.1f}s total={total_wall_time:.1f}s stop={result.stop_reason} "
        f"box graph vertices={root.num_vertices} edges={root.num_edges} sets={root.num_sets}",
        flush=True,
    )
    tried = [
        {
            "object_states": _sequence_names(t.object_states, [()] * len(t.object_states)),
            "box_graph_cost": t.object_graph_cost,
            "fine_cost": None if t.finger_plan is None else t.finger_plan.relaxed_cost,
            "fine_relaxation_mosek_time": None if t.finger_plan is None else t.finger_plan.relaxed_mosek_time,
            "fine_build_wall_time": None if t.finger_plan is None else t.finger_plan.graph_build_wall_time,
            "rounded_cost": t.rounded_cost if np.isfinite(t.rounded_cost) else None,
        }
        for t in result.tried
    ]
    numbers = {
        "box_graph": {
            "cost": L,
            "success": root.relaxed_success,
            "mosek_reported_solve_time": root.relaxed_mosek_time,
            "build_wall_time": root.graph_build_wall_time,
            "num_vertices": root.num_vertices,
            "num_edges": root.num_edges,
            "num_sets": root.num_sets,
        },
        "U": U if result.best is not None else None,
        "gap": gap,
        "stop_reason": result.stop_reason,
        "num_coarse_solves": result.num_coarse_solves,
        "coarse_mosek_time": result.coarse_mosek_time,
        "fine_mosek_time": result.fine_mosek_time,
        "coarse_wall_time": result.coarse_wall_time,
        "fine_wall_time": result.fine_wall_time,
        "total_wall_time": total_wall_time,
        "tried": tried,
        "timing": _timing(result, arguments.rounding_processes),
    }
    best = result.best
    if best is None:
        return numbers, None
    numbers["best_sequence"] = _sequence_names(best.object_states, best.finger_states)
    finger_plan = next(
        t.finger_plan
        for t in result.tried
        if t.finger_plan is not None and any(c is best for c in t.finger_plan.candidates)
    )
    page_case = {
        "name": case.name,
        "description": f"{case.description} Planned with the box graph first: "
        f"{_sequence_names(best.object_states, best.finger_states)}. Box graph bound L = {L:.4g}. "
        "Relaxed: first moments of the relaxation with the box's states fixed, on the candidate's vertices.",
        "object_states": [state.name() for state in best.object_states],
        "finger_states": [[finger.name() for finger in fingers] for fingers in best.finger_states],
        "initial_pose": INITIAL_POSE.tolist(),
        "initial_finger_positions": case.initial_finger_positions.tolist(),
        "target_pose": case.target_pose.tolist(),
        **make_case_problem_values(problem),
        "relaxation": {
            "success": finger_plan.relaxed_success,
            "cost": finger_plan.relaxed_cost,
            "mosek_reported_solve_time": finger_plan.relaxed_mosek_time,
            "knot_points": [z.tolist() for z in drop_repeated_knot_points(best.relaxed_knot_points, n)],
        },
        "rounding": {
            "success": best.rounded.success,
            "cost": best.rounded.cost,
            "rounding_wall_time": best.rounded.wall_time,
            "solver": best.rounded.solver,
            "solver_runs": [run._asdict() for run in best.rounded.solver_runs],
            "knot_points": [z.tolist() for z in drop_repeated_knot_points(best.rounded.knot_points, n)],
        },
    }
    return numbers, page_case


if __name__ == "__main__":
    main()
