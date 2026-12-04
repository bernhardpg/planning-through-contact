"""Rounds the state sequences of saved graph runs again, with the arm rounding options off and on.

Each given folder is an output folder of plan_cases_with_graph.py with one case. Its run.json lists
every state sequence that the graph run rounded. The script rebuilds the case's problem from
cases.py, with the run's finger_displacement_in_world_frame, solves the restriction to every
sequence with NUM_MOSEK_THREADS Mosek threads, and runs SNOPT from the restriction's first moments
twice: with RoundingOptions(), options off, and with ARM_ROUNDING_OPTIONS of cases.py, options on.
It does not solve the graph again, so the graph's bound L is the saved one. L is a bound for the
program of the saved run's commit, which can differ from the program this script rounds, for
example in whether forces act at the plan's last knot point.

The best plan of a rounding is the one whose SNOPT solve succeeds at the lowest cost, or the first
sequence's if none succeeds. For each case, summary.json holds

- L and the saved run's lowest rounded cost
- the number of sequences, and how many arm tips over the restriction's knot points of every
  sequence are out of the arm's reach
- for options off and for options on: U, the problem's cost of the best plan without the costs of
  ARM_ROUNDING_OPTIONS, or None if its SNOPT solve fails, the number of sequences whose SNOPT solve
  succeeds, the index of the best sequence, SNOPT's wall time on the best sequence and in total,
  the largest turn of a joint between two consecutive knot points of the best plan, including the
  last knot point of a segment and the first of the next, and the largest distance in W that a
  finger free in a segment moves between two consecutive knot points of the segment

The script also writes one GIF per case, with the best plan of each rounding side by side, and
run_details.json with the commit, the uncommitted changes and the settings.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/round_saved_sequences.py <run folder> ...
"""

import argparse
import dataclasses
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import numpy.typing as npt
from PIL import Image

from cases import ARM_ROUNDING_OPTIONS, Case, all_cases
from planning_through_contact.planning.planar.multi_finger_pushing import (
    FingerState,
    drop_repeated_knot_points,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    NUM_ARM_ANGLE_VALUES,
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    RoundingOptions,
    RoundingSolution,
    all_object_states,
    arm_configurations_at_knot_points,
    point_in_world,
    pose_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.visualize.vertical_plane_manipulation import animate_trajectories

NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_MOSEK_THREADS = 1
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation/round_saved_sequences")


class Sequence(NamedTuple):
    """One state sequence of a saved run, its restriction, and SNOPT's solution without and with
    ARM_ROUNDING_OPTIONS."""

    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    restriction: RestrictionSolution
    options_off: RoundingSolution
    options_on: RoundingSolution


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rounds the state sequences of saved graph runs without and with the arm "
        "rounding options."
    )
    parser.add_argument("folders", nargs="+", type=Path, help="Output folders of graph runs.")
    arguments = parser.parse_args()
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    _write_run_details(output_dir)
    summary = {"cases": [_round_saved_run(folder, output_dir) for folder in arguments.folders]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Wrote {output_dir / 'summary.json'}")


def _write_run_details(output_dir: Path) -> None:
    """Writes run_details.json with the commit, the uncommitted changes and the settings."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    details = {
        "commit": git("rev-parse", "HEAD").strip(),
        "status": git("status", "--porcelain"),
        "patch": git("diff", "HEAD"),
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "num_mosek_threads": NUM_MOSEK_THREADS,
        "rounding_options": dataclasses.asdict(ARM_ROUNDING_OPTIONS),
    }
    (output_dir / "run_details.json").write_text(json.dumps(details, indent=1))


def _round_saved_run(folder: Path, output_dir: Path) -> dict:
    """Rounds every sequence of the run in folder without and with ARM_ROUNDING_OPTIONS, prints and
    saves the outcome, and returns its summary entry."""
    run = json.loads((folder / "run.json").read_text())
    (entry,) = run["cases"]
    case = _case_of_run(run, entry)
    if run["num_knot_points_per_segment"] != NUM_KNOT_POINTS_PER_SEGMENT:
        raise ValueError(
            f"{folder} has {run['num_knot_points_per_segment']} knot points per segment. Give runs "
            f"with {NUM_KNOT_POINTS_PER_SEGMENT}."
        )
    print(f"{case.name} from {folder}: {len(entry['graph']['candidates'])} sequences", flush=True)
    sequences = [
        _round_sequence(case, *_states_of_candidate(case, candidate))
        for candidate in entry["graph"]["candidates"]
    ]
    best_off = _best(sequences, lambda s: s.options_off)
    best_on = _best(sequences, lambda s: s.options_on)
    num_tips, num_out_of_reach = _count_tips_out_of_reach(case, sequences)
    result = {
        "name": case.name,
        "run_folder": str(folder),
        "finger_displacement_in_world_frame": case.problem.finger_displacement_in_world_frame,
        "L": entry["graph"]["cost"],
        "saved_U": min(
            (c["rounded_cost"] for c in entry["graph"]["candidates"] if c["rounded_success"]),
            default=None,
        ),
        "num_sequences": len(sequences),
        "num_tips": num_tips,
        "num_tips_out_of_reach": num_out_of_reach,
        "options_off": _rounding_summary(case, sequences, best_off, lambda s: s.options_off),
        "options_on": _rounding_summary(case, sequences, best_on, lambda s: s.options_on),
    }
    print(json.dumps(result, indent=1), flush=True)
    _save_gif(case, best_off, best_on, output_dir / f"{case.name}{_frame_suffix(case)}.gif")
    return result


def _case_of_run(run: dict, entry: dict) -> Case:
    """Returns the case of cases.py that the run planned, with the run's
    finger_displacement_in_world_frame.

    Raises ValueError if the case's arms differ from the run's."""
    name = entry["name"].removesuffix("_with_pairs")
    (case,) = [case for case in all_cases() if case.name == name]
    problem = dataclasses.replace(
        case.problem,
        finger_displacement_in_world_frame=run.get("finger_displacement_in_world_frame", False),
    )
    saved_arms = entry["problem"]["arms"]
    arms = [dataclasses.asdict(arm) for arm in problem.arms or ()]
    if json.loads(json.dumps(arms)) != saved_arms:
        raise ValueError(f"The arms of {name} in cases.py differ from those of the run.")
    return case._replace(problem=problem)


def _states_of_candidate(
    case: Case, candidate: dict
) -> tuple[list[ObjectState], list[tuple[FingerState, ...]]]:
    """Returns the object's and the fingers' states of a saved sequence, from their names."""
    object_states = {state.name(): state for state in all_object_states(case.problem, True)}
    return [object_states[name] for name in candidate["object_states"]], [
        tuple(_finger_state(name) for name in names) for names in candidate["finger_states"]
    ]


def _finger_state(name: str) -> FingerState:
    """Returns the finger state of FingerState.name(), such as contact_1 or free_2_beyond_edge."""
    contact, face, *beyond = name.split("_")
    return FingerState(int(face), contact == "contact", beyond_table_edge=bool(beyond))


def _round_sequence(
    case: Case, object_states: list[ObjectState], finger_states: list[tuple[FingerState, ...]]
) -> Sequence:
    """Solves the restriction to the states, then SNOPT without and with ARM_ROUNDING_OPTIONS."""
    arguments = (
        case.problem,
        object_states,
        finger_states,
        NUM_KNOT_POINTS_PER_SEGMENT,
        pose_values(case.initial_pose),
        case.initial_finger_positions,
        pose_values(case.target_pose),
    )
    restriction = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, NUM_MOSEK_THREADS
    )
    options_off = solve_state_sequence_with_snopt(
        *arguments, restriction.knot_points, rounding_options=RoundingOptions()
    )
    options_on = solve_state_sequence_with_snopt(
        *arguments, restriction.knot_points, rounding_options=ARM_ROUNDING_OPTIONS
    )
    return Sequence(object_states, finger_states, restriction, options_off, options_on)


def _best(sequences: list[Sequence], rounding: Callable[[Sequence], RoundingSolution]) -> Sequence:
    """Returns the sequence whose rounding succeeds at the lowest cost, or the first if none
    succeeds."""
    succeeded = [s for s in sequences if rounding(s).success]
    if not succeeded:
        return sequences[0]
    return min(succeeded, key=lambda s: rounding(s).cost)


def _rounding_summary(
    case: Case,
    sequences: list[Sequence],
    best: Sequence,
    rounding: Callable[[Sequence], RoundingSolution],
) -> dict:
    """Returns the summary.json entry of the rounding that rounding selects, whose best plan is
    best's."""
    solution = rounding(best)
    return {
        "U": solution.cost if solution.success else None,
        "success": solution.success,
        "num_sequences_rounded": sum(rounding(s).success for s in sequences),
        "best_sequence_index": sequences.index(best),
        "best_rounding_wall_time": solution.wall_time,
        "total_rounding_wall_time": sum(rounding(s).wall_time for s in sequences),
        "largest_joint_turn_degrees": _largest_joint_turn(case, solution.knot_points),
        "largest_free_finger_move": _largest_free_finger_move(case, best, solution.knot_points),
    }


def _arm_joint_angles(case: Case, knot_point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the rows (cos q, sin q) of q₁ and q₂ of every arm at a knot point. The arms'
    entries end the knot point, NUM_ARM_ANGLE_VALUES per arm, and each arm's end with these rows."""
    num_fingers = case.problem.num_fingers
    arms = knot_point[-NUM_ARM_ANGLE_VALUES * num_fingers :].reshape(num_fingers, -1)
    return arms[:, 4:].reshape(-1, 2)


def _largest_joint_turn(case: Case, knot_points: list[npt.NDArray[np.float64]]) -> float | None:
    """Returns the largest angle in degrees between a joint's angles at two consecutive knot
    points, over every joint of every arm, or None without arms."""
    if case.problem.arms is None:
        return None
    joints = [_arm_joint_angles(case, z) for z in knot_points]
    turns = [
        abs(np.arctan2(r[0] * r_next[1] - r[1] * r_next[0], r @ r_next))
        for rows, next_rows in zip(joints[:-1], joints[1:])
        for r, r_next in zip(rows, next_rows)
    ]
    return float(np.degrees(max(turns)))


def _largest_free_finger_move(
    case: Case, sequence: Sequence, knot_points: list[npt.NDArray[np.float64]]
) -> float | None:
    """Returns the largest ‖w′ − w‖ in metres over every finger free in a segment and every two
    consecutive knot points of the segment. Here w = p + R x is the finger's position in W, where
    (p, R) is the object's pose and x the finger's position in the object's frame. Returns None when
    no finger is free."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    moves = []
    for s, fingers in enumerate(sequence.finger_states):
        segment = knot_points[s * n : (s + 1) * n]
        for j, state in enumerate(fingers):
            if state.is_contact:
                continue
            positions_W = [point_in_world(z[:4], z[4 + 2 * j : 6 + 2 * j]) for z in segment]
            moves += [
                float(np.linalg.norm(w_next - w))
                for w, w_next in zip(positions_W[:-1], positions_W[1:])
            ]
    return max(moves, default=None)


def _count_tips_out_of_reach(case: Case, sequences: list[Sequence]) -> tuple[int, int]:
    """Returns the number of arm tips over the restriction's knot points of every sequence and every
    arm, and how many of them are out of the arm's reach."""
    if case.problem.arms is None:
        return 0, 0
    configurations = [
        arm
        for sequence in sequences
        for arm in arm_configurations_at_knot_points(case.problem, sequence.restriction.knot_points)
    ]
    return (
        sum(len(arm.is_out_of_reach) for arm in configurations),
        sum(int(arm.is_out_of_reach.sum()) for arm in configurations),
    )


def _frame_suffix(case: Case) -> str:
    """Returns the file name suffix that says the frame of the case's finger displacement cost."""
    return "_cost_in_W" if case.problem.finger_displacement_in_world_frame else "_cost_in_B"


def _save_gif(case: Case, best_off: Sequence, best_on: Sequence, path: Path) -> None:
    """Saves a GIF with the best plan with the options off on the left and on on the right, each
    drawn by animate_trajectories with the states of its sequence. Each half's title gives SNOPT's
    verdict and the problem's cost of the plan."""
    n = NUM_KNOT_POINTS_PER_SEGMENT
    with tempfile.TemporaryDirectory() as folder:
        halves = []
        for label, sequence, solution in [
            ("options off", best_off, best_off.options_off),
            ("options on", best_on, best_on.options_on),
        ]:
            status = "succeeded" if solution.success else "FAILED"
            title = f"{label}: SNOPT {status}, cost {solution.cost:.4g}"
            half = Path(folder) / f"{len(halves)}.gif"
            animate_trajectories(
                case.problem,
                case.target_pose,
                sequence.object_states,
                sequence.finger_states,
                [(title, drop_repeated_knot_points(solution.knot_points, n))],
                half,
            )
            halves.append(Image.open(half))
        frames = []
        for i in range(halves[0].n_frames):
            for half in halves:
                half.seek(i)
            left, right = (half.convert("RGB") for half in halves)
            size = (left.width + right.width, max(left.height, right.height))
            frame = Image.new("RGB", size, "white")
            frame.paste(left, (0, 0))
            frame.paste(right, (left.width, 0))
            frames.append(frame)
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=halves[0].info["duration"],
            loop=0,
        )


if __name__ == "__main__":
    main()
