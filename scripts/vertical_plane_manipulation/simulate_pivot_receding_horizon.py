"""Simulates the two-finger pivot in Drake, open loop and with the receding-horizon controller, under
disturbances.

The state sequence is the one the graph planner picks for pivot_two_fingers. The plan solves the
restriction of that sequence and rounds it with SNOPT, on the case's problem with every friction
coefficient multiplied by PLANNING_FRICTION_FRACTION and each finger contact kept at least
CONTACT_POSITION_MARGIN from the ends of its face. The simulation has the case's friction.

For every disturbance, the open-loop run plays the rounded plan, and the receding-horizon runs
re-solve the restriction from the simulated state every CONTROL_PERIOD seconds, one on the fixed
sequence and one that changes the sequence with the fallbacks of FALLBACK. The simulation stays
paused while the controller solves. Every run lasts the plan's duration plus MAX_EXTRA_SEGMENTS
segments, the most the fallbacks can add, plus SETTLE_DURATION seconds, and holds its last command
once its plan ends. A run succeeds when the final pose is within
POSITION_TOLERANCE and ANGLE_TOLERANCE of the target. The script prints a table, and writes
run.json, a GIF per disturbance with both runs, and Meshcat recordings as HTML of the runs with
the disturbance ANIMATED_DISTURBANCE.

OTHER_GRAPH_SEQUENCES are the other sequences the graph planner rounded for pivot_two_fingers.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \\
        scripts/vertical_plane_manipulation/simulate_pivot_receding_horizon.py [disturbance ...]
"""

import dataclasses
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydrake.geometry import Meshcat

from cases import _contact, _flat, _free, _pivot, all_cases
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    RelaxationMethod,
    VerticalPlaneProblem,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from planning_through_contact.simulation.controllers.vertical_plane_receding_horizon import (
    FallbackConfig,
    KnotPointFingerCommand,
    RecedingHorizonController,
    StateSequence,
    timed_segments_of_plan,
)
from planning_through_contact.simulation.vertical_plane_manipulation import (
    Disturbance,
    SimulationLog,
    SimulationParameters,
    SimulationState,
    VerticalPlaneSimulation,
    run_controller,
)
from planning_through_contact.visualize.vertical_plane_manipulation import animate_simulation_logs

CASE_NAME = "pivot_two_fingers"
OBJECT_STATES = [_flat(3), _pivot(0), _pivot(0), _pivot(0), _pivot(0)]
FINGER_STATES = [
    (_free(2), _free(1)),
    (_contact(2), _contact(1)),
    (_contact(2), _free(1)),
    (_contact(2), _free(1)),
    (_contact(2), _contact(1)),
]
OTHER_GRAPH_SEQUENCES = (
    StateSequence(
        OBJECT_STATES,
        [
            (_free(2), _free(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _free(1)),
            (_contact(2), _free(1)),
            (_free(2), _contact(1)),
        ],
    ),
)
NUM_KNOT_POINTS_PER_SEGMENT = 3
RELAXATION_METHOD = RelaxationMethod.EQUALITY_COORDINATES
NUM_MOSEK_THREADS = 2
PLANNING_FRICTION_FRACTION = 0.8
CONTACT_POSITION_MARGIN = 0.01
SEGMENT_DURATION = 1.0
SETTLE_DURATION = 1.0
CONTROL_PERIOD = 0.2
TARGET_POSE_WEIGHT = 1e4
MAX_EXTRA_SEGMENTS = 4
FALLBACK = FallbackConfig(
    target_error_tolerance=1e-2,
    nearby_time_budget=1.0,
    projection_tolerance=5e-3,
    other_sequences=OTHER_GRAPH_SEQUENCES,
    max_extra_segments=MAX_EXTRA_SEGMENTS,
    num_sampled_paths=2,
    local_graph_num_transitions=2,
)
CONTROLLERS = ("open loop", "receding horizon", "receding horizon with fallback")
POSITION_TOLERANCE = 0.01
ANGLE_TOLERANCE = np.radians(5.0)
SIMULATION_PARAMETERS = SimulationParameters(
    time_step=1e-3,
    finger_position_gain=500.0,
    finger_velocity_gain=10.0,
    finger_mass=0.05,
    object_depth=0.1,
    hydroelastic_modulus=1e6,
    hunt_crossley_dissipation=1.0,
)
DISTURBANCES = {
    "none": Disturbance(),
    "push before contact": Disturbance(
        push_force=np.array([1.2, 0.0]), push_start_time=0.5, push_duration=0.05
    ),
    "push during pivot": Disturbance(
        push_force=np.array([-4.0, 0.0]), push_start_time=2.5, push_duration=0.05
    ),
    "friction -30%": Disturbance(friction_scale=0.7),
    "friction +30%": Disturbance(friction_scale=1.3),
    "mass -30%": Disturbance(mass_scale=0.7),
    "mass +30%": Disturbance(mass_scale=1.3),
    "finger offset": Disturbance(finger_position_offset=np.array([0.0, -0.005])),
}
ANIMATED_DISTURBANCE = "push before contact"
GIF_FRAME_PERIOD = 0.1
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation_receding_horizon")


@dataclasses.dataclass(frozen=True)
class ProblemWithContactMargin(VerticalPlaneProblem):
    """A VerticalPlaneProblem whose faces, as returned by face, are shortened by contact_margin at
    both ends, so that a finger in contact stays at least contact_margin from the face's ends.

    TODO: Make the margin a field of VerticalPlaneProblem used by the finger contact constraints, if
    the margin is kept.
    """

    contact_margin: float = 0.0

    def face(
        self, i: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        start, end, normal = super().face(i)
        tangent = (end - start) / np.linalg.norm(end - start)
        return start + self.contact_margin * tangent, end - self.contact_margin * tangent, normal


def main() -> None:
    names = sys.argv[1:] or list(DISTURBANCES)
    unknown = [name for name in names if name not in DISTURBANCES]
    if unknown:
        raise ValueError(f"Unknown disturbances {unknown}. Known disturbances: {list(DISTURBANCES)}.")
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    case = next(case for case in all_cases() if case.name == CASE_NAME)
    planning_problem = ProblemWithContactMargin(
        **{
            **dataclasses.asdict(case.problem),
            "table_friction_coeff": PLANNING_FRICTION_FRACTION * case.problem.table_friction_coeff,
            "finger_object_friction_coeff": PLANNING_FRICTION_FRACTION
            * case.problem.finger_object_friction_coeff,
        },
        contact_margin=CONTACT_POSITION_MARGIN,
    )
    initial_pose = _pose_values(case.initial_pose)
    target_pose = _pose_values(case.target_pose)
    plan = _solve_plan(planning_problem, initial_pose, case.initial_finger_positions, target_pose)
    open_loop_command = KnotPointFingerCommand(
        timed_segments_of_plan(plan, NUM_KNOT_POINTS_PER_SEGMENT, SEGMENT_DURATION),
        case.problem.num_fingers,
    )
    meshcat = Meshcat()
    results = []
    for name in names:
        runs = {}
        for controller_name in CONTROLLERS:
            animate = name == ANIMATED_DISTURBANCE
            run, log, simulation = _simulate(
                case.problem,
                planning_problem,
                DISTURBANCES[name],
                controller_name,
                open_loop_command,
                np.array([case.initial_pose.x, case.initial_pose.y, case.initial_pose.theta]),
                target_pose,
                meshcat if animate else None,
            )
            if animate:
                simulation.publish_recording()
                html_path = output_dir / f"{_file_name(name)}_{_file_name(controller_name)}.html"
                html_path.write_text(meshcat.StaticHtml())
            runs[controller_name] = (run, log)
            results.append({"disturbance": name, "controller": controller_name, **run})
            _print_run(name, controller_name, run)
        animate_simulation_logs(
            case.problem,
            case.target_pose,
            [(f"{c}, disturbance: {name}", log) for c, (_, log) in runs.items()],
            GIF_FRAME_PERIOD,
            output_dir / f"{_file_name(name)}.gif",
        )
    _print_table(results)
    (output_dir / "run.json").write_text(
        json.dumps(
            {
                "commit": _git(["rev-parse", "HEAD"]),
                "uncommitted_patch": _git(["diff", "HEAD"]),
                "untracked_files": _git(["ls-files", "--others", "--exclude-standard"]),
                "config": _config(),
                "plan_knot_points": [z.tolist() for z in plan],
                "results": results,
            },
            indent=1,
        )
    )
    print(f"Wrote {output_dir}")


def _solve_plan(
    problem: VerticalPlaneProblem,
    initial_pose: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
) -> list[npt.NDArray[np.float64]]:
    """Returns the knot points of the restriction rounded by SNOPT, one per segment and knot point."""
    restriction = solve_state_sequence_restriction(
        problem,
        OBJECT_STATES,
        FINGER_STATES,
        NUM_KNOT_POINTS_PER_SEGMENT,
        initial_pose,
        initial_finger_positions,
        target_pose,
        RELAXATION_METHOD,
        NUM_MOSEK_THREADS,
    )
    rounded = solve_state_sequence_with_snopt(
        problem,
        OBJECT_STATES,
        FINGER_STATES,
        NUM_KNOT_POINTS_PER_SEGMENT,
        initial_pose,
        initial_finger_positions,
        target_pose,
        restriction.knot_points,
    )
    print(
        f"Plan: restriction success={restriction.success} L={restriction.cost:.4g}, SNOPT "
        f"success={rounded.success} U={rounded.cost:.4g}",
        flush=True,
    )
    if not rounded.success:
        raise RuntimeError("SNOPT did not round the restriction, so there is no plan to simulate.")
    return rounded.knot_points


def _simulate(
    problem: VerticalPlaneProblem,
    planning_problem: VerticalPlaneProblem,
    disturbance: Disturbance,
    controller_name: str,
    open_loop_command: KnotPointFingerCommand,
    initial_pose: npt.NDArray[np.float64],
    target_pose: npt.NDArray[np.float64],
    meshcat: Meshcat | None,
) -> tuple[dict, SimulationLog, VerticalPlaneSimulation]:
    """Runs one simulation and returns its results, its log and the simulation. initial_pose is
    (x, z, θ), and target_pose is (x, z, cos θ, sin θ).

    The receding-horizon run starts from the open-loop command, which it keeps until its first
    feasible solve.
    """
    duration = (len(OBJECT_STATES) + MAX_EXTRA_SEGMENTS) * SEGMENT_DURATION + SETTLE_DURATION
    initial_finger_positions, _, _ = open_loop_command.evaluate(0.0)
    simulation = VerticalPlaneSimulation(
        problem,
        SIMULATION_PARAMETERS,
        disturbance,
        initial_pose,
        initial_finger_positions,
        meshcat,
    )
    receding_horizon = None
    if controller_name == "open loop":

        def controller(state: SimulationState) -> KnotPointFingerCommand | None:
            return open_loop_command if state.time == 0.0 else None

        run_controller(simulation, controller, duration, duration)
    else:
        receding_horizon = RecedingHorizonController(
            planning_problem,
            StateSequence(OBJECT_STATES, FINGER_STATES),
            NUM_KNOT_POINTS_PER_SEGMENT,
            SEGMENT_DURATION,
            target_pose,
            RELAXATION_METHOD,
            NUM_MOSEK_THREADS,
            TARGET_POSE_WEIGHT,
            fallback=FALLBACK if controller_name == "receding horizon with fallback" else None,
        )

        def controller(state: SimulationState) -> KnotPointFingerCommand | None:
            if state.time == 0.0:
                simulation.set_finger_command(open_loop_command)
            return receding_horizon(state)

        run_controller(simulation, controller, CONTROL_PERIOD, duration)
    final_pose = simulation.state().object_pose
    position_error = float(np.linalg.norm(final_pose[:2] - target_pose[:2]))
    angle_error = float(abs(_wrap_angle(final_pose[2] - np.arctan2(target_pose[3], target_pose[2]))))
    run = {
        "success": bool(position_error <= POSITION_TOLERANCE and angle_error <= ANGLE_TOLERANCE),
        "final_pose": final_pose.tolist(),
        "position_error": position_error,
        "angle_error_deg": float(np.degrees(angle_error)),
    }
    if receding_horizon is not None:
        run["steps"] = [step._asdict() for step in receding_horizon.steps]
        run["fallbacks"] = [
            {**record._asdict(), "kind": record.kind.value} for record in receding_horizon.fallbacks
        ]
    return run, simulation.log(), simulation


def _print_run(name: str, controller_name: str, run: dict) -> None:
    line = (
        f"{name}, {controller_name}: success={run['success']} position error "
        f"{1000 * run['position_error']:.1f} mm, angle error {run['angle_error_deg']:.1f} deg"
    )
    if "steps" in run:
        line += f", {_step_summary(run['steps'])}"
    print(line, flush=True)
    for record in run.get("fallbacks", []):
        print(f"  {_fallback_summary(record)}", flush=True)


def _print_table(results: list[dict]) -> None:
    print(
        "\n| disturbance | controller | success | position error (mm) | angle error (deg) | "
        "receding-horizon steps |"
    )
    print("|---|---|---|---|---|---|")
    for result in results:
        steps = result.get("steps")
        print(
            f"| {result['disturbance']} | {result['controller']} | {'yes' if result['success'] else 'no'} "
            f"| {1000 * result['position_error']:.1f} | {result['angle_error_deg']:.1f} "
            f"| {'n/a' if steps is None else _step_summary(steps)} |"
        )


def _step_summary(steps: list[dict]) -> str:
    """Returns the number of steps, of MOSEK successes and of used solutions, and the median and
    largest build and solve wall times."""
    build = 1000 * np.array([step["build_wall_time"] for step in steps])
    solve = 1000 * np.array([step["solve_wall_time"] for step in steps])
    return (
        f"MOSEK success {sum(step['success'] for step in steps)} of {len(steps)}, used "
        f"{sum(step['used'] for step in steps)}, build median {np.median(build):.0f} ms (max "
        f"{build.max():.0f}), solve median {np.median(solve):.0f} ms (max {solve.max():.0f})"
    )


def _fallback_summary(record: dict) -> str:
    line = (
        f"t={record['time']:.1f} s, segment {record['segment']}: {record['kind']}, tried "
        f"{record['num_tried']}, used {record['num_used']}, {record['wall_time']:.2f} s"
    )
    if record["graph_wall_time"] is not None:
        line += (
            f" (graph build {record['graph_build_wall_time']:.1f} s, MOSEK "
            f"{record['graph_mosek_time']:.2f} s, success {record['graph_success']}, with rounding "
            f"{record['graph_wall_time']:.1f} s)"
        )
    if record["chosen"] is None:
        return line + ", kept the sequence"
    return (
        line + f", switched ({record['chosen_change']}), target error "
        f"{record['chosen_target_error']:.2g}: {record['chosen']}"
    )


def _config() -> dict:
    return {
        "case": CASE_NAME,
        "object_states": [state.name() for state in OBJECT_STATES],
        "finger_states": [[state.name() for state in fingers] for fingers in FINGER_STATES],
        "num_knot_points_per_segment": NUM_KNOT_POINTS_PER_SEGMENT,
        "relaxation_method": RELAXATION_METHOD.value,
        "num_mosek_threads": NUM_MOSEK_THREADS,
        "planning_friction_fraction": PLANNING_FRICTION_FRACTION,
        "contact_position_margin": CONTACT_POSITION_MARGIN,
        "segment_duration": SEGMENT_DURATION,
        "settle_duration": SETTLE_DURATION,
        "control_period": CONTROL_PERIOD,
        "target_pose_weight": TARGET_POSE_WEIGHT,
        "fallback": {
            **{k: v for k, v in dataclasses.asdict(FALLBACK).items() if k != "other_sequences"},
            "other_sequences": [sequence.name() for sequence in OTHER_GRAPH_SEQUENCES],
        },
        "position_tolerance": POSITION_TOLERANCE,
        "angle_tolerance_deg": float(np.degrees(ANGLE_TOLERANCE)),
        "simulation_parameters": dataclasses.asdict(SIMULATION_PARAMETERS),
        "disturbances": {
            name: {key: np.asarray(value).tolist() for key, value in dataclasses.asdict(d).items()}
            for name, d in DISTURBANCES.items()
        },
    }


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def _file_name(name: str) -> str:
    return name.replace(" ", "_").replace("%", "pct").replace("+", "plus").replace("-", "minus")


def _pose_values(pose) -> npt.NDArray[np.float64]:
    """Returns (x, z, cos θ, sin θ) of a PlanarPose, with PlanarPose.y as the height z."""
    return np.array([pose.x, pose.y, np.cos(pose.theta), np.sin(pose.theta)])


def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


if __name__ == "__main__":
    main()
