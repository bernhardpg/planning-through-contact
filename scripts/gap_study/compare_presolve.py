"""Solves the graph of plan() and the restriction to the hand-picked sequence of each case with
several MOSEK presolve settings, and records L, MOSEK's status and time, and the largest
violation of the program's constraints at MOSEK's primal solution.

The script replaces the name MosekSolver in the two planner modules with RecordingMosek. Its
Solve, called from plan() or solve_state_sequence_restriction(), solves the program once per
setting of SETTINGS and returns the result with presolve on. Every other call, such as the
feasibility checks while the graph is built, solves with the planner's options unchanged. plan()
runs without sampled sequences, so it solves the restriction to the sequence of largest pair
weight only, then SNOPT from it. For the one-finger pivot, the script also solves the relaxation
of the gap study (study.py) on the graph's sequence, where presolve first gave a wrong answer.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/gap_study/compare_presolve.py [case ...]
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from pydrake.solvers import MosekSolver, SolverOptions

import planning_through_contact.planning.planar.vertical_plane_manipulation as single_sequence
import planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded as graph
import study
from cases import all_cases
from plan_cases_with_graph import ALLOW_SLIDING, CASES_IN_GRAPH, NUM_KNOT_POINTS_PER_SEGMENT
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from relaxation_variants import RelaxationOptions, make_relaxation

NUM_MOSEK_THREADS = 2
SETTINGS = {
    "presolve on": {},
    "presolve off": {"MSK_IPAR_PRESOLVE_USE": 0},
    "lindep off": {"MSK_IPAR_PRESOLVE_LINDEP_USE": 0},
    "eliminator 0 tries": {"MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES": 0},
    "max reductions 0": {"MSK_IPAR_PRESOLVE_MAX_NUM_REDUCTIONS": 0},
}
SOLVES_TO_RECORD = {"plan", "solve_state_sequence_restriction"}
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/gap_study/compare_presolve")


class RecordingMosek:
    """Stands in for MosekSolver in the planner modules and records the solves of SOLVES_TO_RECORD."""

    id = staticmethod(MosekSolver.id)
    rows: list[dict] = []
    case_name = ""
    restriction_name = ""

    def Solve(self, prog, solver_options=None):
        caller = sys._getframe(1).f_code.co_name
        if caller not in SOLVES_TO_RECORD:
            return MosekSolver().Solve(prog, solver_options=solver_options)
        name = "graph" if caller == "plan" else RecordingMosek.restriction_name
        return solve_with_every_setting(prog, RecordingMosek.case_name, name)


def solve_with_every_setting(prog, case_name: str, solve_name: str):
    """Solves prog once per setting, records a row each, and returns the result with presolve on."""
    results = []
    for setting, extra in SETTINGS.items():
        options = SolverOptions()
        options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", NUM_MOSEK_THREADS)
        for name, value in extra.items():
            options.SetOption(MosekSolver.id(), name, value)
        result = MosekSolver().Solve(prog, solver_options=options)
        row = {
            "case": case_name,
            "solve": solve_name,
            "setting": setting,
            "L": float(result.get_optimal_cost()),
            "status": str(result.get_solution_result()).split(".")[-1],
            "mosek_solution_status": int(result.get_solver_details().solution_status),
            "mosek_time": float(result.get_solver_details().optimizer_time),
            **_largest_violations(prog, result),
        }
        RecordingMosek.rows.append(row)
        print(_format(row), flush=True)
        results.append(result)
    return results[0]


def _largest_violations(prog, result) -> dict:
    """Returns the largest absolute violation over all constraints, and the largest violation of a
    linear row a·x ≤ b, a·x = b or bound, divided by the row's largest coefficient ‖a‖∞."""
    x = result.GetSolution(prog.decision_variables())
    largest_absolute = 0.0
    largest_absolute_kind = ""
    for binding in prog.GetAllConstraints():
        evaluator = binding.evaluator()
        values = evaluator.Eval(x[prog.FindDecisionVariableIndices(binding.variables())])
        violation = np.max(
            np.maximum(
                np.maximum(evaluator.lower_bound() - values, values - evaluator.upper_bound()), 0
            ),
            initial=0.0,
        )
        if violation > largest_absolute:
            largest_absolute = float(violation)
            largest_absolute_kind = type(evaluator).__name__
    largest_relative = 0.0
    for binding in (
        list(prog.linear_constraints())
        + list(prog.linear_equality_constraints())
        + list(prog.bounding_box_constraints())
    ):
        evaluator = binding.evaluator()
        A = evaluator.get_sparse_A().tocsr()
        values = A @ x[prog.FindDecisionVariableIndices(binding.variables())]
        violation = np.maximum(
            np.maximum(evaluator.lower_bound() - values, values - evaluator.upper_bound()), 0
        )
        scale = np.maximum(abs(A).max(axis=1).toarray().ravel(), 1e-300)
        largest_relative = max(largest_relative, float(np.max(violation / scale, initial=0.0)))
    return {
        "violation": largest_absolute,
        "violation_kind": largest_absolute_kind,
        "relative_linear_row_violation": largest_relative,
    }


def _format(row: dict) -> str:
    return (
        f"{row['case']:20s} {row['solve']:28s} {row['setting']:31s} L={row['L']:<10.5g} "
        f"{row['status']:20s} violation={row['violation']:.1e} ({row['violation_kind']}) "
        f"relative linear={row['relative_linear_row_violation']:.1e} "
        f"time={row['mosek_time']:.2f}s"
    )


def main() -> None:
    graph.MosekSolver = RecordingMosek
    single_sequence.MosekSolver = RecordingMosek
    names = sys.argv[1:] or CASES_IN_GRAPH
    cases = [case for case in all_cases() if case.name in names]
    output_dir = OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    n = NUM_KNOT_POINTS_PER_SEGMENT
    for case in cases:
        RecordingMosek.case_name = case.name
        RecordingMosek.restriction_name = "restriction (hand-picked)"
        single_sequence.solve_state_sequence_restriction(
            case.problem,
            case.object_states,
            case.finger_states,
            n,
            graph._pose_values(case.initial_pose),
            case.initial_finger_positions,
            graph._pose_values(case.target_pose),
            RelaxationMethod.EQUALITY_COORDINATES,
            NUM_MOSEK_THREADS,
        )
        RecordingMosek.restriction_name = "restriction (largest weight)"
        graph.plan(
            case.problem,
            len(case.object_states),
            n,
            case.initial_pose,
            case.initial_finger_positions,
            case.target_pose,
            allow_sliding=ALLOW_SLIDING,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=case.problem.num_fingers >= 2,
            num_sampled_paths=0,
            num_mosek_threads=NUM_MOSEK_THREADS,
        )
        if case.name == "pivot_one_finger":
            program = study.build("graph")
            variable_groups, _ = study.groups(program, "pairs")
            relaxation, _ = make_relaxation(
                program.prog, variable_groups, "pivot", RelaxationOptions()
            )
            solve_with_every_setting(relaxation, case.name, "gap study relaxation (graph)")
        (output_dir / "rows.json").write_text(json.dumps(RecordingMosek.rows, indent=1))

if __name__ == "__main__":
    main()
