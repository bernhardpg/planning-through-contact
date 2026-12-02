"""Solves the graph relaxation of a pivot_two_fingers variant as plan_cases_with_graph does, then
again with the object's flow confined to one sequence of object states (the fingers' graphs stay
free). Exploratory and unreviewed.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/slide_gap_object_sequences.py <variant index>
"""
import sys
import time

import numpy as np
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions

from cases import _flat, _pivot
from planning_through_contact.planning.planar import vertical_plane_manipulation_time_expanded as te
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from slide_gap_sequences import load_variants

N = 3
THREADS = 2
OBJECT_SEQUENCES = {
    4: {
        "pivot only": [_flat(3), _pivot(0), _pivot(0), _pivot(0), _pivot(0)],
        "slide in segment 1": [_flat(3), _flat(3, 1), _pivot(0), _pivot(0), _pivot(0)],
        "slide in segment 4": [_flat(3), _pivot(0), _pivot(0), _pivot(0), _flat(0, 1)],
        "slide in segments 1 and 4": [_flat(3), _flat(3, 1), _pivot(0), _pivot(0), _flat(0, 1)],
    },
    7: {
        "pivot only": [_flat(3), _pivot(3), _pivot(3), _pivot(3), _pivot(3)],
        "slide in segment 1": [_flat(3), _flat(3, -1), _pivot(3), _pivot(3), _pivot(3)],
        "slide in segment 4": [_flat(3), _pivot(3), _pivot(3), _pivot(3), _flat(2, -1)],
        "slide in segments 1 and 4": [_flat(3), _flat(3, -1), _pivot(3), _pivot(3), _flat(2, -1)],
    },
}


def main() -> None:
    index = int(sys.argv[1])
    case = load_variants()[index]
    start = time.time()
    prog = MathematicalProgram()
    object_edges, finger_graphs, pairs = te._add_graphs(
        prog, case.problem, len(case.object_states), N, te._pose_values(case.initial_pose),
        case.initial_finger_positions, te._pose_values(case.target_pose), True,
        RelaxationMethod.EQUALITY_COORDINATES, True, True, False, THREADS,
    )
    te._add_force_and_torque_coupling(prog, object_edges, finger_graphs, len(case.object_states), N)
    phis = [e.phi for e in object_edges]
    box = prog.AddBoundingBoxConstraint(np.zeros(len(phis)), np.ones(len(phis)), np.array(phis))
    print(f"variant {index} build {time.time() - start:.1f}s", flush=True)
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", THREADS)
    sequences = {"graph": None} | OBJECT_SEQUENCES[index]
    for label, sequence in sequences.items():
        upper = np.ones(len(phis))
        if sequence is not None:
            for i, e in enumerate(object_edges):
                if (e.v is not None and e.v.state != sequence[e.v.segment]) or (
                    e.u is not None and e.u.state != sequence[e.u.segment]
                ):
                    upper[i] = 0.0
        box.evaluator().set_bounds(np.zeros(len(phis)), upper)
        result = MosekSolver().Solve(prog, solver_options=options)
        print(
            f"variant {index} {label:28s} L={result.get_optimal_cost():9.4f} "
            f"{str(result.get_solution_result()):26s} mosek={result.get_solver_details().optimizer_time:6.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
