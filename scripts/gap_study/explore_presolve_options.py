"""Tries MOSEK options on the gap study's relaxation of the pivot's graph sequence, where presolve
gives a wrong answer, and prints L, the status, the largest violation and MOSEK's time.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/explore_presolve_options.py
"""
from pydrake.solvers import CommonSolverOption, MosekSolver, SolverOptions

import study
from compare_presolve import _largest_violations
from relaxation_variants import RelaxationOptions, make_relaxation

TRIES = {
    "presolve on": {},
    "presolve off": {"MSK_IPAR_PRESOLVE_USE": 0},
    "presolve max passes 1": {"MSK_IPAR_PRESOLVE_MAX_NUM_PASS": 1},
    "presolve max reductions 0": {"MSK_IPAR_PRESOLVE_MAX_NUM_REDUCTIONS": 0},
    "eliminator max fill 0": {"MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_FILL": 0},
    "lindep new off": {"MSK_IPAR_PRESOLVE_LINDEP_NEW": 0},
    "presolve tol x 1e-12": {"MSK_DPAR_PRESOLVE_TOL_X": 1e-12},
    "presolve tol s 1e-12": {"MSK_DPAR_PRESOLVE_TOL_S": 1e-12},
    "presolve tol abs lindep 1e-12": {"MSK_DPAR_PRESOLVE_TOL_ABS_LINDEP": 1e-12},
    "presolve tol rel lindep 1e-15": {"MSK_DPAR_PRESOLVE_TOL_REL_LINDEP": 1e-15},
}


def main() -> None:
    program = study.build("graph")
    variable_groups, _ = study.groups(program, "pairs")
    relaxation, _ = make_relaxation(program.prog, variable_groups, "pivot", RelaxationOptions())
    for name, extra in TRIES.items():
        options = SolverOptions()
        options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 2)
        for key, value in extra.items():
            options.SetOption(MosekSolver.id(), key, value)
        if name == "presolve on":
            options.SetOption(
                CommonSolverOption.kPrintFileName,
                "SCRIPT_OUTPUTS/gap_study/compare_presolve/mosek_log_presolve_on.txt",
            )
        result = MosekSolver().Solve(relaxation, solver_options=options)
        v = _largest_violations(relaxation, result)
        print(
            f"{name:32s} L={result.get_optimal_cost():<10.5g} "
            f"{str(result.get_solution_result()).split('.')[-1]:20s} "
            f"violation={v['violation']:.1e} time={result.get_solver_details().optimizer_time:.3f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
