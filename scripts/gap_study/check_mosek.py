"""Solves the baseline relaxation of the graph's sequence with MOSEK's log and tighter tolerances."""
import numpy as np
from pydrake.solvers import MosekSolver, SolverOptions, CommonSolverOption
from relaxation_variants import make_relaxation, RelaxationOptions
from study import build, groups
program = build("graph")
gs, unpruned = groups(program, "pairs")
relaxation, moments = make_relaxation(program.prog, gs, "pivot", RelaxationOptions())
for tol in [None]:
    o = SolverOptions()
    o.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 2)
    o.SetOption(CommonSolverOption.kPrintFileName, f"SCRIPT_OUTPUTS/gap_study/mosek_log_{tol}.txt")
    o.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_USE", 0)
    if tol:
        for name in ["MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS", "MSK_DPAR_INTPNT_CO_TOL_REL_GAP"]:
            o.SetOption(MosekSolver.id(), name, tol)
    r = MosekSolver().Solve(relaxation, solver_options=o)
    x = r.GetSolution(program.prog.decision_variables())
    pz = r.GetSolution(program.segments[-1][0].poses[-1][1])
    print(tol, r.get_optimal_cost(), r.get_solution_result(), "final pz", pz)
