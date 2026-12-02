"""Checks the relaxation's own rows at its solution, and the target pose of the first moments."""
import numpy as np
from study import build, solve_relaxation, relaxation_violation_at
from pydrake.solvers import MosekSolver
for seq in ["graph", "hand_picked"]:
    program = build(seq)
    r = solve_relaxation(program, "pairs")
    prog = r.relaxation
    z = r.result.GetSolution(prog.decision_variables())
    worst = []
    for b in list(prog.linear_constraints()) + list(prog.linear_equality_constraints()):
        e = b.evaluator()
        idx = [prog.FindDecisionVariableIndex(v) for v in b.variables()]
        val = e.Eval(z[idx])
        viol = np.maximum(np.maximum(e.lower_bound() - val, val - e.upper_bound()), 0)
        worst.append(viol.max(initial=0))
    print(seq, "max row violation of relaxation at its solution", max(worst))
    print("final pose", r.knot_points[-1][:4])
    print(r.result.get_solver_details().solution_status, r.result.get_solver_details().rescode)
