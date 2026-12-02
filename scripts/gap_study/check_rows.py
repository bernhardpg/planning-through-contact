"""Lists the rows of the relaxation that its solution violates most."""
import numpy as np
from study import build, solve_relaxation
program = build("graph")
r = solve_relaxation(program, "pairs")
prog = r.relaxation
z = r.result.GetSolution(prog.decision_variables())
out = []
for kind, bs in [("ineq", prog.linear_constraints()), ("eq", prog.linear_equality_constraints())]:
    for b in bs:
        e = b.evaluator()
        idx = [prog.FindDecisionVariableIndex(v) for v in b.variables()]
        A = np.asarray(e.GetDenseA())
        val = A @ z[idx]
        viol = np.maximum(np.maximum(e.lower_bound() - val, val - e.upper_bound()), 0)
        for rr in np.flatnonzero(viol > 1e-4):
            nz = np.flatnonzero(A[rr])
            out.append((viol[rr], kind, len(nz), np.abs(A[rr]).max(), [(b.variables()[c].get_name(), round(A[rr, c], 4), round(z[idx][c], 4)) for c in nz[:8]]))
out.sort(key=lambda t: -t[0])
for o in out[:15]:
    print(o)
print(len(out))
d = r.result.get_solver_details()
print(d.solution_status, d.rescode, r.cost)
