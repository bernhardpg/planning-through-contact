"""Diagnostic: which rows of the fixed variable substitution close the hand-picked gap. Adds each
row alone, and leaves each out."""
import numpy as np
from pydrake.solvers import MathematicalProgram
from fixed_variable_substitution import add_linear_constraints_from_fixed_variables
from study import build, solve_relaxation, groups
seq = "hand_picked"
probe = build(seq)
n0 = len(probe.prog.linear_constraints())
gs, _ = groups(probe, "pairs")
add_linear_constraints_from_fixed_variables(probe.prog, gs)
added = list(probe.prog.linear_constraints())[n0:]
names = [v.get_name() for v in probe.prog.decision_variables()]

def solve_with(keep):
    program = build(seq)
    by_name = {v.get_name() + str(i): v for i, v in enumerate(program.prog.decision_variables())}
    vars_new = program.prog.decision_variables()
    for k in keep:
        b = added[k]
        idx = [probe.prog.FindDecisionVariableIndex(v) for v in b.variables()]
        e = b.evaluator()
        program.prog.AddLinearConstraint(e.GetDenseA(), e.lower_bound(), e.upper_bound(), vars_new[idx])
    return solve_relaxation(program, "pairs").cost

def describe(b):
    e = b.evaluator(); A = np.asarray(e.GetDenseA())[0]
    terms = [f"{a:+.3g}*{v.get_name()}" for a, v in zip(A, b.variables()) if abs(a) > 1e-9]
    return f"{e.lower_bound()[0]:.3g} <= {' '.join(terms)} <= {e.upper_bound()[0]:.3g}"

full = solve_with(range(len(added)))
print("all rows", full)
for k, b in enumerate(added):
    alone = solve_with([k])
    without = solve_with([j for j in range(len(added)) if j != k])
    if alone > 72.65 or without < full - 0.01:
        print(f"row {k}: alone {alone:.3f}, without {without:.3f}: {describe(b)}")
