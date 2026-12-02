"""Prints the mean and standard deviation of the finger's position along the top face, and the
finger forces, per contact segment, for one variant.

    look_spread.py <sequence> <scheme> [affine] [all]
"""
import sys
import numpy as np
from relaxation_variants import RelaxationOptions
from study import build, solve_relaxation
seq, scheme = sys.argv[1], sys.argv[2]
opts = RelaxationOptions(affine_quadratic_products="affine" in sys.argv[3:], all_inequality_products="all" in sys.argv[3:])
program = build(seq)
r = solve_relaxation(program, scheme, opts)
print("L", r.cost, r.status, "row violation", r.primal_violation, "mosek", r.mosek_time, r.result.get_solver_details().solution_status)
for s, (obj, xs, fs) in enumerate(program.segments):
    v = xs[0, 0][0]
    if not hasattr(v, "get_id") or not r.moments.has(v, v):
        continue
    m = r.result.GetSolution(v)
    sd = np.sqrt(max(r.moments.second_moment(r.result, v, v) - m * m, 0))
    forces = [np.round(r.result.GetSolution(fs[0, k]), 3).tolist() for k in range(2) if not isinstance(fs[0, k][0], (int, float))]
    print(f"segment {s}: x={m:.4f} ± {sd:.4f} forces {forces}")
