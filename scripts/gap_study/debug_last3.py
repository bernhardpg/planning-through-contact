"""Debug: in the group over the last three segments, which quadratic constraints are affine and
what E[(0.085 − x) f_z] is at the solution for each pivot force."""
import numpy as np
import relaxation_variants as rv
from study import build, solve_relaxation
seq = "graph"
program = build(seq)
orig = rv._add_affine_quadratic_products
def wrapped(rows, prog, index, gs, G):
    group = gs[-1]
    g_set = set(group.g.tolist())
    for b in prog.quadratic_constraints():
        cols = rv._columns(b, index)
        if not set(cols.tolist()) <= g_set: continue
        e = b.evaluator()
        C = np.zeros((1 + group.m, 1 + group.m))
        pos = np.array([1 + group.pos[int(i)] for i in cols])
        np.add.at(C, (pos[:, None], pos[None, :]), 0.5 * np.asarray(e.Q()))
        M = group.T.T @ C @ group.T
        names = [v.get_name() for v in b.variables()]
        if any(n.startswith("x0") for n in names):
            print("finger-table/torque", names, "max quadratic part", np.abs(M[1:, 1:]).max(), "V rows", np.abs(group.V[[p - 1 for p in pos]]).max(initial=0) if group.num_v else 0)
    return orig(rows, prog, index, gs, G)
rv._add_affine_quadratic_products = wrapped
r = solve_relaxation(program, "last_segments_3", rv.RelaxationOptions(affine_quadratic_products=True))
print(r.cost)
for s in [2, 3, 4]:
    obj, xs, fs = program.segments[s]
    x = xs[0, 0][0]
    for k in range(2):
        f = fs[0, k][1]
        m = 0.085 * r.result.GetSolution(f) - r.moments.second_moment(r.result, x, f)
        print(s, k, "E[(0.085 - x) f_z] =", m, " (≤ 0 when valid, f_z ≤ 0)")
