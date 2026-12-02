"""Prints, per group, how many quadratic constraints are affine on the group's affine set."""
import numpy as np
import relaxation_variants as rv
from study import build, groups
orig = rv._add_affine_quadratic_products
def wrapped(rows, prog, index, gs, G):
    before = len(rows.__dict__.get("blocks", [])) if hasattr(rows, "__dict__") else 0
    for gi, group in enumerate(gs):
        g_set = set(group.g.tolist()); cnt = 0; tot = 0
        for b in prog.quadratic_constraints():
            cols = rv._columns(b, index)
            if not set(cols.tolist()) <= g_set: continue
            tot += 1
            e = b.evaluator()
            C = np.zeros((1 + group.m, 1 + group.m))
            pos = np.array([1 + group.pos[int(i)] for i in cols])
            np.add.at(C, (pos[:, None], pos[None, :]), 0.5 * np.asarray(e.Q()))
            M = group.T.T @ C @ group.T
            if np.abs(M[1:, 1:]).max(initial=0) <= 1e-9:
                cnt += 1
                print("  group", gi, "affine:", [v.get_name() for v in b.variables()], e.lower_bound(), e.upper_bound(), "needed", group.needed[cols].all())
        print("group", gi, "quadratic in group", tot, "affine", cnt, "d", group.d)
    return orig(rows, prog, index, gs, G)
rv._add_affine_quadratic_products = wrapped
program = build("hand_picked")
gs, unp = groups(program, "pairs")
rv.make_relaxation(program.prog, gs, "pivot", rv.RelaxationOptions(affine_quadratic_products=True))
