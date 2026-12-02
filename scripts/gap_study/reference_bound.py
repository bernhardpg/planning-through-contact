"""Diagnostic only (sequence specific, ruled out for the method): adds x ≤ 0.085 along the top face
to every contact segment's finger position, the bound that the finger-table constraint gives at the
target pose, and solves the baseline relaxation. Tells how much of the gap that one bound explains."""
from relaxation_variants import RelaxationOptions as O
from study import build, solve_relaxation, KNOWN_U
for seq in ["hand_picked", "graph"]:
    program = build(seq)
    for obj, xs, fs in program.segments:
        x = xs[0, 0]
        if hasattr(x[0], "get_id") and all(xs[0, k][0].get_id() == x[0].get_id() for k in range(3)):
            program.prog.AddLinearConstraint(x[0] <= 0.085)
    for scheme, o in [("pairs", O()), ("pairs", O(affine_quadratic_products=True))]:
        r = solve_relaxation(program, scheme, o)
        print(seq, scheme, o.affine_quadratic_products, f"L={r.cost:.4f} gap={100*(KNOWN_U[seq]-r.cost)/KNOWN_U[seq]:.2f}%", r.status, f"viol={r.primal_violation:.0e}")
