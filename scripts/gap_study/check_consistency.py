"""Solves a few variants with MOSEK's presolve on and off and prints L and the primal row violation."""
from relaxation_variants import RelaxationOptions as O
from study import build, solve_relaxation
program = build("hand_picked")
for scheme, o in [("pairs", O()), ("pairs", O(affine_quadratic_products=True)), ("pairs", O(all_inequality_products=True)), ("pairs", O(affine_quadratic_products=True, all_inequality_products=True)), ("all", O()), ("segments", O())]:
    for pre in [False, True]:
        r = solve_relaxation(program, scheme, o, presolve=pre)
        print(scheme, o.affine_quadratic_products, o.all_inequality_products, "presolve", pre, f"L={r.cost:.4f}", r.status, f"viol={r.primal_violation:.1e}", "vars", r.relaxation.num_vars(), "rows", sum(b.evaluator().num_constraints() for b in r.relaxation.GetAllConstraints()))
