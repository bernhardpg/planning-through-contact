"""The whole trajectory in one moment matrix, with all products, on both sequences."""
from relaxation_variants import RelaxationOptions as O
from study import build, solve_relaxation, KNOWN_U
for seq in ["hand_picked", "graph"]:
    program = build(seq)
    for scheme, o in [("pairs", O(affine_quadratic_products=True, all_inequality_products=True)), ("all", O(all_inequality_products=True)), ("all", O(affine_quadratic_products=True, all_inequality_products=True))]:
        r = solve_relaxation(program, scheme, o)
        print(seq, scheme, o.affine_quadratic_products, o.all_inequality_products, f"L={r.cost:.4f} gap={100*(KNOWN_U[seq]-r.cost)/KNOWN_U[seq]:.1f}%", r.status, f"viol={r.primal_violation:.1e} mosek={r.mosek_time:.2f}s build={r.build_time:.1f}s", flush=True)
