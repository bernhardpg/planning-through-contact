"""Diagnostic only (sequence specific, ruled out for the method): the fixed variable substitution
of the earlier investigation, on the current code."""
from fixed_variable_substitution import add_linear_constraints_from_fixed_variables
from study import build, solve_relaxation, groups, KNOWN_U
for seq in ["hand_picked", "graph"]:
    program = build(seq)
    n0 = len(program.prog.linear_constraints())
    gs, _ = groups(program, "pairs")
    add_linear_constraints_from_fixed_variables(program.prog, gs)
    added = list(program.prog.linear_constraints())[n0:]
    r = solve_relaxation(program, "pairs")
    print(seq, len(added), "rows added", f"L={r.cost:.4f} gap={100*(KNOWN_U[seq]-r.cost)/KNOWN_U[seq]:.2f}%", r.status)
    for b in added[:40]:
        print("   ", b)
