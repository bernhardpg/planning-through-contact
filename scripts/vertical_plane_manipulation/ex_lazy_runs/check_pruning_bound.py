"""Compares, per vertex of the object's graph, the reduced-cost bound L + min r_e with the cost of
the relaxation with the vertex's flow forced to 1, on pivot_two_fingers (full program)."""
import sys
import numpy as np
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions

import cases
import planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded as m
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod

name = sys.argv[1] if len(sys.argv) > 1 else "pivot_two_fingers"
case = next(c for c in cases.all_cases() + cases.three_finger_cases() if c.name == name)
p, n, T = case.problem, 3, len(case.object_states)
init, target = m._pose_values(case.initial_pose), m._pose_values(case.target_pose)
states = m._graph_states(p, n, init, case.initial_finger_positions, target, True)
allowed = [set(states.object_states)] * T
pair_programs = m._pair_programs_of_graphs(p, states, allowed, T, n, True, True, init, case.initial_finger_positions, target, 2)
options = SolverOptions()
options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 2)
options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
cache = {}

def build():
    prog = MathematicalProgram()
    out = m._add_graphs(prog, p, states, allowed, pair_programs, T, n, init, case.initial_finger_positions, target, True, RelaxationMethod.EQUALITY_COORDINATES, True, None, set(), cache, {}, 2)
    m._add_force_and_torque_coupling(prog, out[0], out[1], T, n)
    return prog, out

prog, out = build()
result = MosekSolver().Solve(prog, solver_options=options)
L = result.get_optimal_cost()
print("L", L)
reduced = {}
for b in prog.bounding_box_constraints():
    d = result.GetDualSolution(b)
    for v, lo, x in zip(b.variables(), b.evaluator().lower_bound(), d):
        if lo == 0:
            reduced[v.get_id()] = max(reduced.get(v.get_id(), 0.0), x)
incoming = {}
for e in out[0]:
    if e.v is not None:
        incoming.setdefault((e.v.segment, e.v.state), []).append(e)
rows = []
for (s, o), edges in incoming.items():
    flow = sum(result.GetSolution(e.phi) for e in edges)
    bound = L + min(reduced.get(e.phi.get_id(), 0.0) for e in edges)
    rows.append((s, o, flow, bound))
rows.sort(key=lambda r: (r[0], r[1].name()))
rng = np.random.default_rng(0)
picked = [rows[i] for i in rng.choice(len(rows), size=min(8, len(rows)), replace=False)]
for s, o, flow, bound in picked:
    prog2, out2 = build()
    edges = [e for e in out2[0] if e.v is not None and (e.v.segment, e.v.state) == (s, o)]
    prog2.AddLinearEqualityConstraint(sum(e.phi for e in edges) == 1)
    r2 = MosekSolver().Solve(prog2, solver_options=options)
    print(f"segment {s} {o.name():30s} flow {flow:.3f} reduced-cost bound {bound:.4f} forced {r2.get_optimal_cost():.4f} {r2.get_solution_result()}", flush=True)
