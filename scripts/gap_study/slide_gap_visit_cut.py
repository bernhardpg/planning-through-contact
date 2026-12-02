"""Tests a bound that splits the plans into those that slide and those that do not, for
pivot_two_fingers variants and the standard cases. Exploratory and unreviewed.

Let S be the object states that slide or do not touch the table. Every plan either has no state
of S or has one.

- L_no_S is the graph's bound with allow_sliding=False and without the state that does not touch
  the table, below the cost of every plan without a state of S.
- L_S is the graph's bound with allow_sliding=True and the cut below, below the cost of every
  plan with a state of S. The cut splits each object edge's flow φₑ = φₑ⁰ + φₑ¹, with φₑ⁰, φₑ¹ ≥ 0
  the flow of paths that have not yet passed a state of S (bit 0) and of those that have (bit 1),
  starts every path with bit 0, sets the bit at each vertex of S, conserves each bit's flow at the
  other vertices, and lets only bit 1 into the target. A plan that passes a state of S meets it
  with each edge's flow put on the bit its path has on that edge.

So min(L_no_S, L_S) is below the cost of every plan.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/slide_gap_visit_cut.py <variant index or case name> ...
"""
import sys
import time

import numpy as np
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions

from cases import all_cases
from planning_through_contact.planning.planar import vertical_plane_manipulation_time_expanded as te
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod, TableContact
from slide_gap_sequences import load_variants

N = 3
THREADS = 2


def graph(case, allow_sliding: bool):
    """The graph of plan_cases_with_graph, and without the states of S if not allow_sliding."""
    original = te.all_object_states
    if not allow_sliding:
        te.all_object_states = lambda problem, sliding: [
            s for s in original(problem, sliding) if s.contact != TableContact.NONE
        ]
    prog = MathematicalProgram()
    num_segments = len(case.object_states)
    object_edges, finger_graphs, _ = te._add_graphs(
        prog, case.problem, num_segments, N, te._pose_values(case.initial_pose),
        case.initial_finger_positions, te._pose_values(case.target_pose), allow_sliding,
        RelaxationMethod.EQUALITY_COORDINATES, True, case.problem.num_fingers >= 2, False, THREADS,
    )
    te._add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, N)
    te.all_object_states = original
    return prog, object_edges


def add_cut(prog: MathematicalProgram, object_edges) -> None:
    def in_s(state) -> bool:
        return state.sliding != 0 or state.contact == TableContact.NONE

    bits = prog.NewContinuousVariables(len(object_edges), 2, "visited")
    prog.AddBoundingBoxConstraint(0, np.inf, bits)
    for i, e in enumerate(object_edges):
        prog.AddLinearEqualityConstraint(bits[i, 0] + bits[i, 1] - e.phi == 0)
        if e.v is None:
            prog.AddLinearEqualityConstraint(bits[i, 0] == 0)
        if e.u is None:
            prog.AddLinearEqualityConstraint(bits[i, 1] == 0)
    vertices = {(e.v.segment, e.v.state) for e in object_edges if e.v is not None}
    for segment, state in vertices:
        into = [i for i, e in enumerate(object_edges) if e.v is not None and (e.v.segment, e.v.state) == (segment, state)]
        out = [i for i, e in enumerate(object_edges) if e.u is not None and (e.u.segment, e.u.state) == (segment, state)]
        if in_s(state):
            prog.AddLinearEqualityConstraint(sum(bits[i, 0] + bits[i, 1] for i in into) - sum(bits[i, 1] for i in out) == 0)
            for i in out:
                prog.AddLinearEqualityConstraint(bits[i, 0] == 0)
        else:
            for b in range(2):
                prog.AddLinearEqualityConstraint(sum(bits[i, b] for i in into) - sum(bits[i, b] for i in out) == 0)


def solve(prog, label: str) -> float:
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", THREADS)
    result = MosekSolver().Solve(prog, solver_options=options)
    print(f"  {label}: L={result.get_optimal_cost():.4g} {result.get_solution_result()} "
          f"mosek={result.get_solver_details().optimizer_time:.1f}s", flush=True)
    return result


def main() -> None:
    variants = load_variants()
    standard = {c.name: c for c in all_cases()}
    for name in sys.argv[1:]:
        case = variants[int(name)] if name.isdigit() else standard[name]
        print(case.name, flush=True)
        start = time.time()
        prog, object_edges = graph(case, True)
        print(f"  build {time.time() - start:.0f}s", flush=True)
        solve(prog, "graph")
        add_cut(prog, object_edges)
        result = solve(prog, "graph with the cut (L_S)")
        for e in object_edges:
            phi = result.GetSolution(e.phi)
            if phi > 1e-2 and e.v is not None:
                print(f"    segment {e.v.segment} {'source' if e.u is None else e.u.state.name()} -> {e.v.state.name()} flow {phi:.3f}", flush=True)
        prog, _ = graph(case, False)
        solve(prog, "graph without the states of S (L_no_S)")


if __name__ == "__main__":
    main()
