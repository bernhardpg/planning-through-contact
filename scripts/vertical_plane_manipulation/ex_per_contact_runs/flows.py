"""Runs the per-contact planner and prints each graph's flows into its vertices per segment, and the
pairs' weights, without rounding.

Usage (from ex_per_contact): PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
    ../ex_per_contact_runs/flows.py <coupling> <case>
"""
import sys

from cases import all_cases
from plan_cases_per_contact import COUPLINGS
from planning_through_contact.planning.planar import vertical_plane_manipulation_per_contact as m
from planning_through_contact.planning.planar.time_expanded_graph import incoming_copies_by_state

coupling = COUPLINGS[sys.argv[1]]
case = [c for c in all_cases() if c.name == sys.argv[2]][0]


def name(state):
    return state.name() if hasattr(state, "name") and callable(state.name) else str(state)


def show(table_graph, other_graphs, result, num_sampled_paths):
    for g, graph in enumerate([table_graph] + other_graphs):
        print(f"graph {g}:")
        for s in range(len(graph.programs)):
            flows = {
                name(state): sum(result.GetSolution(c.flow) for c in copies)
                for state, copies in incoming_copies_by_state(graph.edges, s).items()
            }
            print(f"  segment {s}: " + ", ".join(f"{k} {v:.2f}" for k, v in flows.items() if v > 0.01))
    raise SystemExit


m._paths_to_round = show
try:
    m.plan(case.problem, len(case.object_states), 3, case.initial_pose, case.initial_finger_positions,
           case.target_pose, True, coupling, 0, 2)
except SystemExit:
    pass
