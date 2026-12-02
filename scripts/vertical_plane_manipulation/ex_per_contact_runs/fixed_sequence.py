"""Solves the per-contact relaxation with every graph restricted to the case's hand-picked sequence,
and the existing restriction to that sequence, to compare their bounds.

Usage (from ex_per_contact): PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
    ../ex_per_contact_runs/fixed_sequence.py <coupling> <case>
"""
import sys

from cases import all_cases
from plan_cases_per_contact import COUPLINGS
from planning_through_contact.planning.planar import vertical_plane_manipulation_per_contact as m
from planning_through_contact.planning.planar.vertical_plane_manipulation import ObjectState, TableContact, WallContact

coupling = COUPLINGS[sys.argv[1]]
case = [c for c in all_cases() if c.name == sys.argv[2]][0]
if len(sys.argv) > 3 and sys.argv[3] == "current_best_wall_two_fingers":
    # The sequence of the current planner's best plan on the wall with two fingers, U = 35.88.
    from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    sliding = ObjectState(TableContact.PIVOT, 0, -1, WallContact.CORNER, 1, -1)
    free = lambda i: FingerState(i, False, False)
    contact = lambda i: FingerState(i, True, False)
    case = case._replace(
        object_states=[ObjectState(TableContact.FLAT, 3, 0), pivot, pivot, pivot, pivot, sliding, sliding],
        finger_states=[(free(1), free(2)), (contact(1), contact(2)), (free(1), contact(2)),
                       (free(2), contact(2)), (free(3), contact(2)), (contact(3), free(2)),
                       (contact(3), contact(2))],
    )
J = case.problem.num_fingers
table_seq = [ObjectState(s.contact, s.index, s.sliding) for s in case.object_states]
wall_seq = [m.WallState(s.wall_contact, s.wall_index, s.wall_sliding) for s in case.object_states]
finger_seqs = [[fs[j] for fs in case.finger_states] for j in range(J)]
sequences = [None, table_seq] + ([wall_seq] if case.problem.wall is not None else []) + finger_seqs
calls = [0]
real = m.add_time_expanded_graph_relaxation


def restricted(prog, states, num_segments, programs, next_states, initial, final, is_vertex, *rest):
    seq = sequences[calls[0]]
    calls[0] += 1
    allowed = is_vertex if seq is None else (lambda s, x: is_vertex(s, x) and x == seq[s])
    return real(prog, states, num_segments, programs, next_states, initial, final, allowed, *rest)


m.add_time_expanded_graph_relaxation = restricted
result = m.plan(
    case.problem, len(case.object_states), 3, case.initial_pose, case.initial_finger_positions,
    case.target_pose, True, coupling, 0, 2,
)
c = result.candidates[0]
print(f"hand-picked sequence: per-contact L={result.relaxed_cost:.4g} ({result.relaxed_success}), "
      f"restriction L={c.restriction.cost:.4g}, SNOPT U={c.rounded.cost:.4g} ({c.rounded.success})")
