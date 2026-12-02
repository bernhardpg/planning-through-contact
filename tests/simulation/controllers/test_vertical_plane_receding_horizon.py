import numpy as np

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RestrictionSolution,
    TableContact,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    GraphStates,
)
from planning_through_contact.simulation.controllers.vertical_plane_receding_horizon import (
    StateSequence,
    _best_solve,
    _is_allowed,
    _nearby_sequences,
    _project_onto_nearest_states,
    _sliding_sequences,
    _SequenceSolve,
    _states_within_transitions,
)
from planning_through_contact.simulation.vertical_plane_manipulation import SimulationState
from tests.planning.planar.test_vertical_plane_manipulation_time_expanded import _box

FLAT = ObjectState(TableContact.FLAT, 3, 0)
PIVOT = ObjectState(TableContact.PIVOT, 0, 0)
FREE_2 = FingerState(2, False)
CONTACT_2 = FingerState(2, True)
PIVOT_SEQUENCE = StateSequence([FLAT, PIVOT, PIVOT], [(FREE_2,), (CONTACT_2,), (CONTACT_2,)])


def test_nearby_sequences_differ_in_one_place() -> None:
    """Each nearby sequence of a flat-then-pivot sequence changes one segment's object state or
    one finger state, or moves one switch, which changes one segment too. The list holds the
    object switch moved one segment earlier and later, and sliding both ways in the flat
    segment."""
    nearby = _nearby_sequences(_box(), PIVOT_SEQUENCE)
    for sequence, _ in nearby:
        changed = [
            s
            for s in range(3)
            if sequence.object_states[s] != PIVOT_SEQUENCE.object_states[s]
            or sequence.finger_states[s] != PIVOT_SEQUENCE.finger_states[s]
        ]
        assert len(changed) == 1
    object_sequences = {tuple(sequence.object_states) for sequence, _ in nearby}
    assert (PIVOT, PIVOT, PIVOT) in object_sequences
    assert (FLAT, FLAT, PIVOT) in object_sequences
    assert (FLAT._replace(sliding=1), PIVOT, PIVOT) in object_sequences
    assert (FLAT._replace(sliding=-1), PIVOT, PIVOT) in object_sequences


def test_nearby_sequences_keep_only_allowed_transitions() -> None:
    """A finger in contact with face 2 cannot go to contact with face 1 in the next segment, and no
    finger may be on face 3 while the object is flat on face 3. No nearby sequence has either."""
    for sequence, _ in _nearby_sequences(_box(), PIVOT_SEQUENCE):
        for fingers, next_fingers in zip(sequence.finger_states[:-1], sequence.finger_states[1:]):
            assert not (fingers[0].is_contact and next_fingers[0].face_idx != fingers[0].face_idx)
        for o, fingers in zip(sequence.object_states, sequence.finger_states):
            assert not (o.contact == TableContact.FLAT and fingers[0].face_idx == o.index)


def test_states_within_transitions_grow_with_the_number_of_transitions() -> None:
    """With 0 transitions the states are those of the sequence. With 1, they also hold the next
    states, such as flat on face 3 sliding and pivoting on corner 3, and a finger free beyond face
    1. Each set holds the previous one."""
    problem = _box()
    zero = _states_within_transitions(problem, PIVOT_SEQUENCE, 0)
    one = _states_within_transitions(problem, PIVOT_SEQUENCE, 1)
    assert zero.object_states == {FLAT, PIVOT}
    assert zero.finger_states == (frozenset({FREE_2, CONTACT_2}),)
    assert {FLAT._replace(sliding=1), ObjectState(TableContact.PIVOT, 3, 0)} <= one.object_states
    assert FingerState(1, False) in one.finger_states[0]
    assert zero.object_states <= one.object_states


def test_project_onto_nearest_states_keeps_a_box_resting_flat() -> None:
    """A box resting flat on face 3 at x = 0.02, with the finger beyond face 2, already meets the
    constraints of flat on face 3 and of the finger free beyond face 2, so it does not move. A
    pivot about corner 0 would also hold it, at angle 0, but the finger beyond face 1 would not."""
    graph_states = GraphStates(
        frozenset({FLAT, PIVOT}), (frozenset({FREE_2, FingerState(1, False)}),)
    )
    state = SimulationState(0.0, np.array([0.02, 0.05, 0.0]), np.array([[-0.2, 0.0]]))
    pose, finger_positions = _project_onto_nearest_states(_box(), graph_states, state)
    np.testing.assert_allclose(pose, [0.02, 0.05, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(finger_positions, [[-0.22, -0.05]], atol=1e-12)


def _solve(cost: float, used: bool, target_error: float) -> _SequenceSolve:
    solution = RestrictionSolution(cost, used, 0.0, 0.0, 0.0, [])
    return _SequenceSolve(PIVOT_SEQUENCE, "", solution, 0.0, used, target_error)


def test_best_solve_switches_only_to_a_sequence_that_reaches_the_target() -> None:
    """When the current solve is used, a cheaper solve is chosen only with a target error within
    the tolerance. When it is not used, the cheapest used solve is chosen whatever its target
    error, and an unused solve is never chosen."""
    current = _solve(10.0, True, 0.02)
    far, near = _solve(5.0, True, 0.02), _solve(8.0, True, 0.005)
    assert _best_solve(current, [far], 0.01) is current
    assert _best_solve(current, [far, near], 0.01) is near
    unused = _solve(1.0, False, 0.0)
    assert _best_solve(_solve(10.0, False, 0.0), [unused, far, near], 0.01) is far
    assert _best_solve(current, [unused], 0.01) is current


def test_sliding_sequences_slide_the_box_back_with_a_pushing_finger() -> None:
    """For the flat-then-pivot sequence and sliding to the left, every sequence has one segment
    sliding left, flat on face 3 or on face 0, with the finger in contact with the face whose normal
    points right in that segment and free beyond it in the segment before. It is the only face that
    pushes the box left. Every sequence keeps only transitions the graphs allow, and longer
    sequences come later."""
    problem = _box()
    pushing_face = {3: 0, 0: 1}
    candidates = _sliding_sequences(problem, PIVOT_SEQUENCE, -1, 4)
    assert candidates
    for sequence, _ in candidates:
        (slide,) = [s for s, o in enumerate(sequence.object_states) if o.sliding != 0]
        o = sequence.object_states[slide]
        assert o.sliding == -1
        k = pushing_face[o.index]
        assert sequence.finger_states[slide - 1][0] == FingerState(k, False)
        assert sequence.finger_states[slide][0] == FingerState(k, True)
        assert _is_allowed(problem, sequence)
    lengths = [len(sequence.object_states) for sequence, _ in candidates]
    assert lengths == sorted(lengths)
