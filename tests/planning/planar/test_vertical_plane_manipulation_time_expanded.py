import numpy as np
import pytest
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    TableContact,
    VerticalPlaneProblem,
    all_object_states,
    object_next_states,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    _add_orientation_of_face_on_table,
    _allows_transition,
)

FLAT = ObjectState(TableContact.FLAT, 3, 0)
PIVOT = ObjectState(TableContact.PIVOT, 0, 0)


# TODO: Move the box problem to a module that both the tests and the scripts import.
def _box(table_edge_x: float = np.inf) -> VerticalPlaneProblem:
    """Returns a 0.2 x 0.1 m box of mass 0.1 kg with one finger. Face 3 is the bottom face and
    corner 0 its right end."""
    return VerticalPlaneProblem(
        object_vertices=np.array([[0.1, -0.05], [0.1, 0.05], [-0.1, 0.05], [-0.1, -0.05]]),
        mass=0.1,
        gravity=9.81,
        table_friction_coeff=0.5,
        table_edge_x=table_edge_x,
        num_fingers=1,
        finger_radius=0.015,
        finger_object_friction_coeff=0.5,
        workspace_half_width=0.5,
        object_displacement_weight=100.0,
        rotation_change_weight=100.0,
        finger_displacement_weight=10.0,
        force_weight=1.0,
        table_force_weight=0.1,
    )


@pytest.mark.parametrize("face", range(4))
def test_orientation_of_face_on_table_turns_the_face_down(face: int) -> None:
    """The orientation fixed for face i is the rotation that maps the face's outward normal to
    (0, −1), which is the only orientation with the face on the table and the box above it."""
    problem = _box()
    prog = MathematicalProgram()
    pose = prog.NewContinuousVariables(4, "pose")
    _add_orientation_of_face_on_table(prog, problem, face, pose)
    cos_th, sin_th = MosekSolver().Solve(prog).GetSolution(pose)[2:]
    R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
    _, _, normal = problem.face(face)
    np.testing.assert_allclose(R @ normal, [0.0, -1.0], atol=1e-9)


def test_transition_from_flat_to_pivot_needs_a_finger_in_contact() -> None:
    """At the first knot point of a pivot from flat on the bottom face, the box still lies flat,
    with its center of mass beside the pivot corner. Gravity and a table force at that corner do
    not balance, so a free finger does not allow the transition. A finger on the top face does."""
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)

    def allows(finger_state: FingerState) -> bool:
        return _allows_transition(
            _box(), FLAT, PIVOT, finger_state, 3, False, None, options, {}
        )

    assert not allows(FingerState(1, False))
    assert allows(FingerState(1, True))


@pytest.mark.parametrize("table_edge_x", [np.inf, 0.3])
@pytest.mark.parametrize("allow_sliding", [False, True])
def test_next_states_are_states_of_the_graph(table_edge_x: float, allow_sliding: bool) -> None:
    """Every state of all_object_states is followed by itself and only by states of
    all_object_states, so a graph over these states is closed. The states overhang only when the
    table has an edge, and slide only if allow_sliding."""
    problem = _box(table_edge_x)
    states = all_object_states(problem, allow_sliding)
    for state in states:
        next_states = object_next_states(problem, state, allow_sliding)
        assert state in next_states
        assert set(next_states) <= set(states)
    has_overhang = any(state.contact == TableContact.OVERHANG for state in states)
    assert has_overhang == np.isfinite(table_edge_x)
    assert any(state.sliding != 0 for state in states) == allow_sliding
