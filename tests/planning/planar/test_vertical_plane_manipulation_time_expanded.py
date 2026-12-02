import numpy as np
import pytest
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.time_expanded_graph import is_infeasible
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    TableContact,
    VerticalPlaneProblem,
    add_orientation_of_face_on_table,
    all_object_states,
    object_next_states,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    GraphStates,
    _allows_transition,
    _contact_face_program,
    plan,
)

FLAT = ObjectState(TableContact.FLAT, 3, 0)
PIVOT = ObjectState(TableContact.PIVOT, 0, 0)


# TODO: Move the box problem to a module that both the tests and the scripts import.
def _box(table_edge_x: float = np.inf, num_fingers: int = 1) -> VerticalPlaneProblem:
    """Returns a 0.2 x 0.1 m box of mass 0.1 kg with num_fingers fingers. Face 0 is the right face,
    face 2 the left face, face 3 the bottom face, and corner 0 the bottom face's right end.
    """
    return VerticalPlaneProblem(
        object_vertices=np.array([[0.1, -0.05], [0.1, 0.05], [-0.1, 0.05], [-0.1, -0.05]]),
        mass=0.1,
        gravity=9.81,
        table_friction_coeff=0.5,
        table_edge_x=table_edge_x,
        num_fingers=num_fingers,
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
    add_orientation_of_face_on_table(prog, problem, face, [pose])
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


def test_lifted_box_needs_a_finger_in_contact() -> None:
    """Off the table, only the fingers hold the box against gravity. So the set with both fingers
    free is infeasible, and the set with the fingers on the left and right faces is not."""
    problem = _box(num_fingers=2)
    lifted = ObjectState(TableContact.NONE, 0, 0)
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)

    def is_contact_face_set_infeasible(contact_faces: tuple[int | None, ...]) -> bool:
        program = _contact_face_program(problem, lifted, contact_faces, 3, None, None)
        return is_infeasible(program.convex_program, options)

    assert is_contact_face_set_infeasible((None, None))
    assert not is_contact_face_set_infeasible((2, 0))


def test_contact_face_sets_without_pairs_raises() -> None:
    """plan raises for contact_face_sets without pairwise_coupling, since the combinations of
    contact faces are built from the pair programs."""
    with pytest.raises(ValueError, match="contact_face_sets needs pairwise_coupling"):
        plan(
            _box(num_fingers=2),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0], [0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=False,
            contact_face_sets=True,
            num_sampled_paths=0,
            num_mosek_threads=1,
            graph_states=None,
        )


def test_contact_face_sets_keep_a_lower_bound_at_least_as_high() -> None:
    """The contact face sets only add constraints that every plan meets, on top of the pairs. On a
    two-finger box that stays where it is, the bound with them is at least the bound without them,
    and both relaxations solve."""

    def relaxed_cost(contact_face_sets: bool) -> float:
        result = plan(
            _box(num_fingers=2),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0], [0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=contact_face_sets,
            num_sampled_paths=0,
            num_mosek_threads=1,
            graph_states=None,
        )
        assert result.relaxed_success
        return result.relaxed_cost

    assert relaxed_cost(True) >= relaxed_cost(False) - 1e-6


def test_graph_states_limit_the_rounded_sequences() -> None:
    """With graph_states holding only flat on face 3 sticking and the finger free beyond face 2 or
    in contact with it, every rounded sequence uses only those states, since the graphs hold no
    other vertex."""
    object_states = frozenset({FLAT})
    finger_states = (frozenset({FingerState(2, False), FingerState(2, True)}),)
    result = plan(
        _box(),
        2,
        3,
        PlanarPose(0.0, 0.05, 0.0),
        np.array([[-0.2, 0.0]]),
        PlanarPose(0.0, 0.05, 0.0),
        allow_sliding=True,
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        pairwise_coupling=True,
        contact_face_sets=True,
        num_sampled_paths=1,
        num_mosek_threads=1,
        graph_states=GraphStates(object_states, finger_states),
    )
    assert result.relaxed_success
    for candidate in result.candidates:
        assert set(candidate.object_states) <= object_states
        assert {fingers[0] for fingers in candidate.finger_states} <= finger_states[0]


def test_graph_states_without_a_path_give_no_candidates() -> None:
    """A target 0.1 m to the right is not reachable with the object flat and sticking, so the
    object's graph has no path. plan then reports no success, an infinite cost and no candidates
    instead of building a program."""
    result = plan(
        _box(),
        2,
        3,
        PlanarPose(0.0, 0.05, 0.0),
        np.array([[-0.2, 0.0]]),
        PlanarPose(0.1, 0.05, 0.0),
        allow_sliding=True,
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        pairwise_coupling=True,
        contact_face_sets=True,
        num_sampled_paths=0,
        num_mosek_threads=1,
        graph_states=GraphStates(frozenset({FLAT}), (frozenset({FingerState(2, False)}),)),
    )
    assert not result.relaxed_success
    assert result.relaxed_cost == np.inf
    assert result.candidates == []


def test_a_finger_on_a_face_can_start_in_contact() -> None:
    """A finger that starts on face 2, at distance r from it, meets the constraints of both the
    contact and the free state of face 2. The graph then has a path that starts in contact, and
    with only the contact state allowed it still has one."""
    result = plan(
        _box(),
        1,
        3,
        PlanarPose(0.0, 0.05, 0.0),
        np.array([[-0.1 - 0.015, 0.0]]),
        PlanarPose(0.0, 0.05, 0.0),
        allow_sliding=False,
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        pairwise_coupling=True,
        contact_face_sets=True,
        num_sampled_paths=0,
        num_mosek_threads=1,
        graph_states=GraphStates(frozenset({FLAT}), (frozenset({FingerState(2, True)}),)),
    )
    assert result.relaxed_success
    assert result.candidates[0].finger_states == [(FingerState(2, True),)]
