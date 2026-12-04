import numpy as np
import pytest

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    TableContact,
    VerticalPlaneProblem,
)
from planning_through_contact.planning.planar.vertical_plane_stacking import (
    Face,
    FingerSegmentState,
    ObjectSegmentState,
    StackingProblem,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
    split_knot_point_values,
)

MASS = 0.1
GRAVITY = 9.81
TABLE_FORCE_WEIGHT = 0.1
FIXED_POSE = np.array([0.0, 0.05, 1.0, 0.0])
RESTING_POSE = np.array([0.0, 0.15, 1.0, 0.0])
A_TOP_FACE = Face(0, 1)


# TODO: Share with box_problem of scripts/vertical_plane_manipulation/cases.py.
def _box(width: float, height: float) -> VerticalPlaneProblem:
    half_width, half_height = width / 2, height / 2
    return VerticalPlaneProblem(
        object_vertices=np.array(
            [[half_width, -half_height], [half_width, half_height], [-half_width, half_height], [-half_width, -half_height]]
        ),
        mass=MASS,
        gravity=GRAVITY,
        table_friction_coeff=0.5,
        table_edge_x=np.inf,
        num_fingers=1,
        finger_radius=0.015,
        contact_margin_from_face_ends=0.015,
        finger_object_friction_coeff=0.5,
        workspace_half_width=0.5,
        object_displacement_weight=100.0,
        rotation_change_weight=100.0,
        finger_displacement_weight=10.0,
        force_weight=1.0,
        table_force_weight=TABLE_FORCE_WEIGHT,
    )


def _box_resting_on_fixed_box() -> tuple:
    """Returns the arguments of a one-segment sequence of box B (object 1) resting flat on the top
    of fixed box A (object 0), with a free finger on B that stays above A."""
    problem = StackingProblem(
        objects=(_box(0.2, 0.1), _box(0.1, 0.1)),
        fixed_poses=(FIXED_POSE, None),
        object_friction_coeff=0.5,
    )
    object_states = [[None, ObjectSegmentState(ObjectState(TableContact.FLAT, 3, 0), A_TOP_FACE, ())]]
    finger_states = [[FingerSegmentState(1, FingerState(2, False), (A_TOP_FACE,))]]
    poses = np.array([FIXED_POSE, RESTING_POSE])
    return problem, object_states, finger_states, 2, poses, np.array([[-0.1, 0.0]]), poses


def test_box_resting_on_fixed_box_has_the_cost_of_its_weight_split_over_two_corners() -> None:
    """B's force and torque balance give each of its bottom corners a vertical force m g₀ / 2, with
    m its mass and g₀ gravity, and the least cost has no horizontal force. Both the relaxation and
    SNOPT must find the cost of those support forces."""
    args = _box_resting_on_fixed_box()
    expected_cost = TABLE_FORCE_WEIGHT * 2 * (MASS * GRAVITY / 2) ** 2
    relaxed = solve_state_sequence_restriction(*args, RelaxationMethod.EQUALITY_COORDINATES, 1)
    rounded = solve_state_sequence_with_snopt(*args, relaxed.knot_points)
    assert relaxed.success and rounded.success
    assert relaxed.cost == pytest.approx(expected_cost, rel=1e-4)
    assert rounded.cost == pytest.approx(expected_cost, rel=1e-6)
    support_forces = split_knot_point_values(args[0], rounded.knot_points[0]).support_forces[1]
    np.testing.assert_allclose(support_forces[[0, 3], 1], MASS * GRAVITY / 2, atol=1e-5)


def test_box_resting_on_movable_box_loads_the_lower_box_with_its_weight() -> None:
    """B (object 1) rests on the top of movable box A (object 0), which is flat on the table. The
    reaction of B's support forces on A must reach A's table corners. Each of B's bottom corners
    carries m g₀ / 2 and each of A's carries 2 m g₀ / 2 = m g₀, with m the mass of each box and g₀
    gravity, so the cost is that of those forces."""
    problem = StackingProblem(objects=(_box(0.2, 0.1), _box(0.1, 0.1)), fixed_poses=(None, None), object_friction_coeff=0.5)
    flat_on_bottom = ObjectState(TableContact.FLAT, 3, 0)
    object_states: list[list[ObjectSegmentState | None]] = [
        [ObjectSegmentState(flat_on_bottom, None, ()), ObjectSegmentState(flat_on_bottom, A_TOP_FACE, ())]
    ]
    finger_states = [[FingerSegmentState(0, FingerState(2, False), ())]]
    poses = np.array([FIXED_POSE, RESTING_POSE])
    args = (problem, object_states, finger_states, 2, poses, np.array([[-0.15, 0.0]]), poses)
    weight = MASS * GRAVITY
    expected_cost = TABLE_FORCE_WEIGHT * (2 * (weight / 2) ** 2 + 2 * weight**2)
    relaxed = solve_state_sequence_restriction(*args, RelaxationMethod.EQUALITY_COORDINATES, 1)
    rounded = solve_state_sequence_with_snopt(*args, relaxed.knot_points)
    assert relaxed.success and rounded.success
    assert relaxed.cost == pytest.approx(expected_cost, rel=1e-4)
    assert rounded.cost == pytest.approx(expected_cost, rel=1e-6)
    table_forces = split_knot_point_values(problem, rounded.knot_points[0]).table_forces[0]
    np.testing.assert_allclose(table_forces[[0, 3], 1], weight, atol=1e-5)


def test_state_for_a_fixed_object_raises() -> None:
    """A fixed object has no state, so giving one is an error in the sequence."""
    problem, object_states, *rest = _box_resting_on_fixed_box()
    state = object_states[0][1]
    with pytest.raises(ValueError, match="exactly when it is movable"):
        solve_state_sequence_with_snopt(problem, [[state, state]], *rest, [])


def test_finger_separation_from_a_movable_object_raises() -> None:
    """The model allows a finger to stay beyond the faces of fixed objects only, so naming a face of
    a movable object is an error."""
    problem, object_states, _, *rest = _box_resting_on_fixed_box()
    finger_states = [[FingerSegmentState(1, FingerState(2, False), (Face(1, 0),))]]
    with pytest.raises(ValueError, match="fixed objects only"):
        solve_state_sequence_with_snopt(problem, object_states, finger_states, *rest, [])


def test_finger_on_a_fixed_object_raises() -> None:
    """A finger on a fixed object would push on nothing that balances, so the model rejects it."""
    problem, object_states, _, *rest = _box_resting_on_fixed_box()
    finger_states = [[FingerSegmentState(0, FingerState(2, False), ())]]
    with pytest.raises(ValueError, match="fixed object 0"):
        solve_state_sequence_with_snopt(problem, object_states, finger_states, *rest, [])


def test_split_knot_point_values_rejects_a_wrong_length() -> None:
    """A vector of the wrong length cannot be split into the problem's quantities."""
    problem = _box_resting_on_fixed_box()[0]
    with pytest.raises(ValueError, match="entries"):
        split_knot_point_values(problem, np.zeros(3))
