import numpy as np

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    TableContact,
    VerticalPlaneProblem,
    Wall,
    WallContact,
    all_object_states,
    solve_state_sequence_restriction,
)

WALL_X = 0.2


def _box(wall: Wall | None) -> VerticalPlaneProblem:
    """Returns a 0.2 x 0.1 m box of mass 0.1 kg with one finger, a table with no edge, and the
    given wall.

    Faces 0 to 3 are the right, top, left and bottom faces. Corner 0 is the bottom right corner.
    """
    return VerticalPlaneProblem(
        object_vertices=np.array([[0.1, -0.05], [0.1, 0.05], [-0.1, 0.05], [-0.1, -0.05]]),
        mass=0.1,
        gravity=9.81,
        table_friction_coeff=0.5,
        table_edge_x=np.inf,
        num_fingers=1,
        finger_radius=0.015,
        finger_object_friction_coeff=0.5,
        workspace_half_width=0.5,
        object_displacement_weight=100.0,
        rotation_change_weight=100.0,
        finger_displacement_weight=10.0,
        force_weight=1.0,
        table_force_weight=0.1,
        contact_margin_from_face_ends=0.015,
        wall=wall,
    )


def _solve_one_segment(
    object_state: ObjectState, finger_state: FingerState, finger_position: list[float]
) -> bool:
    """Returns whether the restriction of one segment of 3 knot points is feasible, with the box
    lying flat on face 3 with face 0 against the wall at the first and last knot point."""
    pose_at_wall = np.array([WALL_X - 0.1, 0.05, 1.0, 0.0])
    restriction = solve_state_sequence_restriction(
        _box(Wall(WALL_X, 0.5)),
        [object_state],
        [(finger_state,)],
        3,  # knot points per segment
        pose_at_wall,
        np.array([finger_position]),
        pose_at_wall,
        RelaxationMethod.EQUALITY_COORDINATES,
        1,  # MOSEK threads
    )
    return restriction.success


def test_without_a_wall_the_states_have_no_wall_contact() -> None:
    """Checks that a problem without a wall has the 17 table states of flat, pivoting and not
    touching the table, with sliding, and none with a wall contact."""
    states = all_object_states(_box(None), allow_sliding=True)
    assert len(states) == 17
    assert all(state.wall_contact == WallContact.NONE for state in states)


def test_with_a_wall_the_box_has_117_states() -> None:
    """Checks that the box next to a wall has the 117 states that the note's section "A wall"
    counts."""
    assert len(all_object_states(_box(Wall(WALL_X, 0.5)), allow_sliding=True)) == 117


def test_box_pushed_against_the_wall_by_a_finger_on_the_left_face_is_feasible() -> None:
    """Checks that the box flat on face 3 with face 0 against the wall can stay at rest while the
    finger pushes its left face: the wall takes the finger's push."""
    state = ObjectState(TableContact.FLAT, 3, 0, WallContact.FACE, 0)
    assert _solve_one_segment(state, FingerState(2, True), [-0.115, 0.0])


def test_finger_on_the_face_against_the_wall_is_infeasible() -> None:
    """Checks that a finger cannot touch face 0 while face 0 lies against the wall, since the
    finger would be inside the wall. The finger's position (0.115, 0) in the object frame is on
    face 0 at x = x_w + r in the world frame."""
    state = ObjectState(TableContact.FLAT, 3, 0, WallContact.FACE, 0)
    assert not _solve_one_segment(state, FingerState(0, True), [0.115, 0.0])


def test_corner_cannot_start_sliding_up_the_wall_from_flat() -> None:
    """Checks that the box flat against the wall cannot start to pivot on corner 3, sliding right
    on the table, with corner 0 sliding up the wall, when the finger pushes the left face.

    At the first knot point the box lies flat. Take torques about corner 3. The weight acts 0.1 m
    to its right, so its torque is clockwise. The wall's normal force acts at the height of
    corner 3, so its torque is 0. The wall's friction at corner 0 points down, since corner 0
    slides up, so its torque is clockwise. The finger's force on the left face acts straight above
    corner 3 and points right, so its torque is clockwise or 0. So the torques do not balance.
    """
    state = ObjectState(TableContact.PIVOT, 3, 1, WallContact.CORNER, 0, 1)
    assert not _solve_one_segment(state, FingerState(2, True), [-0.115, 0.0])


def test_pivoting_on_a_corner_against_the_wall_keeps_only_possible_slidings() -> None:
    """Checks which states pivoting on a corner with a corner against the wall all_object_states
    holds.

    Corner 0 is the bottom right corner and corner 1 the top right corner.

    - Corner 0 on the table and corner 1 against the wall leave the box one degree of freedom, so
      corner 0 sliding right towards the wall moves corner 1 up. Only sticking and sliding in the
      same direction are held.
    - Corner 0 on the table and against the wall is at a fixed point, so it only sticks.
    - Corner 1 on the table with corner 0 against the wall has no pose, since corner 0 would then
      lie below height 0.
    """
    states = all_object_states(_box(Wall(WALL_X, 0.5)), allow_sliding=True)

    def pivoting_states(index: int, wall_index: int) -> set[tuple[int, int]]:
        return {
            (state.sliding, state.wall_sliding)
            for state in states
            if state.contact == TableContact.PIVOT
            and state.index == index
            and state.wall_contact == WallContact.CORNER
            and state.wall_index == wall_index
        }

    assert pivoting_states(0, 1) == {(0, 0), (1, 1), (-1, -1)}
    assert pivoting_states(0, 0) == {(0, 0)}
    assert pivoting_states(1, 0) == set()
