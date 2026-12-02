import dataclasses

import numpy as np
import numpy.typing as npt
import pytest
from pydrake.solvers import MathematicalProgram

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.time_expanded_graph import holds_values
from planning_through_contact.planning.spatial.spatial_manipulation import (
    ObjectState,
    SpatialManipulationProblem,
    Wall,
    add_object_segment_constraints,
    add_object_segment_variables,
    pose_values,
)
from planning_through_contact.planning.spatial.spatial_manipulation_time_expanded import (
    _follows_object_state,
    all_object_states,
    finger_next_states,
    object_next_states,
    plan,
)

PROBLEM = SpatialManipulationProblem(
    half_extents=np.array([0.05, 0.05, 0.05]),
    mass=0.1,
    gravity=9.81,
    table_friction_coeff=0.5,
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


def _rotation_about_y(angle: float) -> npt.NDArray[np.float64]:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _pivot_pose(angle: float) -> npt.NDArray[np.float64]:
    """Returns the pose of the cube tipped by angle about its bottom edge on face 0 (+x), which
    stays at x = h, z = 0."""
    R = _rotation_about_y(angle)
    edge_center = np.array([0.05, 0.0, -0.05])
    p = np.array([0.05, 0.0, 0.0]) - R @ edge_center
    return pose_values(p, R)


def _holds_pose(state: ObjectState, pose: npt.NDArray[np.float64]) -> bool:
    prog = MathematicalProgram()
    variables = add_object_segment_variables(prog, PROBLEM, state, 2)
    add_object_segment_constraints(prog, PROBLEM, state, variables)
    return holds_values(prog, variables.poses[0], pose)


def test_all_object_states() -> None:
    """A cube has 6 faces, 12 edges and 8 corners, one state each."""
    assert len(all_object_states(PROBLEM, include_corner_states=False)) == 18
    assert len(all_object_states(PROBLEM, include_corner_states=True)) == 26


def test_all_object_states_with_wall() -> None:
    """With a wall, each of the 18 table states comes with no wall contact and the 6 faces, 12
    edges and 8 corners against the wall. Flat on a face with a face on the same axis against the
    wall has no pose, which leaves out 6 · 2 combinations."""
    problem = dataclasses.replace(PROBLEM, wall=Wall(0.2, 0.5))
    assert len(all_object_states(problem, include_corner_states=False, filter_wall_states=False)) == 18 * 27
    states = all_object_states(problem, include_corner_states=False)
    assert len(states) == 18 * 27 - 12
    assert ObjectState((5,), (4,)) not in states
    assert ObjectState((5,), (0,)) in states


def test_pose_against_wall_holds() -> None:
    """The cube pivoted by 60° about its bottom +x edge, with its top +x edge at the wall, holds the
    state pivoting on that edge with the edge of faces 0 and 4 against the wall, and not the state
    with face 0 against the wall."""
    angle = np.deg2rad(60.0)
    R = _rotation_about_y(angle)
    p = np.array([0.05, 0.0, 0.0]) - R @ np.array([0.05, 0.0, -0.05])
    problem = dataclasses.replace(PROBLEM, wall=Wall(0.05 + 0.1 * np.sin(angle), 0.5))
    for wall_faces, holds in [((0, 4), True), ((0,), False)]:
        prog = MathematicalProgram()
        state = ObjectState((0, 5), wall_faces)
        variables = add_object_segment_variables(prog, problem, state, 2)
        add_object_segment_constraints(prog, problem, state, variables)
        assert holds_values(prog, variables.poses[0], pose_values(p, R)) == holds


def test_object_next_states_of_flat_and_pivot() -> None:
    """Flat on face 5 goes to pivoting on its 4 edges and not to flat on another face. Pivoting on
    the edge of faces 0 and 5 goes to flat on either face."""
    states = all_object_states(PROBLEM, include_corner_states=False)
    after_flat = object_next_states(ObjectState((5,)), states)
    assert {s.faces for s in after_flat} == {(5,), (0, 5), (1, 5), (2, 5), (3, 5)}
    after_pivot = object_next_states(ObjectState((0, 5)), states)
    assert {s.faces for s in after_pivot} == {(0, 5), (0,), (5,)}


def test_finger_next_states() -> None:
    """Free beyond face 4 goes to contact with face 4 and free beyond the 4 adjacent faces, not
    beyond the opposite face 5. Contact only goes to itself and free beyond the same face."""
    assert set(finger_next_states(FingerState(4, False))) == {
        FingerState(4, False),
        FingerState(4, True),
        *(FingerState(i, False) for i in range(4)),
    }
    assert set(finger_next_states(FingerState(4, True))) == {FingerState(4, True), FingerState(4, False)}


def test_orientation_constraints_hold_on_every_pose_of_a_pivot() -> None:
    """The constraints of a state, with its orientation constraints, must hold at every pose of the
    state, and the constraints of flat on face 5 must exclude the cube lying on face 4, which has
    the same corner heights."""
    for angle in np.linspace(0.0, np.pi / 2, 7):
        assert _holds_pose(ObjectState((0, 5)), _pivot_pose(angle))
    assert _holds_pose(ObjectState((5,)), _pivot_pose(0.0))
    assert _holds_pose(ObjectState((0,)), _pivot_pose(np.pi / 2))
    upside_down = pose_values(np.array([0.0, 0.0, 0.05]), np.diag([1.0, -1.0, -1.0]))
    assert _holds_pose(ObjectState((4,)), upside_down)
    assert not _holds_pose(ObjectState((5,)), upside_down)


def test_follows_object_state() -> None:
    """A pair of the edge flat → pivot follows only flat. A pair with None in place of the previous
    state belongs to the source edge and the edge pivot → pivot, so it follows only None, which
    stands for the first segment, or the pivot."""
    flat, pivot = ObjectState((5,)), ObjectState((0, 5))
    contact = FingerState(4, True)
    assert _follows_object_state((flat, pivot, contact), flat)
    assert not _follows_object_state((flat, pivot, contact), pivot)
    assert not _follows_object_state((flat, pivot, contact), None)
    assert _follows_object_state((None, pivot, contact), None)
    assert _follows_object_state((None, pivot, contact), pivot)
    assert not _follows_object_state((None, pivot, contact), flat)


def test_plan_raises_on_contact_face_coupling_with_one_finger() -> None:
    """The contact face sets couple several fingers, so asking for them with one finger is an
    error, raised before the graph is built."""
    with pytest.raises(ValueError, match="couple_contact_faces needs several fingers"):
        plan(
            PROBLEM,
            num_segments=3,
            n=3,
            initial_pose=pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3)),
            initial_finger_positions=np.array([[0.0, 0.0, 0.15]]),
            target_pose=_pivot_pose(np.pi / 2),
            include_corner_states=False,
            couple_contact_faces=True,
            num_sampled_paths=0,
            num_mosek_threads=1,
        )
