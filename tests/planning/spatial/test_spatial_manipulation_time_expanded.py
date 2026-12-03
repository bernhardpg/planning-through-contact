import contextlib
import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from pydrake.solvers import MathematicalProgram, Solve

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    FORCE_COMPONENT_BOUND,
)
from planning_through_contact.planning.planar.time_expanded_graph import holds_values
from planning_through_contact.planning.spatial.spatial_manipulation import (
    SLIDING_WHILE_TURNING,
    STICKING,
    TABLE_SLIDING_DIRECTIONS,
    ObjectState,
    SpatialManipulationProblem,
    add_object_segment_constraints,
    add_object_segment_variables,
    pose_values,
)
from planning_through_contact.planning.spatial import spatial_manipulation_time_expanded
from planning_through_contact.planning.spatial.spatial_manipulation_time_expanded import (
    NoPathThroughGraphsError,
    _finger_wrench_points,
    _follows_object_state,
    _wrench_sets_by_segment,
    all_object_states,
    finger_next_states,
    finger_states,
    object_next_states,
    plan,
    plan_object_states,
    plan_object_states_then_fingers,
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
    variables = add_object_segment_variables(prog, PROBLEM, state, 2, corners_on_table_at_last_knot_point=None)
    add_object_segment_constraints(prog, PROBLEM, state, variables)
    return holds_values(prog, variables.poses[0], pose)


def test_all_object_states() -> None:
    """A cube has 6 faces, 12 edges and 8 corners, one state each."""
    assert len(all_object_states(PROBLEM, include_corner_states=False)) == 18
    assert len(all_object_states(PROBLEM, include_corner_states=True)) == 26


def test_all_object_states_with_sliding() -> None:
    """With allow_table_sliding, each of the 6 faces also has 4 sliding states, and without it the
    states are the sticking states alone. With allow_table_sliding_while_turning, each face also has
    one state sliding while turning, which goes only to itself and to sticking on the same face."""
    sliding = dataclasses.replace(PROBLEM, allow_table_sliding=True)
    states = all_object_states(sliding, include_corner_states=False)
    assert len(states) == 18 + 24
    assert all(state.sliding == STICKING for state in all_object_states(PROBLEM, include_corner_states=True))
    turning = dataclasses.replace(PROBLEM, allow_table_sliding_while_turning=True)
    turning_states = all_object_states(turning, include_corner_states=False)
    assert len(turning_states) == 18 + 6
    slide_turn = ObjectState((5,), SLIDING_WHILE_TURNING)
    assert set(object_next_states(slide_turn, turning_states)) == {slide_turn, ObjectState((5,))}


def test_object_next_states_of_sliding() -> None:
    """Sliding goes only to itself and to sticking flat on the same face. Sticking flat on face 5
    goes to its 4 sliding states and to its pivots, and a pivot goes to no sliding state."""
    states = all_object_states(dataclasses.replace(PROBLEM, allow_table_sliding=True), include_corner_states=False)
    slide = ObjectState((5,), (0, 1, 0))
    assert set(object_next_states(slide, states)) == {slide, ObjectState((5,))}
    after_flat = object_next_states(ObjectState((5,)), states)
    assert {s for s in after_flat if s.sliding != STICKING} == {ObjectState((5,), d) for d in TABLE_SLIDING_DIRECTIONS}
    assert {s.faces for s in after_flat} == {(5,), (0, 5), (1, 5), (2, 5), (3, 5)}
    assert all(s.sliding == STICKING for s in object_next_states(ObjectState((0, 5)), states))


def test_states_with_a_table_edge() -> None:
    """With a table edge, the box also has the 24 overhangs of a face and an adjacent face and the
    lifted state, and with sliding each overhang also slides along ±x. The fingers' states double,
    with copies beyond the edge. Lifted goes to itself, every sticking flat state and every
    sticking overhang. A sticking overhang goes to itself, its two sliding copies, flat on its face
    and lifted."""
    edge = dataclasses.replace(PROBLEM, table_edge_x=0.08)
    assert len(all_object_states(edge, include_corner_states=False)) == 18 + 24 + 1
    states = all_object_states(dataclasses.replace(edge, allow_table_sliding=True), include_corner_states=False)
    assert len(states) == 18 + 24 + 72 + 1
    assert len(finger_states(edge)) == 2 * len(finger_states(PROBLEM)) == 24
    lifted = ObjectState(())
    after_lifted = object_next_states(lifted, states)
    assert len(after_lifted) == 1 + 6 + 24 and all(s.sliding == STICKING for s in after_lifted)
    overhang = ObjectState((5,), overhang_face=0)
    assert set(object_next_states(overhang, states)) == {
        overhang,
        overhang._replace(sliding=(1, 0, 0)),
        overhang._replace(sliding=(-1, 0, 0)),
        ObjectState((5,)),
        lifted,
    }
    assert ObjectState((5,), (1, 0, 0), 0) in object_next_states(ObjectState((5,), (1, 0, 0)), states)
    assert set(finger_next_states(edge, FingerState(5, True))) == {
        FingerState(5, True),
        FingerState(5, False),
        FingerState(5, True, beyond_table_edge=True),
    }


def test_faces_in_object_states() -> None:
    """With faces_in_object_states = (0, 5), only states on faces 0 and 5 remain: flat on each,
    the pivot on their edge, each overhanging with the other, and lifted."""
    problem = dataclasses.replace(PROBLEM, table_edge_x=0.08, faces_in_object_states=(0, 5))
    names = {state.name() for state in all_object_states(problem, include_corner_states=True)}
    assert names == {"flat_0", "flat_5", "pivot_0_5", "flat_0_overhang_5", "flat_5_overhang_0", "lifted"}


def test_finger_contact_faces() -> None:
    """With finger_contact_faces = (1, 5), the fingers touch only faces 1 and 5, and a finger free
    beyond face 0 cannot go into contact with it."""
    problem = dataclasses.replace(PROBLEM, finger_contact_faces=(1, 5))
    assert {state.face_idx for state in finger_states(problem) if state.is_contact} == {1, 5}
    assert len(finger_states(problem)) == 6 + 2
    assert FingerState(0, True) not in finger_next_states(problem, FingerState(0, False))
    assert FingerState(1, True) in finger_next_states(problem, FingerState(1, False))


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
    assert set(finger_next_states(PROBLEM, FingerState(4, False))) == {
        FingerState(4, False),
        FingerState(4, True),
        *(FingerState(i, False) for i in range(4)),
    }
    assert set(finger_next_states(PROBLEM, FingerState(4, True))) == {FingerState(4, True), FingerState(4, False)}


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


def test_plan_object_states_then_fingers_rounds_a_pivot_above_the_bound() -> None:
    """On a 90° pivot about a bottom edge with one finger and 3 segments, the search rounds a plan.
    The box graph's first relaxed cost is a lower bound on the cost of every plan, so it is at
    most the best rounded cost."""
    result = plan_object_states_then_fingers(
        PROBLEM,
        num_segments=3,
        n=3,
        initial_pose=pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3)),
        initial_finger_positions=np.array([[0.0, 0.0, 0.15]]),
        target_pose=_pivot_pose(np.pi / 2),
        include_corner_states=False,
        num_sampled_paths=0,
        num_mosek_threads=1,
        num_rounding_processes=1,
        seconds_after_first_plan=0.0,
        max_seconds=60.0,
    )
    assert result.best is not None
    assert result.root.relaxed_success
    assert result.root.relaxed_cost <= result.best_cost + 1e-6


def _is_in_summed_hulls(points: list[npt.NDArray[np.float64]], wrench: npt.NDArray[np.float64]) -> bool:
    """Returns whether wrench = Σⱼ Pⱼᵀ λⱼ for some λⱼ ≥ 0 with Σ λⱼ ≤ 1, for the points Pⱼ of
    finger j, one per row."""
    prog = MathematicalProgram()
    weights = [prog.NewContinuousVariables(len(P)) for P in points]
    for P, weight in zip(points, weights):
        prog.AddBoundingBoxConstraint(0.0, 1.0, weight)
        prog.AddLinearConstraint(np.sum(weight) <= 1.0)
    prog.AddLinearEqualityConstraint(np.hstack([P.T for P in points]), wrench, np.concatenate(weights))
    return Solve(prog).is_success()


def test_summed_finger_wrench_sets_hold_every_finger_wrench() -> None:
    """In the first segment both fingers start far from the cube and are free, so the summed
    wrench set is {0}. Two fingers on faces other than the bottom face 5, at points at least the
    margin from the face's edges, with forces in their friction pyramids and every entry at most
    FORCE_COMPONENT_BOUND in absolute value, apply a summed wrench in the sum of the fingers'
    hulls of 0 and _finger_wrench_points. A force of 5 FORCE_COMPONENT_BOUND along x is not in it,
    which shows that the membership check can fail."""
    problem = dataclasses.replace(PROBLEM, num_fingers=2, contact_margin_from_face_ends=0.015)
    wrench_sets = _wrench_sets_by_segment(problem, 3, 3, np.array([[0.0, 0.0, 0.3], [0.3, 0.0, 0.05]]))
    assert all(len(points) == 0 for points in wrench_sets[0][(5,)])
    faces = [0, 1, 2, 3, 4]
    points = [_finger_wrench_points(problem, faces)] * 2
    rng = np.random.default_rng(0)
    for _ in range(100):
        wrench = np.zeros(6)
        for _ in range(2):
            normal, offset, tangents = problem.face(int(rng.choice(faces)))
            half_widths = [t @ problem.half_extents - problem.contact_margin_from_face_ends for t in tangents]
            c = offset * normal + sum((2 * rng.random() - 1) * h * t for h, t in zip(half_widths, tangents))
            normal_force = rng.random() * FORCE_COMPONENT_BOUND / 2
            mu = problem.finger_object_friction_coeff
            f = -normal_force * normal + sum((2 * rng.random() - 1) * mu * normal_force * t for t in tangents)
            f *= min(1.0, FORCE_COMPONENT_BOUND / np.max(np.abs(f)))
            wrench += np.concatenate([f, np.cross(c, f)])
        assert _is_in_summed_hulls(points, wrench)
    assert not _is_in_summed_hulls(points, np.array([5 * FORCE_COMPONENT_BOUND, 0.0, 0.0, 0.0, 0.0, 0.0]))



@pytest.mark.parametrize("final_angle_change, has_plan", [(0.0, True), (0.2, False)])
def test_graphs_have_a_path_only_to_a_target_where_the_cube_rests(final_angle_change: float, has_plan: bool) -> None:
    """Checks that, with one segment and the finger starting at (0, 0, 0.3) in the cube's frame, from
    the cube tipped by 45° on the edge of faces 0 and 5, the relaxations of plan and of
    plan_object_states solve when the target pose equals the initial pose, and raise NoPathThroughGraphsError for a
    target tipped 0.2 rad further.

    At 45° the center of mass is above the edge, so the cube rests on the edge with no finger
    force. Tipped further, a finger must hold the cube at the last knot point, where the force
    balance holds. With one segment, the finger starts free and stays free, so no pair or box set
    of the segment is feasible.
    """
    arguments: dict[str, Any] = dict(
        problem=PROBLEM,
        num_segments=1,
        n=3,
        initial_pose=_pivot_pose(np.pi / 4),
        initial_finger_positions=np.array([[0.0, 0.0, 0.3]]),
        target_pose=_pivot_pose(np.pi / 4 + final_angle_change),
        include_corner_states=False,
        num_mosek_threads=1,
    )
    expectation = contextlib.nullcontext() if has_plan else pytest.raises(NoPathThroughGraphsError)
    with expectation:
        assert plan_object_states(**arguments).relaxed_success
    with expectation:
        assert plan(**arguments, couple_contact_faces=False, num_sampled_paths=0).relaxed_success


def test_box_graph_has_the_same_cost_when_states_following_returns_every_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that the box graph of plan_object_states on a 90° pivot over 3 segments has the same
    relaxed cost as when _states_following returns every candidate state. The check also counts
    the built programs, so that it fails if _states_following leaves out no state."""
    arguments: dict[str, Any] = dict(
        problem=PROBLEM,
        num_segments=3,
        n=3,
        initial_pose=_pivot_pose(0.0),
        initial_finger_positions=np.array([[0.0, 0.0, 0.15]]),
        target_pose=_pivot_pose(np.pi / 2),
        include_corner_states=False,
        num_mosek_threads=1,
    )
    build_program = spatial_manipulation_time_expanded._object_set_nonconvex_program
    num_built = [0]

    def counting_build_program(*program_arguments: Any) -> Any:
        num_built[0] += 1
        return build_program(*program_arguments)

    monkeypatch.setattr(spatial_manipulation_time_expanded, "_object_set_nonconvex_program", counting_build_program)
    following_only = plan_object_states(**arguments)
    num_built_following_only = num_built[0]
    monkeypatch.setattr(
        spatial_manipulation_time_expanded, "_states_following", lambda previous, candidates, states: candidates
    )
    num_built[0] = 0
    full = plan_object_states(**arguments)
    assert following_only.relaxed_success and full.relaxed_success
    assert following_only.relaxed_cost == pytest.approx(full.relaxed_cost, rel=1e-6)
    assert num_built_following_only < num_built[0]
