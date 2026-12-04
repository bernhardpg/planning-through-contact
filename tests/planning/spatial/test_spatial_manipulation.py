import dataclasses

import numpy as np
import numpy.typing as npt
import pytest
from pydrake.solvers import IpoptSolver, MathematicalProgram, MosekSolver, SnoptSolver, SolverOptions
from pydrake.symbolic import Variable

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.time_expanded_graph import holds_values
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.spatial.spatial_manipulation import (
    SLIDING_WHILE_TURNING,
    DistanceToObjectCost,
    ObjectState,
    SpatialManipulationProblem,
    _add_rotation_constraints_without_implied_entries,
    _build_state_sequence_program,
    add_contact_position_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    add_finger_table_constraint,
    add_rotation_constraints,
    corners_on_table,
    corners_on_table_at_last_knot_point,
    corners_on_table_at_pose,
    distance_to_rotation,
    pose_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
)
from tests.utils import equality_jacobian, guess_from_knot_points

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
REFLECTION = np.diag([1.0, 1.0, -1.0])


@pytest.mark.parametrize(
    "state",
    [
        ObjectState(()),
        ObjectState((0, 5)),
        ObjectState((0, 2, 5)),
        ObjectState((5,), (0, -1, 0)),
        ObjectState((5,), SLIDING_WHILE_TURNING),
        ObjectState((5,), (1, 0, 0), overhang_face=0),
    ],
)
def test_object_state_from_name_inverts_name(state: ObjectState) -> None:
    """Scripts read states back from the names they write, so from_name must invert name for every
    kind of state: lifted, pivoting, on a corner, sliding, sliding while turning and overhanging."""
    assert ObjectState.from_name(state.name()) == state


@pytest.mark.parametrize("name", ["flat_5_slide", "flat_0_5"])
def test_object_state_from_name_raises_on_an_unknown_name(name: str) -> None:
    """A name that ObjectState.name does not write, such as a flat state on two faces, raises
    instead of giving a wrong state."""
    with pytest.raises(ValueError, match="not the name of an object state"):
        ObjectState.from_name(name)


@pytest.mark.parametrize("state", [FingerState(3, True), FingerState(5, False, beyond_table_edge=True)])
def test_finger_state_from_name_inverts_name(state: FingerState) -> None:
    """from_name inverts name for a finger in contact and for a free finger beyond the table's edge."""
    assert FingerState.from_name(state.name()) == state


def test_finger_state_from_name_raises_on_an_unknown_name() -> None:
    """A name that FingerState.name does not write raises instead of giving a wrong state."""
    with pytest.raises(ValueError, match="not the name of a finger state"):
        FingerState.from_name("touching_3")


def test_corners_on_faces() -> None:
    """A face of a box holds 4 corners and the edge of two adjacent faces holds 2, all on those faces."""
    bottom = PROBLEM.corners_on_faces((5,))
    edge = PROBLEM.corners_on_faces((0, 5))
    assert len(bottom) == 4 and len(edge) == 2
    assert np.allclose(PROBLEM.corners[edge][:, [0, 2]], [0.05, -0.05])


@pytest.mark.parametrize("with_forces_at_last_knot_point", [False, True])
def test_corner_state_has_one_table_force(with_forces_at_last_knot_point: bool) -> None:
    """Faces 0, 2 and 5 share one corner, +x +y −z. Resting on that corner, the box gets one table
    force at each of the first n − 1 knot points. If with_forces_at_last_knot_point, that corner is
    given as corners_on_table_at_last_knot_point, and the box also gets its table force at the last
    knot point. The knot points that knot_points_with_forces lists are those with a table force."""
    state = ObjectState((0, 2, 5))
    corner = PROBLEM.corners_on_faces(state.faces)
    assert len(corner) == 1
    assert np.allclose(PROBLEM.corners[corner[0]], [0.05, 0.05, -0.05])
    assert state.name() == "corner_0_2_5"
    variables = add_object_segment_variables(
        MathematicalProgram(), PROBLEM, state, 3, corner if with_forces_at_last_knot_point else None
    )
    has_force = [[isinstance(force[0], Variable) for force in knot] for knot in variables.table_forces]
    assert [sum(knot) for knot in has_force] == [1, 1, int(with_forces_at_last_knot_point)]
    assert has_force[0][corner[0]]
    assert list(variables.knot_points_with_forces) == [0, 1, 2][: 3 if with_forces_at_last_knot_point else 2]


def test_corners_on_table_at_pose() -> None:
    """At rest on face 5, the corners at height 0 are the 4 corners of face 5. Lifted by 1 cm, none
    is."""
    on_bottom = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
    lifted = pose_values(np.array([0.0, 0.0, 0.06]), np.eye(3))
    assert corners_on_table_at_pose(PROBLEM, on_bottom) == PROBLEM.corners_on_faces((5,))
    assert corners_on_table_at_pose(PROBLEM, lifted) == []


def test_distance_to_rotation() -> None:
    """A rotation has distance 0 to the nearest rotation, and a reflection has distance 2, since
    the nearest rotation flips the sign of one singular direction."""
    angle = 0.3
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    assert distance_to_rotation(rotation) == pytest.approx(0.0, abs=1e-12)
    assert distance_to_rotation(REFLECTION) == pytest.approx(2.0)


def test_rotation_constraints_reject_a_reflection() -> None:
    """The identity satisfies the rotation constraints, and a reflection, which is orthogonal with
    determinant −1, does not, so the constraints describe SO(3) and not O(3)."""
    prog = MathematicalProgram()
    R = prog.NewContinuousVariables(3, 3, "R")
    add_rotation_constraints(prog, R)
    assert prog.CheckSatisfied(prog.GetAllConstraints(), np.eye(3).flatten())
    assert not prog.CheckSatisfied(prog.GetAllConstraints(), REFLECTION.flatten())


def test_finger_beyond_table_edge_raises() -> None:
    """The table has no edge, so a finger state beyond it is rejected."""
    pose = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
    with pytest.raises(ValueError, match="no edge"):
        solve_state_sequence_with_snopt(
            PROBLEM,
            [ObjectState((5,))],
            [(FingerState(4, False, beyond_table_edge=True),)],
            3,
            pose,
            np.array([[0.0, 0.0, 0.15]]),
            pose,
            [],
        )


def test_two_fingers_on_one_face_raise() -> None:
    """Unless allow_fingers_on_same_face, the restriction rejects two fingers on the same face."""
    pose = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
    with pytest.raises(ValueError, match="same face"):
        solve_state_sequence_with_snopt(
            dataclasses.replace(PROBLEM, num_fingers=2),
            [ObjectState((5,))],
            [(FingerState(4, True), FingerState(4, True))],
            3,
            pose,
            np.array([[0.0, 0.0, 0.15], [0.0, 0.0, 0.15]]),
            pose,
            [],
        )
    assert dataclasses.replace(PROBLEM, allow_fingers_on_same_face=True).allows_contact_faces([4, 4])
    assert PROBLEM.allows_contact_faces([4, None, 0])


@pytest.mark.parametrize("tangent_position, is_feasible", [(0.035, True), (0.036, False)])
def test_contact_point_stays_a_margin_from_the_face_edges(tangent_position: float, is_feasible: bool) -> None:
    """With a margin of 0.015 on a face of half extent 0.05, the contact point reaches 0.035 along a
    tangent and no further."""
    problem = dataclasses.replace(PROBLEM, contact_margin_from_face_ends=0.015)
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(3, "x")
    add_contact_position_constraints(prog, problem, x, 0)
    prog.AddBoundingBoxConstraint(tangent_position, tangent_position, x[1])
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)
    assert MosekSolver().Solve(prog, solver_options=options).is_success() == is_feasible


def test_pivot_relaxation_bounds_snopt_cost() -> None:
    """On a 90° pivot of the cube about a bottom edge, the relaxation and SNOPT from its first
    moments both succeed, and SNOPT's rotations lie in SO(3). The relaxation's cost L is a lower
    bound on the cost of every feasible point, so L ≤ U for SNOPT's cost U."""
    top_face = 4
    object_states = [ObjectState((5,)), ObjectState((0, 5)), ObjectState((0,))]
    finger_states = [(FingerState(top_face, False),), (FingerState(top_face, True),), (FingerState(top_face, True),)]
    initial_pose = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
    target_pose = pose_values(
        np.array([0.1, 0.0, 0.05]), np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    )
    initial_finger_positions = np.array([[0.0, 0.0, 0.15]])
    restriction, _, _ = solve_state_sequence_restriction(
        PROBLEM,
        object_states,
        finger_states,
        3,
        initial_pose,
        initial_finger_positions,
        target_pose,
        RelaxationMethod.EQUALITY_COORDINATES,
        1,
    )
    rounded = solve_state_sequence_with_snopt(
        PROBLEM,
        object_states,
        finger_states,
        3,
        initial_pose,
        initial_finger_positions,
        target_pose,
        restriction.knot_points,
    )
    assert restriction.success and rounded.success
    assert restriction.cost <= rounded.cost + 1e-6
    assert max(distance_to_rotation(z[3:12].reshape(3, 3)) for z in rounded.knot_points) < 1e-6


def test_distance_to_object_cost_moves_the_free_finger_away_from_the_face() -> None:
    """Checks that, in the restriction of a 90° pivot whose finger starts free above the top face,
    the finger at the middle knot point of segment 0 is farther from the top face with
    DistanceToObjectCost(distance_to_object=0.1) than without it."""
    top_face = 4
    object_states = [ObjectState((5,)), ObjectState((0, 5)), ObjectState((0,))]
    finger_states = [(FingerState(top_face, False),), (FingerState(top_face, True),), (FingerState(top_face, True),)]
    initial_pose = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
    target_pose = pose_values(
        np.array([0.1, 0.0, 0.05]), np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    )

    def clearance(problem: SpatialManipulationProblem) -> float:
        restriction, _, _ = solve_state_sequence_restriction(
            problem,
            object_states,
            finger_states,
            3,
            initial_pose,
            np.array([[0.0, 0.0, 0.15]]),
            target_pose,
            RelaxationMethod.EQUALITY_COORDINATES,
            1,  # MOSEK threads
        )
        assert restriction.success
        # Knot point 1 of segment 0 is entry 1. Its finger position x follows the pose's 12 entries.
        x = restriction.knot_points[1][12:15]
        normal, offset, _ = problem.face(top_face)
        return float(normal @ x - offset - problem.finger_radius)

    without_cost = clearance(PROBLEM)
    with_cost = clearance(
        dataclasses.replace(PROBLEM, distance_to_object_cost=DistanceToObjectCost(distance_to_object=0.1))
    )
    assert with_cost > without_cost + 0.005


def _box_segment_holds(
    problem: SpatialManipulationProblem,
    state: ObjectState,
    poses: npt.NDArray[np.float64],
    table_forces: npt.NDArray[np.float64],
    finger_force: npt.NDArray[np.float64],
    finger_torque: npt.NDArray[np.float64],
    edge_values: npt.NDArray[np.float64] = np.zeros(0),
    last_table_forces: npt.NDArray[np.float64] | None = None,
) -> bool:
    """Returns whether the box's constraints of the state over a segment of len(poses) knot points
    hold at the poses, with table_forces[c] at each corner c on the table, the fingers' summed
    force and torque, and, overhanging, edge_values ordered as ObjectSegmentVariables.edge_values,
    at every knot point with forces. Forces act at the first len(poses) − 1 knot points. If
    last_table_forces is given, forces also act at the last knot point, with last_table_forces[c] at
    each corner c on the table, no finger force or torque, and edge_values."""
    prog = MathematicalProgram()
    on_table = corners_on_table(problem, state)
    variables = add_object_segment_variables(
        prog, problem, state, len(poses), None if last_table_forces is None else on_table
    )
    add_object_segment_constraints(prog, problem, state, variables)
    entries, values = [], []
    for k in range(len(poses)):
        entries += list(variables.poses[k])
        values += list(poses[k])
        is_last = k == len(poses) - 1
        if is_last and last_table_forces is None:
            continue
        for c in on_table:
            entries += list(variables.table_forces[k, c])
            values += list(last_table_forces[c] if is_last and last_table_forces is not None else table_forces[c])
        entries += list(variables.finger_forces[k]) + list(variables.finger_torques[k])
        values += [0.0] * 6 if is_last else list(finger_force) + list(finger_torque)
        if state.overhang_face is not None:
            entries += list(variables.edge_values(k))
            values += list(edge_values)
    return holds_values(prog, np.array(entries), np.array(values))


def _pushed_along_y(sign: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the poses, corner forces and finger force of the cube flat on face 5 pushed at
    constant speed along +y, at its center height, from the −y face.

    The weight m g₀ and the finger force μ_T m g₀ e_y balance the table's forces, each
    λ_c = (0, −μ_T w_c, w_c). The torque about the center is 0 when the corners with c_y = +h carry
    w = (1 + μ_T) m g₀ / 4 each and the others (1 − μ_T) m g₀ / 4, where h is the half edge, since
    the torque of the friction about x is then −μ_T h m g₀ and that of the normal forces +μ_T h m g₀.
    With sign = −1, the forces are those of a push along −y, with the poses unchanged.
    """
    poses = np.array([pose_values(np.array([0.0, 0.03 * k, 0.05]), np.eye(3)) for k in range(3)])
    mu, weight = PROBLEM.table_friction_coeff, PROBLEM.mass * PROBLEM.gravity
    forces = np.zeros((8, 3))
    for c in PROBLEM.corners_on_faces((5,)):
        w = (1 + sign * mu * np.sign(PROBLEM.corners[c][1])) * weight / 4
        forces[c] = [0.0, -sign * mu * w, w]
    finger_force = np.array([0.0, sign * mu * weight, 0.0])
    return poses, forces, finger_force


def test_a_box_pushed_along_y_meets_the_sliding_constraints() -> None:
    """The cube pushed along +y at constant speed, with Coulomb friction −μ_T λ_z e_y at every
    corner, meets the constraints of flat on face 5 sliding along +y, so the state holds this real
    motion. It meets neither those of sliding along −y, since the corners move along +y and the
    friction points the wrong way, nor those of sticking, since the corners move."""
    poses, forces, finger_force = _pushed_along_y(1.0)
    assert _box_segment_holds(PROBLEM, ObjectState((5,), (0, 1, 0)), poses, forces, finger_force, np.zeros(3))
    assert not _box_segment_holds(PROBLEM, ObjectState((5,), (0, -1, 0)), poses, forces, finger_force, np.zeros(3))
    assert not _box_segment_holds(PROBLEM, ObjectState((5,)), poses, forces, finger_force, np.zeros(3))
    _, wrong_direction_forces, wrong_finger_force = _pushed_along_y(-1.0)
    assert not _box_segment_holds(
        PROBLEM, ObjectState((5,), (0, 1, 0)), poses, wrong_direction_forces, wrong_finger_force, np.zeros(3)
    )


def test_a_sliding_box_does_not_turn() -> None:
    """Flat on face 5 and sliding along +y, a pose turned by 0.1 rad about z after a translation
    along +y breaks eᵀΔ = 0 at the corners, so a sliding state only translates."""
    poses, forces, finger_force = _pushed_along_y(1.0)
    angle = 0.1
    turned = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    poses[2] = pose_values(poses[2][:3], turned)
    assert not _box_segment_holds(PROBLEM, ObjectState((5,), (0, 1, 0)), poses, forces, finger_force, np.zeros(3))


def test_only_flat_states_slide() -> None:
    """A pivot that slides, or a flat state sliding along z, is rejected, and a sticking state keeps
    its name."""
    for state in [ObjectState((0, 5), (0, 1, 0)), ObjectState((5,), (0, 0, 1))]:
        with pytest.raises(ValueError, match="Only a state flat on one face slides"):
            _box_segment_holds(PROBLEM, state, np.zeros((2, 12)), np.zeros((8, 3)), np.zeros(3), np.zeros(3))
    assert ObjectState((5,)).name() == "flat_5"
    assert ObjectState((5,), (0, -1, 0)).name() == "flat_5_slide-y"


def _turned_while_pushed(friction_sign: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the poses of the cube flat on face 5 while it turns about z by 0.2 rad per knot
    interval and translates by 0.02 along x, and the force at each corner on the table at the first
    knot point: the normal force m g₀ / 4 and Coulomb friction μ_T m g₀ / 4 opposite to that corner's
    motion to the next knot point, or along it if friction_sign = −1."""
    poses = []
    for k in range(3):
        angle = 0.2 * k
        R = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        poses.append(pose_values(np.array([0.02 * k, 0.0, 0.05]), R))
    weight = PROBLEM.mass * PROBLEM.gravity
    forces = np.zeros((8, 3))
    for c in PROBLEM.corners_on_faces((5,)):
        corner = PROBLEM.corners[c]
        motion = (poses[1][:3] + poses[1][3:].reshape(3, 3) @ corner - poses[0][:3] - poses[0][3:].reshape(3, 3) @ corner)[:2]
        friction = -friction_sign * PROBLEM.table_friction_coeff * (weight / 4) * motion / np.linalg.norm(motion)
        forces[c] = [*friction, weight / 4]
    return np.array(poses), forces


def _balancing_finger_wrench(
    pose: npt.NDArray[np.float64], forces: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the fingers' summed force and torque in B that balance the corner forces and the
    weight at the pose."""
    R = pose[3:].reshape(3, 3)
    weight = np.array([0.0, 0.0, -PROBLEM.mass * PROBLEM.gravity])
    force = -R.T @ (forces.sum(axis=0) + weight)
    torque = -np.sum([np.cross(corner, R.T @ f) for corner, f in zip(PROBLEM.corners, forces)], axis=0)
    return force, torque


def test_a_box_turned_while_pushed_meets_the_sliding_while_turning_constraints() -> None:
    """The cube turning about z while it translates, with Coulomb friction at each corner opposite
    to that corner's own motion and the fingers' wrench that balances it, meets the constraints of
    flat on face 5 sliding while turning, so the state holds this real motion. Friction along the
    motion breaks them, and the sticking state and the state sliding along +x reject the motion,
    since the corners move and turn."""
    poses, forces = _turned_while_pushed(1.0)
    finger_force, finger_torque = _balancing_finger_wrench(poses[0], forces)
    turning = ObjectState((5,), SLIDING_WHILE_TURNING)
    assert _box_segment_holds(PROBLEM, turning, poses[:2], forces, finger_force, finger_torque)
    for state in [ObjectState((5,)), ObjectState((5,), (1, 0, 0))]:
        assert not _box_segment_holds(PROBLEM, state, poses[:2], forces, finger_force, finger_torque)
    _, wrong_forces = _turned_while_pushed(-1.0)
    wrong_force, wrong_torque = _balancing_finger_wrench(poses[0], wrong_forces)
    assert not _box_segment_holds(PROBLEM, turning, poses[:2], wrong_forces, wrong_force, wrong_torque)
    assert turning.name() == "flat_5_slide_turn"



@pytest.mark.parametrize("sliding", [(0, 1, 0), SLIDING_WHILE_TURNING])
def test_a_sliding_box_is_at_rest_at_the_last_knot_point(sliding: tuple[int, int, int]) -> None:
    """Checks that the table forces of a sliding state at the last knot point are those of a
    sticking contact.

    The cube slides flat on face 5 along +y, or while it turns, from knot point 0 to 1, and is at
    rest at knot point 1 with no finger force, held up by m g₀ / 4 at each corner on the table and no
    friction. This meets the constraints, though friction of a sliding contact has magnitude
    μ_T λ_z. Without forces at the last knot point, the same forces at knot point 0 break them."""
    if sliding == SLIDING_WHILE_TURNING:
        poses, forces = _turned_while_pushed(1.0)
        finger_force, finger_torque = _balancing_finger_wrench(poses[0], forces)
    else:
        poses, forces, finger_force = _pushed_along_y(1.0)
        finger_torque = np.zeros(3)
    state = ObjectState((5,), sliding)
    at_rest = np.zeros((8, 3))
    at_rest[PROBLEM.corners_on_faces((5,))] = [0.0, 0.0, PROBLEM.mass * PROBLEM.gravity / 4]
    assert _box_segment_holds(PROBLEM, state, poses[:2], forces, finger_force, finger_torque, last_table_forces=at_rest)
    assert not _box_segment_holds(PROBLEM, state, poses[:2], at_rest, np.zeros(3), np.zeros(3))


TABLE_EDGE_X = 0.08
EDGE_PROBLEM = dataclasses.replace(PROBLEM, table_edge_x=TABLE_EDGE_X)


def _overhang_values(p_x: float, s: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the pose, corner forces and edge values of the cube flat on face 5 with its center
    at x = p_x, at rest with no finger, overhanging the edge x_e = 0.08 with face 0.

    The table holds the cube up at the corners on the table, at x = p_x − h, with w_n / 2 each, and
    at the two crossing points, at x = x_e, with w_e / 2 each, where h = 0.05 is the half edge. The
    torque about the center is 0 when w_n (p_x − h − p_x) + w_e (x_e − p_x) = 0, and
    w_n + w_e = m g₀. The crossing points are at s along the edges from the corners on the table.
    """
    h, x_e = 0.05, TABLE_EDGE_X
    weight = PROBLEM.mass * PROBLEM.gravity
    w_e = weight * h / (h + x_e - p_x)
    w_n = weight - w_e
    pose = pose_values(np.array([p_x, 0.0, h]), np.eye(3))
    state = ObjectState((5,), overhang_face=0)
    forces = np.zeros((8, 3))
    for c in corners_on_table(EDGE_PROBLEM, state):
        forces[c] = [0.0, 0.0, w_n / 2]
    edge_force = np.array([0.0, 0.0, w_e / 2])
    edge_values = np.concatenate([[s, s], edge_force, edge_force, edge_force, edge_force])
    return pose, forces, edge_values


def test_a_box_at_rest_overhanging_the_edge_meets_the_overhang_constraints() -> None:
    """The cube at rest with its center 0.07 along x, overhanging the edge at 0.08 with face 0,
    held up at its corners on the table and where the edge crosses its bottom face, meets the
    constraints of flat on face 5 overhanging with face 0. The crossing point at s = 0.6 is at
    x = 0.07 − 0.05 + 0.6 · 0.1 = 0.08. Moved to s = 0.5 it is off the edge, and the same forces at
    a box that does not reach past the edge break the constraints too."""
    state = ObjectState((5,), overhang_face=0)
    pose, forces, edge_values = _overhang_values(0.07, 0.6)
    assert _box_segment_holds(EDGE_PROBLEM, state, np.array([pose, pose]), forces, np.zeros(3), np.zeros(3), edge_values)
    _, _, off_edge = _overhang_values(0.07, 0.5)
    assert not _box_segment_holds(EDGE_PROBLEM, state, np.array([pose, pose]), forces, np.zeros(3), np.zeros(3), off_edge)
    on_table_pose = pose_values(np.array([0.02, 0.0, 0.05]), np.eye(3))
    assert not _box_segment_holds(
        EDGE_PROBLEM, state, np.array([on_table_pose, on_table_pose]), forces, np.zeros(3), np.zeros(3), edge_values
    )
    assert state.name() == "flat_5_overhang_0"


def test_corners_on_table_at_last_knot_point_of_an_overhanging_target() -> None:
    """The cube at rest with its center at x = 0.07 overhangs the edge at 0.08 with face 0. Its two
    corners on the table carry forces at the last knot point when the state overhangs. In a state
    that does not overhang, such as pivoting on the edge of faces 1 and 5, no forces act there, as
    the state has no forces where the edge crosses the bottom face."""
    pose = pose_values(np.array([0.07, 0.0, 0.05]), np.eye(3))
    near = EDGE_PROBLEM.corners_on_faces((1, 5))
    overhang = ObjectState((5,), overhang_face=0)
    assert corners_on_table_at_last_knot_point(EDGE_PROBLEM, overhang, pose) == near
    assert corners_on_table_at_last_knot_point(EDGE_PROBLEM, ObjectState((1, 5)), pose) is None
    on_table = pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3))
    assert corners_on_table_at_last_knot_point(EDGE_PROBLEM, ObjectState((5,)), on_table) == PROBLEM.corners_on_faces((5,))


def test_overhang_needs_a_table_edge() -> None:
    """A state that overhangs is rejected when the table has no edge."""
    with pytest.raises(ValueError, match="needs a table edge"):
        _box_segment_holds(PROBLEM, ObjectState((5,), overhang_face=0), np.zeros((2, 12)), np.zeros((8, 3)), np.zeros(3), np.zeros(3))


def test_a_lifted_box_has_no_table_forces_and_stays_above_the_table() -> None:
    """Lifted, a box turned by 0.3 rad about x and held by the fingers alone, with F = −Rᵀ m g, meets
    the constraints, and the same box lowered so that a corner is below the table top does not."""
    angle = 0.3
    R = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    finger_force = -R.T @ np.array([0.0, 0.0, -PROBLEM.mass * PROBLEM.gravity])
    lifted = ObjectState(())
    assert corners_on_table(EDGE_PROBLEM, lifted) == []
    high = pose_values(np.array([0.1, 0.0, 0.2]), R)
    low = pose_values(np.array([0.1, 0.0, 0.05]), R)
    assert _box_segment_holds(EDGE_PROBLEM, lifted, np.array([high, high]), np.zeros((8, 3)), finger_force, np.zeros(3))
    assert not _box_segment_holds(EDGE_PROBLEM, lifted, np.array([low, low]), np.zeros((8, 3)), finger_force, np.zeros(3))
    assert lifted.name() == "lifted"


@pytest.mark.parametrize("finger_x, is_feasible", [(0.095, True), (0.094, False)])
def test_finger_beyond_the_edge_stays_a_radius_past_it(finger_x: float, is_feasible: bool) -> None:
    """Beyond the edge at 0.08, a finger of radius 0.015 below the table top has its center at
    x ≥ 0.095 and no closer."""
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(3, "x")
    # Drake's type stubs reject arrays of Variable and float arrays where they accept them at run time.
    add_finger_table_constraint(prog, EDGE_PROBLEM, pose_values(np.zeros(3), np.eye(3)), x, beyond_table_edge=True)  # pyright: ignore[reportArgumentType]
    values = np.array([finger_x, 0.0, -0.05], dtype=np.float64)
    assert all(prog.CheckSatisfied(c, values) for c in prog.GetAllConstraints()) == is_feasible  # pyright: ignore[reportCallIssue, reportArgumentType]


@pytest.mark.parametrize("final_angle_change, is_feasible", [(0.0, True), (0.2, False)])
def test_restriction_holds_the_force_balance_at_the_last_knot_point(
    final_angle_change: float, is_feasible: bool
) -> None:
    """Checks that the restriction holds the force balance at the plan's last knot point.

    In one segment, the cube pivots on the edge of faces 0 and 5 with the finger free, so no finger
    force acts. It starts tipped by 45° about y, where its center of mass is above the edge, so the
    table forces at the edge's corners balance the weight. It ends tipped by 45° plus
    final_angle_change. At 45° it rests at every knot point. Tipped further, the weight has a torque
    about the edge that no force balances at the last knot point, so the restriction is infeasible.
    """

    def pose_on_edge(angle: float) -> npt.NDArray[np.float64]:
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return pose_values(np.array([0.05, 0.0, 0.0]) - R @ np.array([0.05, 0.0, -0.05]), R)

    restriction, _, _ = solve_state_sequence_restriction(
        PROBLEM,
        [ObjectState((0, 5))],
        [(FingerState(4, False),)],
        n=3,
        initial_pose=pose_on_edge(np.pi / 4),
        initial_finger_positions=np.array([[0.0, 0.0, 0.2]]),
        target_pose=pose_on_edge(np.pi / 4 + final_angle_change),
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        num_mosek_threads=1,
    )
    assert restriction.success == is_feasible


def _pivot_by_90_degrees() -> tuple[
    tuple[
        SpatialManipulationProblem,
        list[ObjectState],
        list[tuple[FingerState, ...]],
        int,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
    list[npt.NDArray[np.float64]],
]:
    """Returns the arguments of solve_state_sequence_with_snopt before initial_guess for a 90° pivot
    of the cube about a bottom edge, with the finger free above the top face and then on it. Also
    returns the first moments of the restriction of that sequence."""
    top_face = 4
    arguments = (
        PROBLEM,
        [ObjectState((5,)), ObjectState((0, 5)), ObjectState((0,))],
        [(FingerState(top_face, False),), (FingerState(top_face, True),), (FingerState(top_face, True),)],
        3,
        pose_values(np.array([0.0, 0.0, 0.05]), np.eye(3)),
        np.array([[0.0, 0.0, 0.15]]),
        pose_values(np.array([0.1, 0.0, 0.05]), np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])),
    )
    restriction, _, _ = solve_state_sequence_restriction(*arguments, RelaxationMethod.EQUALITY_COORDINATES, 1)
    assert restriction.success
    return arguments, restriction.knot_points




def test_rotation_constraints_without_implied_entries_describe_so3() -> None:
    """Checks that, with all entries, the constraints hold at the identity and not at a reflection or at a
    scaled rotation. A reflection has det R = −1 and a scaled rotation has RᵀR ≠ I, so each breaks
    one of the two kinds of constraint."""
    prog = MathematicalProgram()
    R = prog.NewContinuousVariables(3, 3, "R")
    # Drake's type stubs reject arrays of Variable and float arrays where they accept them at run time.
    _add_rotation_constraints_without_implied_entries(prog, R, None, None)  # pyright: ignore[reportArgumentType]
    constraints = prog.GetAllConstraints()
    assert prog.CheckSatisfied(constraints, np.eye(3).flatten())  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert not prog.CheckSatisfied(constraints, REFLECTION.flatten())  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert not prog.CheckSatisfied(constraints, 1.1 * np.eye(3).flatten())  # pyright: ignore[reportCallIssue, reportArgumentType]


def test_rounding_program_without_redundant_equalities_has_independent_rows_and_the_same_solutions() -> None:
    """Checks three things for the 90° pivot.

    - The rounding program without redundant equalities has fewer equality rows than the full
      program.
    - Its equality rows have linearly independent gradients at the solutions of SNOPT and Ipopt.
    - Every constraint of the full program, the omitted equalities among them, holds at those
      solutions, so the solutions are feasible for the full program."""
    arguments, knot_points = _pivot_by_90_degrees()
    full, _, full_entries = _build_state_sequence_program(*arguments)
    reduced, _, entries = _build_state_sequence_program(*arguments, omit_redundant_equalities=True)
    guess = guess_from_knot_points(reduced, entries, knot_points)
    assert len(equality_jacobian(reduced, guess)) < len(equality_jacobian(full, guess_from_knot_points(full, full_entries, knot_points)))
    for solver in [SnoptSolver(), IpoptSolver()]:
        result = solver.Solve(reduced, guess)
        assert result.is_success()
        jacobian = equality_jacobian(reduced, result.GetSolution())
        assert np.linalg.matrix_rank(jacobian, tol=1e-9 * np.linalg.norm(jacobian, 2)) == len(jacobian)
        # Both programs add their variables in the same order, so a value of the variables of the
        # program without redundant equalities is one of the full program's. Drake's type stubs
        # reject a list of bindings and a float array where they accept them at run time.
        assert full.CheckSatisfied(full.GetAllConstraints(), result.GetSolution(), 1e-6)  # pyright: ignore[reportCallIssue, reportArgumentType]


def test_rounding_with_options_off_is_snopt_on_the_full_program() -> None:
    """Checks that, with both options off, the rounding runs SNOPT alone, on the program that
    _build_state_sequence_program builds without omit_redundant_equalities, from the restriction's
    first moments."""
    arguments, knot_points = _pivot_by_90_degrees()
    rounded = solve_state_sequence_with_snopt(
        *arguments, knot_points, omit_redundant_equalities=False, with_ipopt=False
    )
    full, _, entries = _build_state_sequence_program(*arguments)
    # Drake's type stubs reject float arrays where they accept them at run time.
    result = SnoptSolver().Solve(full, guess_from_knot_points(full, entries, knot_points))  # pyright: ignore[reportArgumentType]
    assert rounded.solver == "SNOPT" and [run.solver for run in rounded.solver_runs] == ["SNOPT"]
    assert rounded.success == result.is_success() and rounded.cost == result.get_optimal_cost()


def test_rounding_with_both_solvers_keeps_the_cheaper_plan() -> None:
    """Checks that the rounding runs SNOPT and Ipopt, and that its plan has the lowest cost among
    the runs that succeed and is from the solver of that run."""
    arguments, knot_points = _pivot_by_90_degrees()
    rounded = solve_state_sequence_with_snopt(*arguments, knot_points)
    runs = rounded.solver_runs
    assert [run.solver for run in runs] == ["SNOPT", "Ipopt"]
    best = min((run for run in runs if run.success), key=lambda run: run.cost)
    assert rounded.success and rounded.cost == best.cost and rounded.solver == best.solver
    assert rounded.wall_time == pytest.approx(sum(run.wall_time for run in runs))
