import dataclasses

import numpy as np
import numpy.typing as npt
import pytest

from pydrake.solvers import IpoptSolver, MathematicalProgram, SnoptSolver

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    JAW_SIGNS,
    Hand,
    ObjectState,
    ParallelJawGripper,
    RelaxationMethod,
    RestrictionSolution,
    RoundingOptions,
    RoundingSolution,
    TableContact,
    TwoLinkArm,
    VerticalPlaneProblem,
    _build_state_sequence_program,
    add_arm_constraints,
    add_finger_positions_in_world,
    add_jaw_constraints,
    add_object_segment_constraints,
    add_object_segment_variables,
    arm_angle_values_from_inverse_kinematics,
    arm_inverse_kinematics,
    corners_on_table_at_pose,
    jaw_tip_in_world,
    point_in_world,
    pose_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
    solve_with_snopt_and_ipopt,
)
from tests.utils import equality_jacobian, guess_from_knot_points

ARM = TwoLinkArm(base=(-0.2, 0.0), link_lengths=(0.25, 0.25), elbow_sign=-1)
ARM_WITH_JOINT_LIMITS = dataclasses.replace(
    ARM, elbow_angle_margin=np.radians(10), shoulder_angle_range=(0.0, np.radians(120))
)
# An arm whose base is the center of HAND, which starts level above the box's left end.
ARM_ON_HAND = TwoLinkArm(base=(0.0, 0.0), link_lengths=(0.25, 0.25), elbow_sign=-1)
HAND = Hand(
    width=0.2,
    height=0.04,
    initial_pose=PlanarPose(-0.1, 0.35, 0.0),
    displacement_weight=100.0,
    initial_pose_weight=100.0,
)


# TODO: Move the box problem to a module that both the tests and the scripts import.
def _box() -> VerticalPlaneProblem:
    """Returns a 0.2 x 0.1 m box of mass 0.1 kg with one finger and a table with no edge.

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
        contact_margin_from_face_ends=0.015,
        finger_object_friction_coeff=0.5,
        workspace_half_width=0.5,
        object_displacement_weight=100.0,
        rotation_change_weight=100.0,
        finger_displacement_weight=10.0,
        force_weight=1.0,
        table_force_weight=0.1,
    )


def _solve_restriction_of_pivot_with_one_finger(
    problem: VerticalPlaneProblem, num_mosek_threads: int
) -> RestrictionSolution:
    """Solves the restriction of the one-finger pivot with 3 knot points per segment.

    - Segments 1 and 2: the box lies flat on face 3. The finger is free beside face 2, then
      beside face 1.
    - Segments 3 to 5: the box pivots on corner 0, and the finger is in contact with face 1.
    - Segment 6: the box lies flat on face 0, and the finger stays in contact with face 1.
    """
    flat = ObjectState(TableContact.FLAT, 3, 0)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    return solve_state_sequence_restriction(
        problem,
        [flat, flat, pivot, pivot, pivot, ObjectState(TableContact.FLAT, 0, 0)],
        [
            (FingerState(2, False),),
            (FingerState(1, False),),
            (FingerState(1, True),),
            (FingerState(1, True),),
            (FingerState(1, True),),
            (FingerState(1, True),),
        ],
        3,  # knot points per segment
        np.array([0.0, 0.05, 1.0, 0.0]),
        np.array([[-0.2, 0.0]]),
        np.array([0.15, 0.1, np.cos(-np.pi / 2), np.sin(-np.pi / 2)]),
        RelaxationMethod.EQUALITY_COORDINATES,
        num_mosek_threads,
    )


def test_restriction_of_pivot_with_one_finger_has_the_bound_without_presolve() -> None:
    """Checks that the restriction of _solve_restriction_of_pivot_with_one_finger, with the contact
    point allowed at the ends of the face, gives the cost L = 55.620 that MOSEK finds without
    presolve.

    With presolve, MOSEK reports L = 55.431 as optimal. That is below the optimal cost 55.620, so
    the point MOSEK returns violates the constraints. This test fails if presolve is on.
    """
    restriction = _solve_restriction_of_pivot_with_one_finger(
        dataclasses.replace(_box(), contact_margin_from_face_ends=0.0), num_mosek_threads=2
    )
    assert restriction.success
    np.testing.assert_allclose(restriction.cost, 55.620, atol=1e-2)


def test_restriction_of_pivot_pushed_only_on_the_left_face_is_infeasible() -> None:
    """Checks that the restriction is infeasible when the finger on the left face slides the box
    on face 3 and then pivots the box on corner 0, pushed only by that finger.

    At the first knot point of the pivot, the box still lies flat, with its center of mass 0.1 m
    beside corner 0. Let (f_x, f_z) be the finger's force at the left face's top end, and
    m g₀ = 0.981 N the weight. The torques about corner 0 balance only if

        0.1 f_x + 0.2 f_z ≥ 0.1 m g₀.

    The finger's friction cone gives f_z ≤ 0.5 f_x, and the corner sticks only if
    f_x ≤ 0.5 (m g₀ − f_z). These give f_z ≤ 0.196 and 0.1 f_x + 0.2 f_z ≤ 0.079 < 0.098.

    NOTE: Without the constraints of add_orientation_of_face_on_table, the restriction is feasible
    with cost 44.28. The relaxation's value of cos θ at that knot point can then be below 1, so the
    box need not lie flat there.
    """
    flat = ObjectState(TableContact.FLAT, 3, 0)
    slide = ObjectState(TableContact.FLAT, 3, 1)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    restriction = solve_state_sequence_restriction(
        _box(),
        [flat, slide, pivot, pivot, pivot],
        [(FingerState(2, False),)] + [(FingerState(2, True),)] * 4,
        3,  # knot points per segment
        np.array([0.0, 0.05, 1.0, 0.0]),
        np.array([[-0.2, 0.0]]),
        np.array([0.17, 0.1, np.cos(-np.pi / 2), np.sin(-np.pi / 2)]),
        RelaxationMethod.EQUALITY_COORDINATES,
        2,  # MOSEK threads
    )
    assert not restriction.success


def test_contact_point_stays_the_margin_from_the_face_ends() -> None:
    """Checks that, in the restriction of _solve_restriction_of_pivot_with_one_finger, the contact
    point on face 1 is at least the margin m = r from both ends of the face at every knot point of
    the pivot, and that the constraint is active: the contact point is at distance m from an end.
    """
    problem = _box()
    n = 3
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    assert restriction.success
    start, end, normal = problem.face(1)
    margin = problem.contact_margin_from_face_ends
    for knot_point in restriction.knot_points[2 * n :]:
        contact_point = knot_point[4:6] - problem.finger_radius * normal
        distances = [np.linalg.norm(contact_point - start), np.linalg.norm(contact_point - end)]
        assert min(distances) >= margin - 1e-4
        np.testing.assert_allclose(min(distances), margin, atol=1e-4)


def test_restriction_rejects_two_fingers_on_the_same_face() -> None:
    """Checks that solve_state_sequence_restriction raises ValueError for a segment in which both
    fingers are in contact with face 1."""
    flat = ObjectState(TableContact.FLAT, 3, 0)
    with pytest.raises(ValueError, match="Two fingers are in contact with the same face"):
        solve_state_sequence_restriction(
            dataclasses.replace(_box(), num_fingers=2),
            [flat],
            [(FingerState(1, True), FingerState(1, True))],
            3,  # knot points per segment
            np.array([0.0, 0.05, 1.0, 0.0]),
            np.array([[0.0, 0.065], [0.0, 0.065]]),
            np.array([0.0, 0.05, 1.0, 0.0]),
            RelaxationMethod.EQUALITY_COORDINATES,
            1,  # MOSEK threads
        )


@pytest.mark.parametrize("final_angle_change, is_feasible", [(0.0, True), (-0.2, False)])
def test_restriction_holds_the_force_balance_at_the_last_knot_point(
    final_angle_change: float, is_feasible: bool
) -> None:
    """Checks that the restriction holds the force balance at the plan's last knot point.

    In one segment, the box pivots on corner 0 with the finger free, so no finger force acts. It
    starts at θ₀ = −arctan 2, where its center of mass is above corner 0, so the table force at
    corner 0 balances the weight. It ends at θ₀ + final_angle_change. At θ₀ it rests at every knot
    point. Tipped further, the weight has a torque about corner 0 that no force balances at the
    last knot point, so the restriction is infeasible.
    """
    problem = _box()
    corner = problem.object_vertices[0]

    def pose_on_corner_0(angle: float) -> npt.NDArray[np.float64]:
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        return np.array([*(-R @ corner), np.cos(angle), np.sin(angle)])

    balanced_angle = -np.arctan(2.0)
    restriction = solve_state_sequence_restriction(
        problem,
        [ObjectState(TableContact.PIVOT, 0, 0)],
        [(FingerState(1, False),)],
        3,  # knot points per segment
        pose_on_corner_0(balanced_angle),
        np.array([[0.0, 0.2]]),
        pose_on_corner_0(balanced_angle + final_angle_change),
        RelaxationMethod.EQUALITY_COORDINATES,
        1,  # MOSEK threads
    )
    assert restriction.success == is_feasible


def test_plan_ending_in_a_pivot_rests_on_both_corners_of_the_target_face() -> None:
    """Checks that a plan ending in the pivot state rests the box on every corner that touches the
    table at the target pose.

    The box pivots on corner 0 by −90° onto face 0, with the finger in contact with face 1 at one
    point fixed in the box's frame B through the three pivot segments, and the plan ends in the
    pivot state. At the target pose, corners 0 and 1 are at height 0. Without a table force at
    corner 1, the finger has to hold the box at the last knot point. To hold the box, the contact
    point's x-coordinate in B must be at most 0.025. To start the pivot, that x-coordinate must be
    above 0.05. So without a table force at corner 1, no plan exists. With it, SNOPT finds a plan
    in which corner 1 carries a normal force above 0.1.
    """
    problem = _box()
    flat = ObjectState(TableContact.FLAT, 3, 0)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    arguments = (
        problem,
        [flat, flat, pivot, pivot, pivot],
        [
            (FingerState(2, False),),
            (FingerState(1, False),),
            (FingerState(1, True),),
            (FingerState(1, True),),
            (FingerState(1, True),),
        ],
        3,  # knot points per segment
        np.array([0.0, 0.05, 1.0, 0.0]),
        np.array([[-0.2, 0.0]]),
        np.array([0.15, 0.1, 0.0, -1.0]),
    )
    restriction = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, 1  # MOSEK threads
    )
    rounded = solve_state_sequence_with_snopt(*arguments, restriction.knot_points)
    assert restriction.success and rounded.success
    # The last knot point holds (p, cos θ, sin θ, x, f, λ₀, …, λ₃), where λ꜀ = (λₜ, λₙ) holds the
    # tangential and normal table force at corner c. So entry 11 is λ_n of corner 1.
    corner_1_normal_force = rounded.knot_points[-1][11]
    assert corner_1_normal_force > 0.1


def test_corners_on_table_at_pose() -> None:
    """Checks that, flat on face 3 at x = 0, corners 3 and 0 are on the table, at x = −0.1 and
    x = 0.1. With the table's edge at x = 0, only corner 3 is on the table. Lifted by 1 cm, no
    corner is."""
    flat = np.array([0.0, 0.05, 1.0, 0.0])
    lifted = np.array([0.0, 0.06, 1.0, 0.0])
    assert corners_on_table_at_pose(_box(), flat) == [0, 3]
    assert corners_on_table_at_pose(dataclasses.replace(_box(), table_edge_x=0.0), flat) == [3]
    assert corners_on_table_at_pose(_box(), lifted) == []


_ARM_AT_ORIGIN = TwoLinkArm((0.0, 0.0), (0.2, 0.2), -1)


def _arm_angle_values(
    link_angles: tuple[float, float], hand_angle: float = 0.0
) -> list[float]:
    """Returns (c₁, s₁, c₂, s₂, cos q₁, sin q₁, cos q₂, sin q₂) for link angles (φ₁, φ₂) from W's x
    axis and a hand at angle ψ, with q₁ = φ₁ − ψ and q₂ = φ₂ − φ₁."""
    phi_1, phi_2 = link_angles
    angles = [phi_1, phi_2, phi_1 - hand_angle, phi_2 - phi_1]
    return [value for angle in angles for value in (np.cos(angle), np.sin(angle))]


def _is_satisfied(
    prog: MathematicalProgram, values: dict, constraints: list | None = None
) -> bool:
    """Returns whether the point with the given values of the variables of prog, and 0 for every
    other variable, meets every constraint in constraints to 1e-9. constraints defaults to every
    constraint of prog."""
    point = np.zeros(prog.num_vars())
    # Drake's stubs type these arrays as arrays whose shape is float64, which no array matches.
    for variable, value in values.items():
        prog.SetDecisionVariableValueInVector(
            variable, value, point  # pyright: ignore[reportArgumentType]
        )
    return prog.CheckSatisfied(  # pyright: ignore[reportCallIssue]
        prog.GetAllConstraints() if constraints is None else constraints,
        point,  # pyright: ignore[reportArgumentType]
        tol=1e-9,
    )


@pytest.mark.parametrize(
    "arm, link_angles, is_satisfied",
    [
        (_ARM_AT_ORIGIN, (np.pi / 2, 0.0), True),
        (_ARM_AT_ORIGIN, (0.0, np.pi / 2), False),
        (dataclasses.replace(_ARM_AT_ORIGIN, elbow_angle_margin=np.pi / 4), (np.pi / 2, 0.0), True),
        (dataclasses.replace(_ARM_AT_ORIGIN, elbow_angle_margin=np.pi / 4), (0.3, 0.0), False),
        (dataclasses.replace(_ARM_AT_ORIGIN, shoulder_angle_range=(1.0, 2.0)), (np.pi / 2, 0.0), True),
        (
            dataclasses.replace(_ARM_AT_ORIGIN, shoulder_angle_range=(-1.0, 1.0)),
            (np.pi / 2, 0.0),
            False,
        ),
    ],
)
def test_arm_constraints_hold_only_with_the_joint_angles_in_their_ranges(
    arm: TwoLinkArm, link_angles: tuple[float, float], is_satisfied: bool
) -> None:
    """The arm has its base at 0, links of 0.2 m and elbow_sign = −1, so its elbow angle q₂ must be
    in [−π + ε, −ε], where ε is elbow_angle_margin. The link angles (φ₁, φ₂) are from W's x axis,
    with q₁ = φ₁ and q₂ = φ₂ − φ₁, and the finger is at the tip. Every case keeps the elbow at or
    above the table, so it breaks a constraint only when a joint angle is out of its range.

    - (90°, 0°) has q₁ = 90° and q₂ = −90°, which every range holds except the shoulder range
      [−1, 1] rad.
    - (0°, 90°) has q₂ = 90°, an elbow bent backwards.
    - (0.3 rad, 0°) has q₂ = −0.3 rad, outside [−135°, −45°].
    """
    prog = MathematicalProgram()
    pose = np.asarray(prog.NewContinuousVariables(4, "pose"), dtype=object)
    x = np.asarray(prog.NewContinuousVariables(2, "x"), dtype=object)
    angles = add_arm_constraints(prog, arm, point_in_world(pose, x))
    phi_1, phi_2 = link_angles
    tip = 0.2 * np.array([np.cos(phi_1) + np.cos(phi_2), np.sin(phi_1) + np.sin(phi_2)])
    values = {
        **dict(zip(pose, [tip[0], tip[1] - 0.1, 1.0, 0.0])),
        **dict(zip(x, [0.0, 0.1])),
        **dict(zip(angles, _arm_angle_values(link_angles))),
    }
    assert _is_satisfied(prog, values) == is_satisfied


@pytest.mark.parametrize("arm", [ARM, ARM_WITH_JOINT_LIMITS])
def test_restriction_of_pivot_with_arm_puts_the_tip_at_the_finger(arm: TwoLinkArm) -> None:
    """Checks that the restriction of _solve_restriction_of_pivot_with_one_finger with an arm, with
    and without a margin on the elbow angle and a shoulder angle range, is feasible, and that at
    every knot point its first moments put the arm's tip, b + l₁ (c₁, s₁) + l₂ (c₂, s₂), at the
    finger's position p + R x in the world frame. The tip equality is bilinear in the pose and x,
    so its first moments meet it only when the relaxation is tight there."""
    problem = dataclasses.replace(_box(), arms=(arm,))
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    assert restriction.success
    l_1, l_2 = arm.link_lengths
    for knot_point in restriction.knot_points:
        p, cos_th, sin_th, x = knot_point[:2], knot_point[2], knot_point[3], knot_point[4:6]
        c_1, s_1, c_2, s_2 = knot_point[-8:-4]
        R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
        tip = np.array(arm.base) + l_1 * np.array([c_1, s_1]) + l_2 * np.array([c_2, s_2])
        np.testing.assert_allclose(tip, p + R @ x, atol=1e-4)


def test_problem_rejects_a_number_of_arms_other_than_the_number_of_fingers() -> None:
    """Checks that a problem with one finger and two arms raises ValueError."""
    with pytest.raises(ValueError, match="arms has 2 arms, and the problem has 1 fingers"):
        dataclasses.replace(_box(), arms=(ARM, ARM))


def test_arm_rejects_an_elbow_sign_other_than_plus_or_minus_one() -> None:
    """Checks that elbow_sign = 0 raises ValueError, since it would drop the constraint on the side
    to which the elbow bends."""
    with pytest.raises(ValueError, match="elbow_sign is 0"):
        TwoLinkArm(base=(0.0, 0.0), link_lengths=(0.2, 0.2), elbow_sign=0)


@pytest.mark.parametrize(
    "margin_and_range, message",
    [
        ((np.pi / 2, None), "elbow_angle_margin is"),
        ((-0.1, None), "elbow_angle_margin is"),
        ((0.0, (1.0, 0.0)), "shoulder_angle_range is"),
        ((0.0, (0.0, 2 * np.pi)), "shoulder_angle_range is"),
    ],
)
def test_arm_rejects_joint_angle_ranges_out_of_bounds(
    margin_and_range: tuple[float, tuple[float, float] | None], message: str
) -> None:
    """Checks that an elbow_angle_margin outside [0, pi / 2), or a shoulder_angle_range
    (lower, upper) with upper - lower outside [0, 2 pi), raises ValueError."""
    margin, shoulder_angle_range = margin_and_range
    with pytest.raises(ValueError, match=message):
        TwoLinkArm(
            base=(0.0, 0.0),
            link_lengths=(0.2, 0.2),
            elbow_sign=1,
            elbow_angle_margin=margin,
            shoulder_angle_range=shoulder_angle_range,
        )


@pytest.mark.parametrize("hand_angle, is_satisfied", [(np.pi / 2, True), (0.0, False)])
def test_arm_constraints_with_a_hand_put_the_base_on_the_hand(
    hand_angle: float, is_satisfied: bool
) -> None:
    """The hand's center is h = (0.1, 0.3), the arm's base is β = (0.1, 0) in the hand's frame, and
    link 1 points down and link 2 right, each 0.2 m long, with elbow_sign = 1. The finger is at
    (0.3, 0.2).

    - With ψ = 90°, the base is at h + R(ψ) β = (0.1, 0.4), the elbow at (0.1, 0.2) and the tip at
      the finger, so every constraint holds.
    - With ψ = 0, the base is at (0.2, 0.3) and the tip at (0.4, 0.1), so the tip constraint fails.
    """
    arm = TwoLinkArm(base=(0.1, 0.0), link_lengths=(0.2, 0.2), elbow_sign=1)
    prog = MathematicalProgram()
    pose = np.asarray(prog.NewContinuousVariables(4, "pose"), dtype=object)
    x = np.asarray(prog.NewContinuousVariables(2, "x"), dtype=object)
    hand_pose = np.asarray(prog.NewContinuousVariables(4, "hand"), dtype=object)
    angles = add_arm_constraints(prog, arm, point_in_world(pose, x), hand_pose)
    values = {
        **dict(zip(pose, [0.3, 0.1, 1.0, 0.0])),
        **dict(zip(x, [0.0, 0.1])),
        **dict(zip(hand_pose, [0.1, 0.3, np.cos(hand_angle), np.sin(hand_angle)])),
        **dict(zip(angles, _arm_angle_values((-np.pi / 2, 0.0), hand_angle))),
    }
    assert _is_satisfied(prog, values) == is_satisfied


def test_restriction_of_pivot_with_hand_puts_the_tip_at_the_finger() -> None:
    """Checks that the restriction of _solve_restriction_of_pivot_with_one_finger with an arm on a
    hand is feasible, and that its first moments

    - keep the hand at its initial pose at the first knot point
    - put the arm's tip h + R(ψ) β + l₁ (c₁, s₁) + l₂ (c₂, s₂) at the finger's position p + R x
      in the world frame at every knot point

    where (h, cos ψ, sin ψ) is the hand's pose, R(ψ) the rotation by ψ and β the arm's base in the
    hand's frame. The tip equality is linear in the hand's pose and bilinear in the object's pose
    and x. So the restriction's first moments meet the tip equality only where the relaxation is
    tight."""
    problem = dataclasses.replace(_box(), arms=(ARM_ON_HAND,), hand=HAND)
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    assert restriction.success
    l_1, l_2 = ARM_ON_HAND.link_lengths
    first_hand_pose = restriction.knot_points[0][-12:-8]
    np.testing.assert_allclose(first_hand_pose, [-0.1, 0.35, 1.0, 0.0], atol=1e-6)
    for knot_point in restriction.knot_points:
        p, cos_th, sin_th, x = knot_point[:2], knot_point[2], knot_point[3], knot_point[4:6]
        h, cos_psi, sin_psi = knot_point[-12:-10], knot_point[-10], knot_point[-9]
        c_1, s_1, c_2, s_2 = knot_point[-8:-4]
        R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
        R_hand = np.array([[cos_psi, -sin_psi], [sin_psi, cos_psi]])
        base = h + R_hand @ np.array(ARM_ON_HAND.base)
        tip = base + l_1 * np.array([c_1, s_1]) + l_2 * np.array([c_2, s_2])
        np.testing.assert_allclose(tip, p + R @ x, atol=1e-4)


def test_problem_rejects_a_hand_without_arms() -> None:
    """Checks that a problem with a hand and no arms raises ValueError, since the hand only holds
    the arms' bases."""
    with pytest.raises(ValueError, match="A problem with a hand needs arms"):
        dataclasses.replace(_box(), hand=HAND)


@pytest.mark.parametrize("finger_W, is_satisfied", [((0.3, 0.2), True), ((0.2, 0.2), False)])
def test_finger_positions_in_world_are_the_finger_positions_in_w(
    finger_W: tuple[float, float], is_satisfied: bool
) -> None:
    """With the object at p = (0.3, 0.1), turned by 90°, and the finger at x = (0.1, 0) in the
    object's frame, the finger is at p + R x = (0.3, 0.2) in W. The constraints of
    add_finger_positions_in_world hold for w = (0.3, 0.2) and not for w = (0.2, 0.2)."""
    prog = MathematicalProgram()
    pose = np.asarray(prog.NewContinuousVariables(4, "pose"), dtype=object)
    x = np.asarray(prog.NewContinuousVariables(2, "x"), dtype=object)
    finger_positions_W = add_finger_positions_in_world(
        prog, _box(), np.array([pose]), np.array([x])
    )
    values = {
        **dict(zip(pose, [0.3, 0.1, 0.0, 1.0])),
        **dict(zip(x, [0.1, 0.0])),
        **dict(zip(finger_positions_W[0], finger_W)),
    }
    assert _is_satisfied(prog, values) == is_satisfied


@pytest.mark.parametrize("arms", [None, (ARM_WITH_JOINT_LIMITS,)])
def test_restriction_of_pivot_with_finger_displacement_in_world_frame_is_feasible(
    arms: tuple[TwoLinkArm, ...] | None,
) -> None:
    """Checks that the restriction of _solve_restriction_of_pivot_with_one_finger with the finger's
    displacement cost in W, with and without an arm, is feasible with a finite cost."""
    problem = dataclasses.replace(_box(), arms=arms, finger_displacement_in_world_frame=True)
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    assert restriction.success
    assert np.isfinite(restriction.cost)


def test_hand_cost_is_the_weighted_displacement_and_distance_from_the_initial_pose() -> None:
    """Checks the hand's costs over a segment of 3 knot points against

        ρ_h Σₖ ‖yₖ₊₁ − yₖ‖² + σ_h Σ_{k ≥ 1} ‖yₖ − y₀*‖²

    where yₖ = (h, cos ψ, sin ψ) is the hand's pose at knot point k, y₀* that of HAND.initial_pose,
    ρ_h = HAND.displacement_weight and σ_h = HAND.initial_pose_weight. The hand stays level and
    moves up by 0.1 and then by 0.2, so the displacement terms are 0.1² + 0.2² and the distance
    terms 0.1² + 0.3²."""
    problem = dataclasses.replace(_box(), arms=(ARM_ON_HAND,), hand=HAND)
    flat = ObjectState(TableContact.FLAT, 3, 0)
    prog = MathematicalProgram()
    variables = add_object_segment_variables(
        prog, problem, flat, 3, corners_on_table_at_last_knot_point=None
    )
    add_object_segment_constraints(prog, problem, flat, variables)
    h_x, h_z = HAND.initial_pose.x, HAND.initial_pose.y
    hand_values = [[h_x, h_z + dz, 1.0, 0.0] for dz in (0.0, 0.1, 0.3)]
    value_by_id = {
        v.get_id(): value
        for v, value in zip(variables.hand_poses.flatten(), np.array(hand_values).flatten())
    }
    hand_costs = [
        cost
        for cost in prog.GetAllCosts()
        if all(v.get_id() in value_by_id for v in cost.variables())
    ]
    total = sum(
        cost.evaluator().Eval(np.array([value_by_id[v.get_id()] for v in cost.variables()]))[0]
        for cost in hand_costs
    )
    expected = HAND.displacement_weight * (0.1**2 + 0.2**2) + HAND.initial_pose_weight * (
        0.1**2 + 0.3**2
    )
    assert total == pytest.approx(expected)


@pytest.mark.parametrize(
    "is_pose_fixed, rise, is_satisfied",
    [(False, 0.1, True), (True, 0.1, False), (True, 0.0, True)],
)
def test_hand_constraints_with_a_fixed_pose_hold_only_at_the_initial_pose(
    is_pose_fixed: bool, rise: float, is_satisfied: bool
) -> None:
    """Checks the constraints whose variables are all hand poses, over a segment of 3 knot points
    at which the hand stays level and its center is rise m higher than at HAND.initial_pose after
    the first knot point. A hand whose is_pose_fixed is False meets them at a rise of 0.1 m. A hand
    whose is_pose_fixed is True meets them at a rise of 0 and not at a rise of 0.1 m, since its
    constraints keep the pose at HAND.initial_pose at every knot point."""
    hand = dataclasses.replace(HAND, is_pose_fixed=is_pose_fixed)
    problem = dataclasses.replace(_box(), arms=(ARM_ON_HAND,), hand=hand)
    flat = ObjectState(TableContact.FLAT, 3, 0)
    prog = MathematicalProgram()
    variables = add_object_segment_variables(
        prog, problem, flat, 3, corners_on_table_at_last_knot_point=None
    )
    add_object_segment_constraints(prog, problem, flat, variables)
    h_x, h_z = HAND.initial_pose.x, HAND.initial_pose.y
    hand_values = np.array([[h_x, h_z + dz, 1.0, 0.0] for dz in (0.0, rise, rise)])
    values = dict(zip(variables.hand_poses.flatten(), hand_values.flatten()))
    hand_variable_ids = {v.get_id() for v in variables.hand_poses.flatten()}
    hand_constraints = [
        constraint
        for constraint in prog.GetAllConstraints()
        if all(v.get_id() in hand_variable_ids for v in constraint.variables())
    ]
    assert _is_satisfied(prog, values, hand_constraints) == is_satisfied


def test_restriction_of_pivot_with_fixed_hand_keeps_the_hand_at_its_initial_pose() -> None:
    """Checks that the restriction that _solve_restriction_of_pivot_with_one_finger solves, with
    an arm on a hand whose is_pose_fixed is True, is feasible, and that its first moments keep the
    hand's pose (h, cos ψ, sin ψ) at HAND.initial_pose at every knot point, to 1e-6. Each knot
    point ends with the hand's pose and then the arm's 8 entries."""
    hand = dataclasses.replace(HAND, is_pose_fixed=True)
    problem = dataclasses.replace(_box(), arms=(ARM_ON_HAND,), hand=hand)
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    assert restriction.success
    for knot_point in restriction.knot_points:
        np.testing.assert_allclose(knot_point[-12:-8], pose_values(HAND.initial_pose), atol=1e-6)


def _tip_of_arm_values(
    arm: TwoLinkArm, a: npt.NDArray[np.float64], hand_pose: npt.NDArray[np.float64] | None
) -> npt.NDArray[np.float64]:
    """Returns b + l₁ (c₁, s₁) + l₂ (c₂, s₂) for the arm's entries a, where b is the base in W."""
    base = np.array(arm.base)
    if hand_pose is not None:
        base = point_in_world(hand_pose, base)
    l_1, l_2 = arm.link_lengths
    return base + l_1 * a[0:2] + l_2 * a[2:4]


@pytest.mark.parametrize(
    "hand_pose", [None, np.array([0.05, 0.1, np.cos(0.3), np.sin(0.3)])]
)
def test_arm_inverse_kinematics_gives_two_mirrored_configurations_at_the_tip(
    hand_pose: npt.NDArray[np.float64] | None,
) -> None:
    """Checks that both configurations of arm_inverse_kinematics put the tip at a reachable point,
    without and with a rotated hand, that each meets (c₂, s₂) = R(q₂)(c₁, s₁) and
    (c₁, s₁) = R(q₁)(cos ψ, sin ψ), and that their elbow angles q₂ have opposite signs."""
    arm = TwoLinkArm(base=(0.1, 0.2), link_lengths=(0.3, 0.25), elbow_sign=-1)
    tip = np.array([0.3, -0.1])
    configurations = arm_inverse_kinematics(arm, tip, hand_pose)
    assert not configurations.is_out_of_reach.any()
    psi = 0.0 if hand_pose is None else 0.3
    for a in configurations.values:
        np.testing.assert_allclose(_tip_of_arm_values(arm, a, hand_pose), tip, atol=1e-12)
        phi_1, phi_2 = np.arctan2(a[1], a[0]), np.arctan2(a[3], a[2])
        q_1, q_2 = np.arctan2(a[5], a[4]), np.arctan2(a[7], a[6])
        np.testing.assert_allclose(np.exp(1j * (phi_1 - psi)), np.exp(1j * q_1), atol=1e-12)
        np.testing.assert_allclose(np.exp(1j * (phi_2 - phi_1)), np.exp(1j * q_2), atol=1e-12)
    assert configurations.values[0][7] > 0 > configurations.values[1][7]


def test_arm_inverse_kinematics_stretches_the_arm_towards_a_tip_out_of_reach() -> None:
    """Checks that a tip 1 m from the base of an arm of reach 0.5 m is marked out of reach, and
    that the arm is then straight and points at the tip."""
    configurations = arm_inverse_kinematics(ARM, np.array([0.8, 0.0]), None)
    assert configurations.is_out_of_reach.all()
    for a in configurations.values:
        np.testing.assert_allclose(_tip_of_arm_values(ARM, a, None), [0.3, 0.0], atol=1e-12)


def test_arm_configurations_from_inverse_kinematics_are_continuous_on_a_smooth_tip_path() -> None:
    """Checks that on a quarter circle of tips around the base, with 50 knot points, the chosen
    configurations keep the tip on the path, keep q₂ in the elbow range of ARM_WITH_JOINT_LIMITS,
    and change their joint angles by less than 0.1 rad between consecutive knot points. Switching to
    the other configuration would change q₂ by 2|q₂|, more than 2 · 10°."""
    angles = np.linspace(0.1, np.pi / 2, 50)
    tips_W = np.array(ARM_WITH_JOINT_LIMITS.base) + 0.4 * np.column_stack(
        [np.cos(angles), np.sin(angles)]
    )
    chosen = arm_angle_values_from_inverse_kinematics(ARM_WITH_JOINT_LIMITS, tips_W, None)
    assert not chosen.is_out_of_reach.any()
    lower, upper = ARM_WITH_JOINT_LIMITS.elbow_angle_range()
    for a, tip in zip(chosen.values, tips_W):
        np.testing.assert_allclose(
            _tip_of_arm_values(ARM_WITH_JOINT_LIMITS, a, None), tip, atol=1e-12
        )
        assert lower <= np.arctan2(a[7], a[6]) <= upper
    joint_angles = np.arctan2(chosen.values[:, 5::2], chosen.values[:, 4::2])
    steps = np.abs(np.diff(np.unwrap(joint_angles, axis=0), axis=0))
    assert steps.max() < 0.1


def _round_pivot_with_arm(rounding_options: RoundingOptions) -> RoundingSolution:
    """Returns SNOPT's solution of the one-finger pivot of
    _solve_restriction_of_pivot_with_one_finger with ARM, from the restriction's first moments,
    with rounding_options."""
    problem = dataclasses.replace(_box(), arms=(ARM,))
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    flat = ObjectState(TableContact.FLAT, 3, 0)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    return solve_state_sequence_with_snopt(
        problem,
        [flat, flat, pivot, pivot, pivot],
        [
            (FingerState(2, False),),
            (FingerState(1, False),),
            (FingerState(1, True),),
            (FingerState(1, True),),
            (FingerState(1, True),),
        ],
        3,  # knot points per segment
        np.array([0.0, 0.05, 1.0, 0.0]),
        np.array([[-0.2, 0.0]]),
        np.array([0.15, 0.1, np.cos(-np.pi / 2), np.sin(-np.pi / 2)]),
        restriction.knot_points,
        rounding_options=rounding_options,
    )


def test_rounding_of_pivot_with_arm_options_cap_the_joint_turns_and_report_their_cost() -> None:
    """Checks that with every option of RoundingOptions on, SNOPT's plan of the one-finger pivot
    with an arm succeeds, that every joint turns by at most 45° between consecutive knot points,
    and that rounding_options_cost is ρ_q Σ ‖r′ − r‖² over the values r, r′ of each joint at
    consecutive knot points."""
    weight, max_turn = 2.0, np.radians(45)
    solution = _round_pivot_with_arm(
        RoundingOptions(
            arm_guess_from_inverse_kinematics=True,
            joint_angle_change_weight=weight,
            max_joint_angle_change=max_turn,
        )
    )
    assert solution.success
    joints = np.array([z[-4:].reshape(2, 2) for z in solution.knot_points])
    dots = np.einsum("kji,kji->kj", joints[:-1], joints[1:])
    assert dots.min() >= np.cos(max_turn) - 1e-6
    changes = np.diff(joints, axis=0)
    np.testing.assert_allclose(
        solution.rounding_options_cost, weight * np.sum(changes**2), rtol=1e-6
    )


def test_rounding_with_options_off_is_the_rounding_without_options() -> None:
    """Checks that RoundingOptions() adds no cost and leaves SNOPT's plan of the one-finger pivot
    with an arm unchanged: the same cost and knot points as with every option off but given
    explicitly. Both calls build the same program from the same guess, and SNOPT is
    deterministic."""
    default = _round_pivot_with_arm(RoundingOptions())
    explicit = _round_pivot_with_arm(
        RoundingOptions(
            arm_guess_from_inverse_kinematics=False,
            joint_angle_change_weight=0.0,
            max_joint_angle_change=None,
        )
    )
    assert default.rounding_options_cost == 0.0
    assert default.cost == explicit.cost
    for z, z_explicit in zip(default.knot_points, explicit.knot_points):
        np.testing.assert_array_equal(z, z_explicit)


@pytest.mark.parametrize(
    "rounding_options",
    [
        RoundingOptions(arm_guess_from_inverse_kinematics=True),
        RoundingOptions(joint_angle_change_weight=1.0),
        RoundingOptions(max_joint_angle_change=np.radians(45)),
    ],
)
def test_rounding_options_reject_a_problem_without_arms(rounding_options: RoundingOptions) -> None:
    """Checks that SNOPT's rounding with any option of RoundingOptions on raises ValueError on a
    problem without arms."""
    flat = ObjectState(TableContact.FLAT, 3, 0)
    with pytest.raises(ValueError, match="need a problem with arms"):
        solve_state_sequence_with_snopt(
            _box(),
            [flat],
            [(FingerState(2, False),)],
            3,  # knot points per segment
            np.array([0.0, 0.05, 1.0, 0.0]),
            np.array([[-0.2, 0.0]]),
            np.array([0.0, 0.05, 1.0, 0.0]),
            [np.zeros(4 + 4 + 8 + 2)] * 3,
            rounding_options=rounding_options,
        )


def _pivot_with_arm() -> tuple[
    tuple[
        VerticalPlaneProblem,
        list[ObjectState],
        list[tuple[FingerState, ...]],
        int,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
    list[npt.NDArray[np.float64]],
]:
    """Returns the arguments of solve_state_sequence_with_snopt before initial_guess for the
    one-finger pivot of _round_pivot_with_arm, and the restriction's first moments."""
    problem = dataclasses.replace(_box(), arms=(ARM,))
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    flat = ObjectState(TableContact.FLAT, 3, 0)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    arguments = (
        problem,
        [flat, flat, pivot, pivot, pivot],
        [
            (FingerState(2, False),),
            (FingerState(1, False),),
            (FingerState(1, True),),
            (FingerState(1, True),),
            (FingerState(1, True),),
        ],
        3,  # knot points per segment
        np.array([0.0, 0.05, 1.0, 0.0]),
        np.array([[-0.2, 0.0]]),
        np.array([0.15, 0.1, np.cos(-np.pi / 2), np.sin(-np.pi / 2)]),
    )
    return arguments, restriction.knot_points




@pytest.mark.parametrize("with_arm", [False, True])
def test_rounding_program_without_redundant_equalities_has_independent_rows_and_the_same_solutions(
    with_arm: bool,
) -> None:
    """Checks, for the one-finger pivot with or without an arm, that the rounding program without
    redundant equalities has fewer equality rows than the full program, that its equality rows have
    linearly independent gradients at the solutions of SNOPT and Ipopt that succeed, and that every
    constraint of the full program, including the omitted equalities, holds at those solutions.
    Without the arm both solvers succeed. With the arm, SNOPT fails and Ipopt succeeds."""
    arguments, knot_points = _pivot_with_arm()
    if not with_arm:
        arguments = (_box(),) + arguments[1:]
    full, _, full_entries = _build_state_sequence_program(*arguments)
    reduced, _, entries = _build_state_sequence_program(*arguments, omit_redundant_equalities=True)
    guess = guess_from_knot_points(reduced, entries, knot_points)
    assert len(equality_jacobian(reduced, guess)) < len(equality_jacobian(full, guess_from_knot_points(full, full_entries, knot_points)))
    results = [solver.Solve(reduced, guess) for solver in [SnoptSolver(), IpoptSolver()]]
    assert [result.is_success() for result in results] == [not with_arm, True]
    for result in (result for result in results if result.is_success()):
        jacobian = equality_jacobian(reduced, result.GetSolution())
        assert np.linalg.matrix_rank(jacobian, tol=1e-9 * np.linalg.norm(jacobian, 2)) == len(jacobian)
        # Both programs add their variables in the same order, so a value of the variables of the
        # program without redundant equalities is one of the full program's.
        assert full.CheckSatisfied(full.GetAllConstraints(), result.GetSolution(), 1e-6)  # pyright: ignore[reportCallIssue, reportArgumentType]


def test_rounding_program_with_fixed_hand_has_independent_equality_rows() -> None:
    """Checks that the rounding program without redundant equalities of the one-finger pivot with
    an arm on a hand whose is_pose_fixed is True has equality rows with linearly independent
    gradients at the restriction's first moments. The linear equalities that fix the hand's pose
    imply cos² ψ + sin² ψ = 1, so the program must leave the latter out."""
    arguments, _ = _pivot_with_arm()
    problem = dataclasses.replace(
        _box(), arms=(ARM_ON_HAND,), hand=dataclasses.replace(HAND, is_pose_fixed=True)
    )
    restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
    reduced, _, entries = _build_state_sequence_program(
        problem, *arguments[1:], omit_redundant_equalities=True
    )
    guess = guess_from_knot_points(reduced, entries, restriction.knot_points)
    jacobian = equality_jacobian(reduced, guess)
    assert np.linalg.matrix_rank(jacobian, tol=1e-9 * np.linalg.norm(jacobian, 2)) == len(jacobian)


def test_rounding_with_options_off_is_snopt_on_the_full_program() -> None:
    """Checks that, with both options off, the rounding runs SNOPT alone, on the program the
    restriction relaxes, from the restriction's first moments."""
    arguments, knot_points = _pivot_with_arm()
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
    arguments, knot_points = _pivot_with_arm()
    rounded = solve_state_sequence_with_snopt(*arguments, knot_points)
    runs = rounded.solver_runs
    assert [run.solver for run in runs] == ["SNOPT", "Ipopt"]
    best = min((run for run in runs if run.success), key=lambda run: run.cost)
    assert rounded.success and rounded.cost == best.cost and rounded.solver == best.solver
    assert rounded.wall_time == pytest.approx(sum(run.wall_time for run in runs))


def test_rounding_runs_ipopt_only_when_the_linear_constraints_have_a_solution() -> None:
    """Checks that with x = 1, both solvers run, and that with x = 1 and x = 2, which no point
    meets, SNOPT runs alone and fails."""
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(1, "x")
    prog.AddLinearEqualityConstraint(x[0] == 1)
    prog.AddCost(x[0] ** 2)
    result, runs = solve_with_snopt_and_ipopt(prog, np.zeros(1), with_ipopt=True)
    assert [run.solver for run in runs] == ["SNOPT", "Ipopt"] and result.is_success()
    prog.AddLinearEqualityConstraint(x[0] == 2)
    result, runs = solve_with_snopt_and_ipopt(prog, np.zeros(1), with_ipopt=True)
    assert [run.solver for run in runs] == ["SNOPT"] and not result.is_success()


GRIPPER = ParallelJawGripper(
    palm_width=0.35,
    jaw_length=0.1,
    palm_displacement_weight=10.0,
    opening_change_weight=10.0,
    rotates=False,
)
ROTATING_GRIPPER = dataclasses.replace(GRIPPER, rotates=True, rotation_change_weight=1.0)


@pytest.mark.parametrize(
    "j, face, tip_offset, is_satisfied",
    [
        (0, 2, 0.0, True),
        (1, 0, 0.0, True),
        (0, 2, 0.01, False),
        (0, 0, 0.0, False),
        (1, 2, 0.0, False),
    ],
)
def test_jaw_constraints_put_the_finger_at_the_jaw_tip_and_the_face_on_its_inner_side(
    j: int, face: int, tip_offset: float, is_satisfied: bool
) -> None:
    """With the box level at p = (0, 0.05) and the gripper at p_h = (0, 0.05), w = 0.23, jaw j's
    tip is at p_h + sⱼ (w/2) e_x, where s₀ = −1 and s₁ = 1. The finger is at the tip offset by
    tip_offset along z. Checks that the constraints hold only when the finger is at the tip and
    the face's outward normal points against the jaw's inner side: the left face, normal −e_x, for
    jaw 0 and the right face, normal e_x, for jaw 1."""
    problem = dataclasses.replace(_box(), num_fingers=2, parallel_jaw_gripper=GRIPPER)
    prog = MathematicalProgram()
    pose = np.asarray(prog.NewContinuousVariables(4, "pose"), dtype=object)
    x = np.asarray(prog.NewContinuousVariables(2, "x"), dtype=object)
    configuration = np.asarray(prog.NewContinuousVariables(3, "gripper"), dtype=object)
    add_jaw_constraints(
        prog,
        problem,
        j,
        FingerState(face, True),
        pose,
        point_in_world(pose, x),
        configuration,
    )
    configuration_values = np.array([0.0, 0.05, 0.23])
    tip = jaw_tip_in_world(configuration_values, j)
    np.testing.assert_allclose(tip, [JAW_SIGNS[j] * 0.115, 0.05])
    finger_B = tip - np.array([0.0, 0.05]) + np.array([0.0, tip_offset])
    values = {
        **dict(zip(pose, [0.0, 0.05, 1.0, 0.0])),
        **dict(zip(x, finger_B)),
        **dict(zip(configuration, configuration_values)),
    }
    assert _is_satisfied(prog, values) == is_satisfied


def _grasp_and_lift_with_gripper(gripper: ParallelJawGripper | None) -> RoundingSolution:
    """Returns the rounded plan, from the restriction's first moments, of a 0.1 x 0.1 m box held
    between two fingers on its left and right faces and lifted by 0.05 m, with the fingers at the
    jaw tips of gripper, or free of a gripper when it is None. Both fingers start at height 0.05."""
    arguments, restriction = _grasp_and_lift_arguments_and_restriction(gripper)
    return solve_state_sequence_with_snopt(*arguments, restriction.knot_points)


def _grasp_and_lift_arguments_and_restriction(
    gripper: ParallelJawGripper | None,
) -> tuple[
    tuple[
        VerticalPlaneProblem,
        list[ObjectState],
        list[tuple[FingerState, ...]],
        int,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
    RestrictionSolution,
]:
    """Returns the arguments of solve_state_sequence_with_snopt before initial_guess for the grasp
    and lift of _grasp_and_lift_with_gripper, and the restriction's solution."""
    box = dataclasses.replace(
        _box(),
        object_vertices=np.array([[0.05, -0.05], [0.05, 0.05], [-0.05, 0.05], [-0.05, -0.05]]),
        num_fingers=2,
        parallel_jaw_gripper=gripper,
    )
    flat = ObjectState(TableContact.FLAT, 3, 0)
    lifted = ObjectState(TableContact.NONE, 0, 0)
    arguments = (
        box,
        [flat, flat, lifted, lifted],
        [
            (FingerState(2, False), FingerState(0, False)),
            (FingerState(2, True), FingerState(0, True)),
            (FingerState(2, True), FingerState(0, True)),
            (FingerState(2, True), FingerState(0, True)),
        ],
        3,  # knot points per segment
        np.array([0.0, 0.05, 1.0, 0.0]),
        np.array([[-0.15, 0.0], [0.15, 0.0]]),
        np.array([0.0, 0.1, 1.0, 0.0]),
    )
    restriction = solve_state_sequence_restriction(
        *arguments, RelaxationMethod.EQUALITY_COORDINATES, 1
    )
    return arguments, restriction


@pytest.mark.parametrize("gripper", [GRIPPER, ROTATING_GRIPPER])
def test_rounding_program_with_gripper_leaves_out_rows_and_keeps_the_solutions(
    gripper: ParallelJawGripper,
) -> None:
    """Checks, for the grasp and lift with a fixed and with a rotating jaw axis, that the rounding
    program without redundant equalities has fewer equality rows than the full program, and that
    every constraint of the full program, including the finger continuity at the joints of the
    segments and the unit circle of the jaw axis that it leaves out, holds at SNOPT's solution."""
    arguments, restriction = _grasp_and_lift_arguments_and_restriction(gripper)
    full, _, full_entries = _build_state_sequence_program(*arguments)
    reduced, _, entries = _build_state_sequence_program(*arguments, omit_redundant_equalities=True)
    guess = guess_from_knot_points(reduced, entries, restriction.knot_points)
    full_guess = guess_from_knot_points(full, full_entries, restriction.knot_points)
    assert len(equality_jacobian(reduced, guess)) < len(equality_jacobian(full, full_guess))
    # Drake's type stubs reject float arrays where they accept them at run time.
    result = SnoptSolver().Solve(reduced, guess)  # pyright: ignore[reportArgumentType]
    assert result.is_success()
    # Both programs add their variables in the same order, so a value of the variables of the
    # program without redundant equalities is one of the full program's.
    assert full.CheckSatisfied(full.GetAllConstraints(), result.GetSolution(), 1e-6)  # pyright: ignore[reportCallIssue, reportArgumentType]


def test_rounded_grasp_with_gripper_puts_the_fingers_at_the_jaw_tips() -> None:
    """Checks SNOPT's plan of the grasp and lift with a parallel-jaw gripper. Each knot point is
    (p, cos θ, sin θ, x₀, x₁, f₀, f₁, λ₀, …, λ₃, λ_e, p_h, w). At every knot point, finger j is at
    p_h + sⱼ (w/2) e_x and 0 ≤ w ≤ w̄, the palm width."""
    solution = _grasp_and_lift_with_gripper(GRIPPER)
    assert solution.success
    for z in solution.knot_points:
        R = np.array([[z[2], -z[3]], [z[3], z[2]]])
        configuration = z[-3:]
        assert -1e-6 <= configuration[2] <= GRIPPER.palm_width + 1e-6
        for j in range(2):
            np.testing.assert_allclose(
                z[:2] + R @ z[4 + 2 * j : 6 + 2 * j],
                jaw_tip_in_world(configuration, j),
                atol=1e-6,
            )


def test_grasp_without_gripper_has_no_gripper_entries_and_the_cost_with_free_fingers() -> None:
    """Checks that without a gripper the knot points are (p, cos θ, sin θ, x₀, x₁, f₀, f₁, λ₀, …,
    λ₃, λ_e), with 4 + 4 + 4 + 8 + 2 entries and no gripper entries, and that SNOPT's cost is
    12.35484771770908."""
    solution = _grasp_and_lift_with_gripper(None)
    assert solution.success
    assert all(len(z) == 22 for z in solution.knot_points)
    np.testing.assert_allclose(solution.cost, 12.35484771770908, rtol=1e-6)


def test_problem_rejects_a_gripper_without_two_fingers() -> None:
    """Checks that a problem with a parallel-jaw gripper and one finger raises ValueError, since
    the gripper has two jaw tips."""
    with pytest.raises(ValueError, match="A problem with a parallel-jaw gripper has 2 fingers"):
        dataclasses.replace(_box(), parallel_jaw_gripper=GRIPPER)


def test_fixed_jaw_axis_keeps_three_gripper_entries_and_the_cost_of_the_grasp() -> None:
    """Checks that with rotates=False the knot points end with the 3 entries (p_h, w), and that
    the rounded cost of the grasp and lift is 12.505597717649167 to a relative 10⁻⁶."""
    solution = _grasp_and_lift_with_gripper(GRIPPER)
    assert solution.success
    assert all(len(z) == 22 + 3 for z in solution.knot_points)
    np.testing.assert_allclose(solution.cost, 12.505597717649167, rtol=1e-6)


@pytest.mark.parametrize("theta_degrees", [0.0, 60.0, 90.0, 150.0])
def test_jaw_tips_of_a_rotating_jaw_axis_are_on_the_axis_through_the_palm_position(
    theta_degrees: float,
) -> None:
    """With p_h = (0.1, 0.2), w = 0.1 and the jaw axis a = (cos θ_h, sin θ_h), jaw j's tip is
    p_h + sⱼ 0.05 a, with s₀ = −1 and s₁ = 1. Checks jaw_tip_in_world against these values."""
    theta = np.radians(theta_degrees)
    axis = np.array([np.cos(theta), np.sin(theta)])
    configuration = np.array([0.1, 0.2, 0.1, *axis])
    for j in range(2):
        np.testing.assert_allclose(
            jaw_tip_in_world(configuration, j), np.array([0.1, 0.2]) + JAW_SIGNS[j] * 0.05 * axis
        )


# The box level at p = (0, 0.05), and the rotating gripper with a vertical jaw axis, at
# p_h = (0, 0.05) and w = 0.13, so that jaw 0's tip is 0.015 below the bottom face and jaw 1's
# 0.015 above the top face.
_LEVEL_POSE = np.array([0.0, 0.05, 1.0, 0.0])
_VERTICAL_CONFIGURATION = np.array([0.0, 0.05, 0.13, 0.0, 1.0])


@pytest.mark.parametrize(
    "j, face, configuration, is_satisfied",
    [
        (0, 3, _VERTICAL_CONFIGURATION, True),
        (1, 1, _VERTICAL_CONFIGURATION, True),
        (0, 1, _VERTICAL_CONFIGURATION, False),
        (1, 3, _VERTICAL_CONFIGURATION, False),
        (1, 1, np.array([0.0, 0.05, 0.13, np.cos(np.pi / 3), np.sin(np.pi / 3)]), True),
        (1, 1, np.array([0.0, 0.05, 0.13, 1.0, 0.0]), True),
        (1, 0, np.array([0.0, 0.05, 0.13, np.cos(np.pi / 3), np.sin(np.pi / 3)]), True),
        (1, 0, np.array([0.0, 0.05, 0.13, np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)]), False),
    ],
)
def test_jaw_constraints_with_a_rotating_jaw_axis_keep_the_face_on_the_jaws_inner_side(
    j: int, face: int, configuration: npt.NDArray[np.float64], is_satisfied: bool
) -> None:
    """Puts finger j at the tip of jaw j for the box at _LEVEL_POSE and the rotating gripper's
    configuration (p_h, w, cos θ_h, sin θ_h), in contact with a face. The inner-side rule is
    sⱼ aᵀ R nᵢ ≥ 0, with a = (cos θ_h, sin θ_h) and R = I. Checks that the constraints hold only
    when the rule holds: for a vertical axis, jaw 0 on the bottom face (normal −e_z) and jaw 1 on
    the top face (normal e_z), for jaw 1 on the top face also at θ_h = 60° and at θ_h = 0, where
    aᵀ e_z = 0, and for jaw 1 on the right face (normal e_x) at θ_h = 60° but not at θ_h = 120°."""
    problem = dataclasses.replace(_box(), num_fingers=2, parallel_jaw_gripper=ROTATING_GRIPPER)
    prog = MathematicalProgram()
    pose = np.asarray(prog.NewContinuousVariables(4, "pose"), dtype=object)
    x = np.asarray(prog.NewContinuousVariables(2, "x"), dtype=object)
    configuration_variables = np.asarray(prog.NewContinuousVariables(5, "gripper"), dtype=object)
    add_jaw_constraints(
        prog,
        problem,
        j,
        FingerState(face, True),
        pose,
        point_in_world(pose, x),
        configuration_variables,
    )
    finger_B = jaw_tip_in_world(configuration, j) - _LEVEL_POSE[:2]
    values = {
        **dict(zip(pose, _LEVEL_POSE)),
        **dict(zip(x, finger_B)),
        **dict(zip(configuration_variables, configuration)),
    }
    assert _is_satisfied(prog, values) == is_satisfied


@pytest.mark.parametrize(
    "theta_degrees, axis_length, is_satisfied",
    [
        (0.0, 1.0, True),
        (90.0, 1.0, True),
        (180.0, 1.0, True),
        (-10.0, 1.0, True),
        (-90.0, 1.0, True),
        (-90.0, 0.9, False),
    ],
)
def test_rotating_jaw_axis_angle_can_be_any_angle(
    theta_degrees: float, axis_length: float, is_satisfied: bool
) -> None:
    """Adds the segment's constraints for the box flat on face 3 over 3 knot points with the
    rotating gripper, and sets every knot point's configuration to p_h = (0, 0.2), w = 0.1 and
    the jaw axis axis_length (cos θ_h, sin θ_h). Checks that the constraints on the gripper's
    configuration alone hold for every θ_h with a unit axis, and not for an axis of length
    0.9."""
    problem = dataclasses.replace(_box(), num_fingers=2, parallel_jaw_gripper=ROTATING_GRIPPER)
    prog = MathematicalProgram()
    state = ObjectState(TableContact.FLAT, 3, 0)
    variables = add_object_segment_variables(prog, problem, state, 3, None)
    add_object_segment_constraints(prog, problem, state, variables)
    gripper_ids = {v.get_id() for v in variables.gripper_configurations.flatten()}
    constraints = [
        binding
        for binding in prog.GetAllConstraints()
        if all(v.get_id() in gripper_ids for v in binding.variables())
    ]
    theta = np.radians(theta_degrees)
    point = np.zeros(prog.num_vars())
    for row in variables.gripper_configurations:
        for variable, value in zip(
            row, [0.0, 0.2, 0.1, axis_length * np.cos(theta), axis_length * np.sin(theta)]
        ):
            point[prog.FindDecisionVariableIndex(variable)] = value
    is_met = prog.CheckSatisfied(  # pyright: ignore[reportCallIssue]
        constraints, point, tol=1e-9  # pyright: ignore[reportArgumentType]
    )
    assert is_met == is_satisfied


def test_rounded_grasp_with_rotating_jaw_axis_puts_the_fingers_at_the_tips() -> None:
    """Checks SNOPT's plan of the grasp and lift with a rotating jaw axis. Each knot point ends
    with (p_h, w, cos θ_h, sin θ_h). At every knot point, cos² θ_h + sin² θ_h = 1, 0 ≤ w ≤ w̄
    and finger j is at p_h + sⱼ (w/2) a, with a = (cos θ_h, sin θ_h). The checks are to 1e-5,
    about SNOPT's feasibility tolerance."""
    solution = _grasp_and_lift_with_gripper(ROTATING_GRIPPER)
    assert solution.success
    for z in solution.knot_points:
        R = np.array([[z[2], -z[3]], [z[3], z[2]]])
        configuration = z[-5:]
        axis = configuration[3:]
        np.testing.assert_allclose(axis @ axis, 1.0, atol=1e-5)
        assert -1e-5 <= configuration[2] <= ROTATING_GRIPPER.palm_width + 1e-5
        for j in range(2):
            np.testing.assert_allclose(
                z[:2] + R @ z[4 + 2 * j : 6 + 2 * j],
                jaw_tip_in_world(configuration, j),
                atol=1e-5,
            )
