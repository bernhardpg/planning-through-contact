import dataclasses

import numpy as np
import numpy.typing as npt
import pytest

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    TableContact,
    VerticalPlaneProblem,
    corners_on_table_at_pose,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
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
