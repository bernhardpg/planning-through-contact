import dataclasses

import numpy as np
import pytest

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    TableContact,
    VerticalPlaneProblem,
    solve_state_sequence_restriction,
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
    """
    flat = ObjectState(TableContact.FLAT, 3, 0)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    return solve_state_sequence_restriction(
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
        RelaxationMethod.EQUALITY_COORDINATES,
        num_mosek_threads,
    )


def test_restriction_of_pivot_with_one_finger_has_the_bound_without_presolve() -> None:
    """Checks that the restriction of _solve_restriction_of_pivot_with_one_finger, with the contact
    point allowed at the ends of the face, gives the cost L = 55.477 that MOSEK finds without
    presolve.

    With presolve, MOSEK reports L = 54.955 as optimal, at a solution that violates a linear
    constraint by 9.1e-3. This test fails if presolve is on.
    """
    restriction = _solve_restriction_of_pivot_with_one_finger(
        dataclasses.replace(_box(), contact_margin_from_face_ends=0.0), num_mosek_threads=2
    )
    assert restriction.success
    np.testing.assert_allclose(restriction.cost, 55.477, atol=1e-2)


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


def test_distance_to_object_cost_moves_the_free_finger_away_from_the_face() -> None:
    """Checks that, in the restriction of _solve_restriction_of_pivot_with_one_finger, the finger
    at the middle knot point of segment 2, free beside face 1, is farther from face 1 with
    distance_to_object = 0.1 than without it."""

    def clearance(problem: VerticalPlaneProblem) -> float:
        restriction = _solve_restriction_of_pivot_with_one_finger(problem, num_mosek_threads=1)
        assert restriction.success
        # Knot point 1 of segment 2 is entry 4. Its finger position x follows the pose's 4 entries.
        x = restriction.knot_points[4][4:6]
        return x[1] - 0.05 - problem.finger_radius

    without_cost = clearance(_box())
    with_cost = clearance(dataclasses.replace(_box(), distance_to_object=0.1))
    assert with_cost > without_cost + 0.01
