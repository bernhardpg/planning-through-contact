import numpy as np

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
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
        finger_object_friction_coeff=0.5,
        workspace_half_width=0.5,
        object_displacement_weight=100.0,
        rotation_change_weight=100.0,
        finger_displacement_weight=10.0,
        force_weight=1.0,
        table_force_weight=0.1,
    )


def test_restriction_of_pivot_with_one_finger_has_the_bound_without_presolve() -> None:
    """Checks that the restriction of the one-finger pivot gives the cost L = 55.477 that MOSEK
    finds without presolve.

    - Segments 1 and 2: the box lies flat on face 3. The finger is free beside face 2, then
      beside face 1.
    - Segments 3 to 5: the box pivots on corner 0, and the finger touches face 1.

    With presolve, MOSEK reports L = 54.955 as optimal, at a solution that violates a linear
    constraint by 9.1e-3. This test fails if presolve is on.
    """
    flat = ObjectState(TableContact.FLAT, 3, 0)
    pivot = ObjectState(TableContact.PIVOT, 0, 0)
    restriction = solve_state_sequence_restriction(
        _box(),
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
        2,  # MOSEK threads
    )
    assert restriction.success
    np.testing.assert_allclose(restriction.cost, 55.477, atol=1e-2)



def test_restriction_of_pivot_pushed_only_on_the_left_face_is_infeasible() -> None:
    """Checks that the restriction is infeasible when the finger on the left face slides the box
    on face 3 and then starts a pivot on corner 0 alone. The relaxation without the flat
    orientation of add_orientation_of_face_on_table gives L = 44.28 here.

    The program is infeasible. At the first knot point of the pivot, the box still lies flat, with
    its center of mass 0.1 m beside corner 0. Let (f_x, f_z) be the finger's force at the left
    face's top end, and m g₀ = 0.981 N the weight. The torques about corner 0 balance only if

        0.1 f_x + 0.2 f_z ≥ 0.1 m g₀

    The finger's friction cone gives f_z ≤ 0.5 f_x, and the corner sticks only if
    f_x ≤ 0.5 (m g₀ − f_z). These give f_z ≤ 0.196 and 0.1 f_x + 0.2 f_z ≤ 0.079 < 0.098.

    The relaxation needs the orientation to see this. Without it, the first moment of cos θ at that
    knot point can lie below 1, so the box need not lie flat there.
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
