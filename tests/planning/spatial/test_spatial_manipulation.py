import dataclasses

import numpy as np
import pytest
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions
from pydrake.symbolic import Variable

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.spatial.spatial_manipulation import (
    ObjectState,
    SpatialManipulationProblem,
    add_contact_position_constraints,
    add_object_segment_variables,
    add_rotation_constraints,
    distance_to_rotation,
    pose_values,
    solve_state_sequence_restriction,
    solve_state_sequence_with_snopt,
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
REFLECTION = np.diag([1.0, 1.0, -1.0])


def test_corners_on_faces() -> None:
    """A face of a box holds 4 corners and the edge of two adjacent faces holds 2, all on those faces."""
    bottom = PROBLEM.corners_on_faces((5,))
    edge = PROBLEM.corners_on_faces((0, 5))
    assert len(bottom) == 4 and len(edge) == 2
    assert np.allclose(PROBLEM.corners[edge][:, [0, 2]], [0.05, -0.05])


def test_corner_state_has_one_table_force() -> None:
    """Faces 0, 2 and 5 share one corner, +x +y −z. Resting on that corner, the box gets one table
    force at each knot point except the last."""
    state = ObjectState((0, 2, 5))
    corner = PROBLEM.corners_on_faces(state.faces)
    assert len(corner) == 1
    assert np.allclose(PROBLEM.corners[corner[0]], [0.05, 0.05, -0.05])
    assert state.name() == "corner_0_2_5"
    variables = add_object_segment_variables(MathematicalProgram(), PROBLEM, state, 3)
    has_force = [[isinstance(force[0], Variable) for force in knot] for knot in variables.table_forces]
    assert [sum(knot) for knot in has_force] == [1, 1, 0]
    assert has_force[0][corner[0]]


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
    distance_to_object = 0.1 than without it."""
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
        return x[2] - 0.05 - problem.finger_radius

    without_cost = clearance(PROBLEM)
    with_cost = clearance(dataclasses.replace(PROBLEM, distance_to_object=0.1))
    assert with_cost > without_cost + 0.005
