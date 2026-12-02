import numpy as np
import numpy.typing as npt
import pytest
from pydrake.solvers import MathematicalProgram, MosekSolver

from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    VerticalPlaneProblem,
    add_orientation_of_face_on_table,
)

# A right triangle with centroid (0.04/3, 0.04/3), so its center of mass, the origin, is off the centroid.
TRIANGLE = np.array([[0.08, -0.02], [-0.02, 0.08], [-0.02, -0.02]])


def _problem(object_vertices: npt.NDArray[np.float64]) -> VerticalPlaneProblem:
    return VerticalPlaneProblem(
        object_vertices=object_vertices,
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


@pytest.mark.parametrize(
    "object_vertices",
    [
        TRIANGLE[::-1],
        # An L-shape, which is not convex.
        np.array([[0.1, -0.05], [0.1, 0.0], [0.0, 0.0], [0.0, 0.1], [-0.1, 0.1], [-0.1, -0.05]]),
        # A square traced twice, whose every turn is to the left.
        np.tile(np.array([[0.1, -0.1], [0.1, 0.1], [-0.1, 0.1], [-0.1, -0.1]]), (2, 1)),
    ],
    ids=["clockwise", "not convex", "traced twice"],
)
def test_vertices_that_are_not_a_counterclockwise_convex_polygon_raise(
    object_vertices: npt.NDArray[np.float64],
) -> None:
    """The table states and the free finger states assume a convex polygon with counterclockwise
    vertices, so any other polygon is rejected."""
    with pytest.raises(ValueError, match="strictly convex"):
        _problem(object_vertices)


def test_center_of_mass_outside_the_polygon_raises() -> None:
    """The origin of the object frame is the center of mass, which lies inside every rigid object,
    so vertices that leave the origin outside are rejected."""
    with pytest.raises(ValueError, match="center of mass"):
        _problem(TRIANGLE + np.array([0.1, 0.0]))


@pytest.mark.parametrize("face", range(3))
def test_orientation_of_face_on_table_turns_a_triangle_face_down(face: int) -> None:
    """For a triangle with an off-center center of mass, the orientation fixed for face i is the
    rotation that maps the face's outward normal to (0, −1), as for a box."""
    problem = _problem(TRIANGLE)
    prog = MathematicalProgram()
    pose = prog.NewContinuousVariables(4, "pose")
    add_orientation_of_face_on_table(prog, problem, face, [pose])
    cos_th, sin_th = MosekSolver().Solve(prog).GetSolution(pose)[2:]
    R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
    _, _, normal = problem.face(face)
    np.testing.assert_allclose(R @ normal, [0.0, -1.0], atol=1e-9)
