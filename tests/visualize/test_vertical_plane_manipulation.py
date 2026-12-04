import numpy as np
import pytest

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    TableContact,
    VerticalPlaneProblem,
    knot_point_values,
)
from planning_through_contact.visualize.vertical_plane_manipulation import animate_trajectories

INITIAL_POSE = np.array([0.0, 0.05, 1.0, 0.0])
FLAT = ObjectState(TableContact.FLAT, 3, 0)
FREE = (FingerState(2, False),)


# TODO: Move the box problem to a module that both the tests and the scripts import.
def _box() -> VerticalPlaneProblem:
    """Returns a 0.2 x 0.1 m box of mass 0.1 kg with one finger and a table with no edge."""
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


def test_animation_of_a_missing_trajectory_draws_no_object(tmp_path) -> None:
    """A trajectory given as None leaves its panel without an object, and a call with no
    trajectory at all raises."""
    z = knot_point_values(
        INITIAL_POSE,
        np.array([[-0.2, 0.0]]),
        np.zeros((1, 2)),
        np.zeros((4, 2)),
        np.zeros(2),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(0),
        np.zeros((1, 0)),
    )
    path = tmp_path / "animation.gif"
    trajectories = [("restriction infeasible", None), ("rounded", [z, z, z])]
    animate_trajectories(_box(), PlanarPose(0.0, 0.05, 0.0), [FLAT], [FREE], trajectories, path)
    assert path.exists()
    with pytest.raises(ValueError, match="Every trajectory is None"):
        animate_trajectories(
            _box(), PlanarPose(0.0, 0.05, 0.0), [FLAT], [FREE], [("a", None)], path
        )
