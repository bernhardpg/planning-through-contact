"""Test cases for a cube on a table in 3D with two fingers, each a fixed state sequence and a
target.

The cube has edge 0.1 m and mass 0.1 kg and starts flat on its −z face, with its center at
(0, 0, 0.05) and R = I. Faces are numbered +x (0), −x (1), +y (2), −y (3), +z (4), −z (5). Finger
positions are in the object frame. The table contacts only stick, so the cube moves only by pivots
about bottom edges and rotations about bottom corners. In every pivot one finger presses the face
that is on top.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from pydrake.math import RotationMatrix

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.spatial.spatial_manipulation import (
    ObjectState,
    SpatialManipulationProblem,
    pose_values,
)

HALF_EDGE = 0.05
# TODO: Share the weights with the vertical-plane cases in one module.
PROBLEM = SpatialManipulationProblem(
    half_extents=np.full(3, HALF_EDGE),
    mass=0.1,
    gravity=9.81,
    table_friction_coeff=0.5,
    num_fingers=2,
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
INITIAL_POSE = pose_values(np.array([0.0, 0.0, HALF_EDGE]), np.eye(3))
TOP, BOTTOM = 4, 5


class Case(NamedTuple):
    """A fixed state sequence with its start and target."""

    name: str
    description: str
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    initial_finger_positions: npt.NDArray[np.float64]
    target_pose: npt.NDArray[np.float64]


def all_cases() -> list[Case]:
    return [
        *(_pivot_onto_side_face(face) for face in range(4)),
        _flip_about_y(),
        _pivot_onto_x_then_y(),
        _rotate_about_corner_onto_face_0(),
    ]


def _free(face: int) -> FingerState:
    return FingerState(face, False)


def _contact(face: int) -> FingerState:
    return FingerState(face, True)


def _opposite(face: int) -> int:
    return face + 1 if face % 2 == 0 else face - 1


def _pivot_onto_side_face(face: int) -> Case:
    """Pivots the cube by 90° about its bottom edge on the side face, onto that face.

    Finger 0 presses the top face and finger 1 the opposite side face. The rotation takes the top
    face's normal to the side face's normal, about the bottom edge.
    """
    normal = _normal(face)
    back = _opposite(face)
    return Case(
        name=f"pivot_onto_face_{face}",
        description=f"Pivots the cube by 90 degrees onto face {face}, with finger 0 on the top face and "
        f"finger 1 on face {back}.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((BOTTOM,)),
            ObjectState((face, BOTTOM)),
            ObjectState((face, BOTTOM)),
            ObjectState((face,)),
        ],
        finger_states=[
            (_free(TOP), _free(back)),
            (_free(TOP), _free(back)),
            (_contact(TOP), _contact(back)),
            (_contact(TOP), _contact(back)),
            (_contact(TOP), _contact(back)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], -0.15 * normal]),
        target_pose=pose_values(
            np.array([0.0, 0.0, HALF_EDGE]) + 2 * HALF_EDGE * normal, _rotation_taking(_normal(TOP), normal)
        ),
    )


def _flip_about_y() -> Case:
    """Flips the cube by 180° about y with two pivots toward +x, onto its top face.

    Finger 0 presses the top face in the first pivot. In the second pivot, finger 1 presses the −x
    face, which the first pivot turns to the top. Finger 0 then moves to the +y side, since the top
    face ends on the table.
    """
    return Case(
        name="flip_about_y",
        description="Flips the cube by 180 degrees about y with two pivots toward +x, finger 0 on the "
        "top face in the first and finger 1 on the -x face in the second.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            ObjectState((0, BOTTOM)),
            ObjectState((0,)),
            ObjectState((0, TOP)),
            ObjectState((0, TOP)),
            ObjectState((TOP,)),
        ],
        finger_states=[
            (_free(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_free(TOP), _contact(1)),
            (_free(2), _contact(1)),
            (_free(2), _contact(1)),
            (_free(2), _contact(1)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [-0.15, 0.0, 0.0]]),
        target_pose=pose_values(np.array([4 * HALF_EDGE, 0.0, HALF_EDGE]), np.diag([-1.0, 1.0, -1.0])),
    )


def _pivot_onto_x_then_y() -> Case:
    """Pivots the cube by 90° toward +x and then by 90° toward +y, so that it ends at (0.1, 0.1).

    Finger 0 presses the top face in the first pivot and stays free above the top face after it. In
    the second pivot, finger 1 presses the −x face, which the first pivot turns to the top. The
    second pivot is about the bottom edge on face 2, which still faces +y after the first.
    """
    first = _rotation_taking(_normal(TOP), _normal(0))
    second = _rotation_taking(_normal(TOP), _normal(2)) @ first
    return Case(
        name="pivot_onto_x_then_y",
        description="Pivots the cube toward +x and then toward +y, so that it ends translated by "
        "(0.1, 0.1) and rotated, finger 0 on the top face in the first pivot and finger 1 on the -x "
        "face in the second.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            ObjectState((0, BOTTOM)),
            ObjectState((0,)),
            ObjectState((0, 2)),
            ObjectState((0, 2)),
            ObjectState((2,)),
        ],
        finger_states=[
            (_free(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_free(TOP), _contact(1)),
            (_free(TOP), _contact(1)),
            (_free(TOP), _contact(1)),
            (_free(TOP), _contact(1)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [-0.15, 0.0, 0.0]]),
        target_pose=pose_values(np.array([2 * HALF_EDGE, 2 * HALF_EDGE, HALF_EDGE]), second),
    )


def _rotate_about_corner_onto_face_0() -> Case:
    """Tips the cube toward +x onto its +x +y −z corner and sets it down on its +x face, turned by
    30° about z.

    The cube pivots about its bottom edge on face 0, then rests on the corner shared by faces 0, 2
    and 5 and rotates about it, then pivots about the edge shared by faces 0 and 2 onto face 0. The
    corner stays at (0.05, 0.05, 0) throughout. The target rotation is R = R_z(30°) R_y(90°). R
    maps the +x face's normal to −z, so the cube ends on its +x face. R is not a rotation about a
    horizontal axis, so one pivot about a bottom edge does not reach it. Finger 0 presses the top
    face and finger 1 the −y face, both from the pivot onward.
    """
    corner = np.array([HALF_EDGE, HALF_EDGE, -HALF_EDGE])
    R_z = RotationMatrix.MakeZRotation(np.deg2rad(30.0)).matrix()
    R = R_z @ _rotation_taking(_normal(TOP), _normal(0))
    on_corner = ObjectState((0, 2, BOTTOM))
    return Case(
        name="rotate_about_corner_onto_face_0",
        description="Pivots the cube toward +x, rotates it about its +x +y -z corner and sets it down "
        "on its +x face, turned by 30 degrees about z, with finger 0 on the top face and finger 1 on "
        "the -y face.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            on_corner,
            on_corner,
            ObjectState((0, 2)),
            ObjectState((0,)),
        ],
        finger_states=[
            (_free(TOP), _free(3)),
            (_contact(TOP), _contact(3)),
            (_contact(TOP), _contact(3)),
            (_contact(TOP), _contact(3)),
            (_contact(TOP), _contact(3)),
            (_contact(TOP), _contact(3)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [0.0, -0.15, 0.0]]),
        target_pose=pose_values(np.array([HALF_EDGE, HALF_EDGE, 0.0]) - R @ corner, R),
    )


def _normal(face: int) -> npt.NDArray[np.float64]:
    return PROBLEM.face(face)[0]


def _rotation_taking(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the rotation by 90° about k = a × b, which takes the unit vector a to the orthogonal
    unit vector b.

    With K = [k]× = b aᵀ − a bᵀ, Rodrigues' formula for 90° gives R = I + K + K².
    """
    K = np.outer(b, a) - np.outer(a, b)
    return np.eye(3) + K + K @ K
