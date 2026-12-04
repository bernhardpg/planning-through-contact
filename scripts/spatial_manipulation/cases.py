"""Test cases for a cube on a table in 3D with two fingers, each a fixed state sequence and a
target.

The cube has edge 0.1 m and mass 0.1 kg and starts flat on its −z face, with its center at
(0, 0, 0.05) and R = I. Faces are numbered +x (0), −x (1), +y (2), −y (3), +z (4), −z (5). Finger
positions are in the object frame. Each case holds the problem it is posed in: PROBLEM, with
allow_table_sliding, allow_table_sliding_while_turning or table_edge_x set where the case needs
them. In the cases posed in PROBLEM, the table contacts only stick, so the cube moves only by pivots
about bottom edges and rotations about bottom corners.
"""

import dataclasses
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from pydrake.math import RotationMatrix

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.spatial.spatial_manipulation import (
    SLIDING_WHILE_TURNING,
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
TABLE_EDGE_X = 0.08


class Case(NamedTuple):
    """A fixed state sequence with its start and target, and the problem it is posed in."""

    name: str
    description: str
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    initial_finger_positions: npt.NDArray[np.float64]
    target_pose: npt.NDArray[np.float64]
    problem: SpatialManipulationProblem = PROBLEM


def all_cases() -> list[Case]:
    return [
        *(_pivot_onto_side_face(face) for face in range(4)),
        _flip_about_y(),
        _pivot_onto_x_then_y(),
        _rotate_about_corner_onto_face_0(),
        _pivot_three_times_toward_x(),
        _pivot_by_45_degrees_onto_edge(),
        _pivot_onto_x_then_y_then_x(),
        _pivot_onto_x_then_rotate_about_corner(),
        _slide_along_y_then_pivot_onto_x(),
        _push_and_turn_by_90_degrees(),
        _push_over_table_edge_then_lift(),
        _rotate_about_corner_onto_face_2(),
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


def _pivot_three_times_toward_x() -> Case:
    """Pivots the cube by 90° toward +x three times, so that it ends at (0.3, 0, 0.05) on its −x
    face.

    The first two pivots are those of _flip_about_y. In the third, the original −z face is on top
    and finger 0 presses it. Finger 1 moves to the +y side, since the −x face ends on the table.
    """
    quarter = _rotation_taking(_normal(TOP), _normal(0))
    return Case(
        name="pivot_three_times_toward_x",
        description="Pivots the cube by 90 degrees toward +x three times, so that it ends 0.3 m along "
        "x on its -x face, with finger 0 on the top face in the first and third pivots and finger 1 "
        "on the -x face in the second.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            ObjectState((0, BOTTOM)),
            ObjectState((0,)),
            ObjectState((0, TOP)),
            ObjectState((0, TOP)),
            ObjectState((TOP,)),
            ObjectState((1, TOP)),
            ObjectState((1, TOP)),
            ObjectState((1,)),
        ],
        finger_states=[
            (_free(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_free(TOP), _contact(1)),
            (_free(2), _contact(1)),
            (_free(2), _contact(1)),
            (_free(BOTTOM), _free(1)),
            (_contact(BOTTOM), _free(2)),
            (_contact(BOTTOM), _free(2)),
            (_contact(BOTTOM), _free(2)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [-0.15, 0.0, 0.0]]),
        target_pose=pose_values(np.array([6 * HALF_EDGE, 0.0, HALF_EDGE]), quarter @ quarter @ quarter),
    )


def _pivot_by_45_degrees_onto_edge() -> Case:
    """Pivots the cube by 45° toward +x about its bottom edge on face 0 and holds it there, on the
    edge, with its center above the edge.

    Finger 0 presses the top face and finger 1 the −x face.
    """
    R = np.asarray(RotationMatrix.MakeYRotation(np.deg2rad(45.0)).matrix(), dtype=np.float64)
    edge = np.array([HALF_EDGE, 0.0, -HALF_EDGE])
    on_edge = ObjectState((0, BOTTOM))
    return Case(
        name="pivot_by_45_degrees_onto_edge",
        description="Pivots the cube by 45 degrees toward +x and holds it on its bottom edge on face 0, "
        "with finger 0 on the top face and finger 1 on the -x face.",
        object_states=[ObjectState((BOTTOM,)), on_edge, on_edge, on_edge],
        finger_states=[
            (_free(TOP), _free(1)),
            (_contact(TOP), _contact(1)),
            (_contact(TOP), _contact(1)),
            (_contact(TOP), _contact(1)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [-0.15, 0.0, 0.0]]),
        target_pose=pose_values(np.array([HALF_EDGE, 0.0, 0.0]) - R @ edge, R),
    )


def _pivot_onto_x_then_y_then_x() -> Case:
    """Pivots the cube by 90° toward +x, then toward +y, then toward +x again, so that it ends at
    (0.2, 0.1, 0.05).

    The first two pivots are those of _pivot_onto_x_then_y. In the third, the cube rests on face 2
    and pivots about its edge with face 4, which faces +x, while finger 0 presses face 3, which is on
    top.
    """
    to_x = _rotation_taking(_normal(TOP), _normal(0))
    to_y = _rotation_taking(_normal(TOP), _normal(2))
    return Case(
        name="pivot_onto_x_then_y_then_x",
        description="Pivots the cube toward +x, then toward +y, then toward +x again, so that it ends "
        "translated by (0.2, 0.1), with finger 0 on the top face in the first and third pivots and "
        "finger 1 on the -x face in the second.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            ObjectState((0, BOTTOM)),
            ObjectState((0,)),
            ObjectState((0, 2)),
            ObjectState((0, 2)),
            ObjectState((2,)),
            ObjectState((2, 4)),
            ObjectState((2, 4)),
            ObjectState((4,)),
        ],
        finger_states=[
            (_free(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_contact(TOP), _free(1)),
            (_free(TOP), _contact(1)),
            (_free(TOP), _contact(1)),
            (_free(TOP), _contact(1)),
            (_free(3), _contact(1)),
            (_contact(3), _free(1)),
            (_contact(3), _free(1)),
            (_contact(3), _free(1)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [-0.15, 0.0, 0.0]]),
        target_pose=pose_values(np.array([4 * HALF_EDGE, 2 * HALF_EDGE, HALF_EDGE]), to_x @ to_y @ to_x),
    )


def _pivot_onto_x_then_rotate_about_corner() -> Case:
    """Pivots the cube by 90° toward +x onto face 0, then does the motion of
    _rotate_about_corner_onto_face_0 from there: it tips toward +x onto the corner shared by faces
    0, 2 and 4, rotates about it, and sets the cube down on face 4, turned by 30° about z.

    The corner stays at (0.15, 0.05, 0) in the second motion. The target rotation is
    R = R_z(30°) R_y(90°) R_y(90°). Finger 0 presses the top face in the first pivot and face 1,
    which the first pivot turns to the top, in the second motion. Finger 1 presses face 3, which
    faces −y, in the second motion.
    """
    to_x = _rotation_taking(_normal(TOP), _normal(0))
    turn = RotationMatrix.MakeZRotation(np.deg2rad(30.0)).matrix() @ to_x
    corner = np.array([3 * HALF_EDGE, HALF_EDGE, 0.0])
    on_corner = ObjectState((0, 2, 4))
    return Case(
        name="pivot_onto_x_then_rotate_about_corner",
        description="Pivots the cube toward +x onto face 0, then pivots it toward +x again, rotates it "
        "about a bottom corner and sets it down on face 4, turned by 30 degrees about z, with finger 0 "
        "on the top face and finger 1 on the -y face.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            ObjectState((0, BOTTOM)),
            ObjectState((0,)),
            ObjectState((0,)),
            ObjectState((0, 4)),
            on_corner,
            on_corner,
            ObjectState((2, 4)),
            ObjectState((4,)),
        ],
        finger_states=[
            (_free(TOP), _free(3)),
            (_contact(TOP), _free(3)),
            (_contact(TOP), _free(3)),
            (_free(TOP), _free(3)),
            (_free(1), _free(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
        ],
        initial_finger_positions=np.array([[0.0, 0.0, 0.15], [0.0, -0.15, 0.0]]),
        target_pose=pose_values(
            corner + turn @ np.array([-HALF_EDGE, -HALF_EDGE, HALF_EDGE]), turn @ to_x
        ),
    )


def _rotate_about_corner_onto_face_2() -> Case:
    """Tips the cube onto its +x +y −z corner, rotates it about the corner and sets it down on its
    +y face, turned by −45° about z.

    The cube pivots about its bottom edge on face 2, then rests on the corner shared by faces 0, 2
    and 5 and rotates about it, then pivots about the edge shared by faces 0 and 2 onto face 2. The
    corner stays at (0.05, 0.05, 0) throughout. The target rotation is R = R_z(−45°) R_x(−90°),
    where R_x(−90°) takes the top face's normal to +y. R maps the +y face's normal to −z, so the
    cube ends on its +y face, translated along x and y. Finger 0 presses the top face and finger 1
    the −y face.
    """
    corner = np.array([HALF_EDGE, HALF_EDGE, -HALF_EDGE])
    R_z = RotationMatrix.MakeZRotation(np.deg2rad(-45.0)).matrix()
    R = R_z @ _rotation_taking(_normal(TOP), _normal(2))
    on_corner = ObjectState((0, 2, BOTTOM))
    return Case(
        name="rotate_about_corner_onto_face_2",
        description="Tips the cube onto its +x +y -z corner, rotates it about the corner and sets it "
        "down on its +y face, turned by -45 degrees about z, with finger 0 on the top face and finger "
        "1 on the -y face.",
        object_states=[
            ObjectState((BOTTOM,)),
            ObjectState((2, BOTTOM)),
            on_corner,
            on_corner,
            ObjectState((0, 2)),
            ObjectState((2,)),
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


def _slide_along_y_then_pivot_onto_x() -> Case:
    """Pushes the cube by 0.15 m along +y, sliding flat on its bottom face, then pivots it by 90°
    toward +x onto face 0, so that it ends at (0.1, 0.15, 0.05).

    Finger 0 pushes the −y face while the cube slides, and finger 1 presses the −x face in the
    pivot. The problem has allow_table_sliding.
    """
    sliding = ObjectState((BOTTOM,), (0, 1, 0))
    return Case(
        name="slide_along_y_then_pivot_onto_x",
        description="Pushes the cube 0.15 m along +y, sliding on its bottom face, then pivots it by 90 "
        "degrees toward +x onto face 0, with finger 0 on the -y face in the push and finger 1 on the -x "
        "face in the pivot.",
        object_states=[
            ObjectState((BOTTOM,)),
            sliding,
            sliding,
            ObjectState((BOTTOM,)),
            ObjectState((0, BOTTOM)),
            ObjectState((0, BOTTOM)),
            ObjectState((0,)),
        ],
        finger_states=[
            (_free(3), _free(1)),
            (_contact(3), _free(1)),
            (_contact(3), _free(1)),
            (_free(3), _free(1)),
            (_free(3), _contact(1)),
            (_free(3), _contact(1)),
            (_free(3), _contact(1)),
        ],
        initial_finger_positions=np.array([[0.0, -0.15, 0.0], [-0.15, 0.0, 0.0]]),
        target_pose=pose_values(
            np.array([2 * HALF_EDGE, 0.15, HALF_EDGE]), _rotation_taking(_normal(TOP), _normal(0))
        ),
        problem=dataclasses.replace(PROBLEM, allow_table_sliding=True),
    )


def _push_and_turn_by_90_degrees() -> Case:
    """Pushes the cube across the table to (0.15, 0.1, 0.05) while it turns by 90° about z, sliding
    flat on its bottom face.

    Finger 0 pushes the −x face and finger 1 the −y face while the cube slides. The problem has
    allow_table_sliding_while_turning.
    """
    turning = ObjectState((BOTTOM,), SLIDING_WHILE_TURNING)
    return Case(
        name="push_and_turn_by_90_degrees",
        description="Pushes the cube across the table by (0.15, 0.1) while it turns by 90 degrees about "
        "z, sliding on its bottom face, with finger 0 on the -x face and finger 1 on the -y face.",
        object_states=[ObjectState((BOTTOM,)), turning, turning, turning, ObjectState((BOTTOM,))],
        finger_states=[
            (_free(1), _free(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
            (_contact(1), _contact(3)),
        ],
        initial_finger_positions=np.array([[-0.15, 0.0, 0.0], [0.0, -0.15, 0.0]]),
        target_pose=pose_values(
            np.array([0.15, 0.1, HALF_EDGE]),
            np.asarray(RotationMatrix.MakeZRotation(np.deg2rad(90.0)).matrix(), dtype=np.float64),
        ),
        problem=dataclasses.replace(PROBLEM, allow_table_sliding_while_turning=True),
    )


def _push_over_table_edge_then_lift() -> Case:
    """Pushes the cube along +x until it overhangs the table's edge at x = TABLE_EDGE_X, then grasps
    it and lifts it by 0.05 m.

    Finger 0 pushes the −x face. Finger 1 starts below the table top and beyond the edge, moves under
    the overhanging part of the bottom face and presses it from below. The two fingers then lift
    the cube. The problem has allow_table_sliding and table_edge_x = TABLE_EDGE_X.
    """
    slide = ObjectState((BOTTOM,), (1, 0, 0))
    below_edge = FingerState(BOTTOM, True, beyond_table_edge=True)
    return Case(
        name="push_over_table_edge_then_lift",
        description="Pushes the cube along +x until it overhangs the table's edge, then grasps it with "
        "finger 0 on the -x face and finger 1 under the bottom face beyond the edge and lifts it by "
        "0.05 m.",
        object_states=[
            ObjectState((BOTTOM,)),
            slide,
            ObjectState((BOTTOM,), (1, 0, 0), overhang_face=0),
            ObjectState((BOTTOM,), overhang_face=0),
            ObjectState(()),
            ObjectState(()),
        ],
        finger_states=[
            (_free(1), FingerState(0, False, beyond_table_edge=True)),
            (_contact(1), FingerState(BOTTOM, False, beyond_table_edge=True)),
            (_contact(1), FingerState(BOTTOM, False, beyond_table_edge=True)),
            (_contact(1), below_edge),
            (_contact(1), below_edge),
            (_contact(1), below_edge),
        ],
        initial_finger_positions=np.array([[-0.15, 0.0, 0.0], [0.2, 0.0, -0.1]]),
        target_pose=pose_values(np.array([0.07, 0.0, 2 * HALF_EDGE]), np.eye(3)),
        problem=dataclasses.replace(PROBLEM, allow_table_sliding=True, table_edge_x=TABLE_EDGE_X),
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
