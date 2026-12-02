"""Test cases for an object on a table in a vertical plane: each a problem and a fixed state sequence.

Faces of a box are numbered counterclockwise from the right face: right (0), top (1), left (2) and
bottom (3). Corner i is the start of face i, so corner 0 is the bottom right corner and corner 3 the
bottom left one. Poses are (x, z, θ), with PlanarPose.y as the height z, and finger positions are in
the object frame.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    TableContact,
    VerticalPlaneProblem,
)

GRAVITY = 9.81
FINGER_RADIUS = 0.015
WORKSPACE_HALF_WIDTH = 0.5
OBJECT_DISPLACEMENT_WEIGHT = 100.0
ROTATION_CHANGE_WEIGHT = 100.0
FINGER_DISPLACEMENT_WEIGHT = 10.0
FORCE_WEIGHT = 1.0
TABLE_FORCE_WEIGHT = 0.1


class Case(NamedTuple):
    """A problem with one object state and one state per finger per segment, and its start and goal."""

    name: str
    description: str
    problem: VerticalPlaneProblem
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    initial_pose: PlanarPose
    initial_finger_positions: npt.NDArray[np.float64]
    target_pose: PlanarPose


def all_cases() -> list[Case]:
    return [
        _pivot_one_finger(),
        _pivot_two_fingers(),
        _slide_box(),
        _grasp_and_lift_box(),
        _pick_up_card(),
        _flip_box_two_fingers(),
        _pick_up_box(),
    ]


def box_problem(
    width: float,
    height: float,
    mass: float,
    num_fingers: int,
    table_friction_coeff: float,
    finger_object_friction_coeff: float,
    table_edge_x: float,
) -> VerticalPlaneProblem:
    half_width, half_height = width / 2, height / 2
    return VerticalPlaneProblem(
        object_vertices=np.array(
            [
                [half_width, -half_height],
                [half_width, half_height],
                [-half_width, half_height],
                [-half_width, -half_height],
            ]
        ),
        mass=mass,
        gravity=GRAVITY,
        table_friction_coeff=table_friction_coeff,
        table_edge_x=table_edge_x,
        num_fingers=num_fingers,
        finger_radius=FINGER_RADIUS,
        finger_object_friction_coeff=finger_object_friction_coeff,
        workspace_half_width=WORKSPACE_HALF_WIDTH,
        object_displacement_weight=OBJECT_DISPLACEMENT_WEIGHT,
        rotation_change_weight=ROTATION_CHANGE_WEIGHT,
        finger_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
        force_weight=FORCE_WEIGHT,
        table_force_weight=TABLE_FORCE_WEIGHT,
    )


def _flat(face: int, sliding: int = 0) -> ObjectState:
    return ObjectState(TableContact.FLAT, face, sliding)


def _pivot(corner: int) -> ObjectState:
    return ObjectState(TableContact.PIVOT, corner, 0)


def _overhang(face: int, sliding: int = 0) -> ObjectState:
    return ObjectState(TableContact.OVERHANG, face, sliding)


NO_TABLE_CONTACT = ObjectState(TableContact.NONE, 0, 0)


def _free(face: int, beyond_table_edge: bool = False) -> FingerState:
    return FingerState(face, False, beyond_table_edge)


def _contact(face: int, beyond_table_edge: bool = False) -> FingerState:
    return FingerState(face, True, beyond_table_edge)


def _pivot_one_finger() -> Case:
    return Case(
        name="pivot_one_finger",
        description="A 0.2 x 0.1 m box pivoted by -90 degrees about its bottom right corner onto its short "
        "side, with one finger pressing the top face.",
        problem=box_problem(0.2, 0.1, 0.1, 1, 0.5, 0.5, np.inf),
        object_states=[_flat(3), _flat(3), _pivot(0), _pivot(0), _flat(0)],
        finger_states=[(_free(2),), (_free(1),), (_contact(1),), (_contact(1),), (_contact(1),)],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.2, 0.0]]),
        target_pose=PlanarPose(0.15, 0.1, -np.pi / 2),
    )


def _pivot_two_fingers() -> Case:
    return Case(
        name="pivot_two_fingers",
        description="The same pivot with two fingers, one on the left face and one on the top face.",
        problem=box_problem(0.2, 0.1, 0.1, 2, 0.5, 0.5, np.inf),
        object_states=[_flat(3), _flat(3), _pivot(0), _pivot(0), _flat(0)],
        finger_states=[
            (_free(2), _free(1)),
            (_free(2), _free(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
        ],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.2, 0.0], [0.0, 0.15]]),
        target_pose=PlanarPose(0.15, 0.1, -np.pi / 2),
    )


def _slide_box() -> Case:
    return Case(
        name="slide_box",
        description="A 0.2 x 0.1 m box pushed 0.1 m to the right along the table by one finger on "
        "its left face, with the table contact sliding.",
        problem=box_problem(0.2, 0.1, 0.1, 1, 0.5, 0.5, np.inf),
        object_states=[_flat(3), _flat(3, sliding=1), _flat(3, sliding=1), _flat(3, sliding=1)],
        finger_states=[(_free(2),), (_contact(2),), (_contact(2),), (_contact(2),)],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.2, 0.0]]),
        target_pose=PlanarPose(0.1, 0.05, 0.0),
    )


def _grasp_and_lift_box() -> Case:
    return Case(
        name="grasp_and_lift_box",
        description="A 0.1 x 0.1 m box squeezed between two fingers on its left and right faces and "
        "lifted 0.05 m off the table.",
        problem=box_problem(0.1, 0.1, 0.1, 2, 0.5, 0.5, np.inf),
        object_states=[_flat(3), _flat(3), NO_TABLE_CONTACT, NO_TABLE_CONTACT],
        finger_states=[
            (_free(2), _free(0)),
            (_contact(2), _contact(0)),
            (_contact(2), _contact(0)),
            (_contact(2), _contact(0)),
        ],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.15, 0.0], [0.15, 0.0]]),
        target_pose=PlanarPose(0.0, 0.1, 0.0),
    )


def _pick_up_card() -> Case:
    return Case(
        name="pick_up_card",
        description="A 0.2 x 0.01 m card dragged by one finger on its top face over the table's "
        "edge at x = 0.15, then pinched from below by the second finger past the edge, and lifted.",
        problem=box_problem(0.2, 0.01, 0.02, 2, 0.3, 1.0, 0.15),
        object_states=[
            _flat(3),
            _flat(3, sliding=1),
            _overhang(3, sliding=1),
            _overhang(3),
            _overhang(3),
            NO_TABLE_CONTACT,
        ],
        finger_states=[
            (_free(1), _free(1)),
            (_contact(1), _free(0)),
            (_contact(1), _free(0, beyond_table_edge=True)),
            (_contact(1), _free(3, beyond_table_edge=True)),
            (_contact(1), _contact(3, beyond_table_edge=True)),
            (_contact(1), _contact(3, beyond_table_edge=True)),
        ],
        initial_pose=PlanarPose(0.0, 0.005, 0.0),
        initial_finger_positions=np.array([[-0.05, 0.06], [0.08, 0.06]]),
        target_pose=PlanarPose(0.2, 0.05, 0.0),
    )


def _flip_box_two_fingers() -> Case:
    return Case(
        name="flip_box_two_fingers",
        description="A 0.2 x 0.1 m box turned by -180 degrees from its bottom face onto its top face, "
        "pivoted by two fingers first about corner 0 onto its right face and then about corner 1, "
        "with the fingers moving to the next faces in between.",
        problem=box_problem(0.2, 0.1, 0.1, 2, 0.5, 0.5, np.inf),
        object_states=[
            _flat(3),
            _flat(3),
            _pivot(0),
            _pivot(0),
            _flat(0),
            _flat(0),
            _flat(0),
            _pivot(1),
            _pivot(1),
            _flat(1),
        ],
        finger_states=[
            (_free(2), _free(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
            (_free(2), _free(1)),
            (_free(3), _free(2)),
            (_contact(3), _contact(2)),
            (_contact(3), _contact(2)),
            (_contact(3), _contact(2)),
            (_contact(3), _contact(2)),
        ],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.2, 0.0], [0.0, 0.15]]),
        target_pose=PlanarPose(0.3, 0.05, -np.pi),
    )


def _pick_up_box() -> Case:
    return Case(
        name="pick_up_box",
        description="The card's task with a 0.1 x 0.1 m box: dragged by one finger on its top face "
        "over the table's edge at x = 0.15, pinched from below by the second finger past the edge, "
        "and lifted.",
        problem=box_problem(0.1, 0.1, 0.1, 2, 0.3, 1.0, 0.15),
        object_states=[
            _flat(3),
            _flat(3, sliding=1),
            _overhang(3, sliding=1),
            _overhang(3),
            _overhang(3),
            NO_TABLE_CONTACT,
        ],
        finger_states=[
            (_free(1), _free(1)),
            (_contact(1), _free(0)),
            (_contact(1), _free(0, beyond_table_edge=True)),
            (_contact(1), _free(3, beyond_table_edge=True)),
            (_contact(1), _contact(3, beyond_table_edge=True)),
            (_contact(1), _contact(3, beyond_table_edge=True)),
        ],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.02, 0.1], [0.03, 0.1]]),
        target_pose=PlanarPose(0.25, 0.1, 0.0),
    )
