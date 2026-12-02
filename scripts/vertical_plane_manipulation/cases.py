"""Test cases for an object on a table in a vertical plane: each a problem and a fixed state sequence.

Faces are numbered counterclockwise, and corner i is the start of face i. A box has the faces right
(0), top (1), left (2) and bottom (3), so corner 0 is the bottom right corner and corner 3 the bottom
left one. Every other object starts with face 0 going up from its bottom right corner, corner 0,
and the bottom face last. Poses are (x, z, θ), with PlanarPose.y as the height z, and finger
positions are in the object frame, whose origin is the center of mass.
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
        _tip_triangle(),
        _roll_hexagon(),
        _tip_trapezoid(),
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
    return polygon_problem(
        np.array(
            [
                [half_width, -half_height],
                [half_width, half_height],
                [-half_width, half_height],
                [-half_width, -half_height],
            ]
        ),
        np.zeros(2),
        mass,
        num_fingers,
        table_friction_coeff,
        finger_object_friction_coeff,
        table_edge_x,
    )


def polygon_problem(
    vertices: npt.NDArray[np.float64],
    center_of_mass: npt.NDArray[np.float64],
    mass: float,
    num_fingers: int,
    table_friction_coeff: float,
    finger_object_friction_coeff: float,
    table_edge_x: float,
) -> VerticalPlaneProblem:
    """Returns the problem of the convex polygon with the given vertices, counterclockwise, and
    center of mass, both in any one frame. The object frame has its origin at the center of mass."""
    return VerticalPlaneProblem(
        object_vertices=vertices - center_of_mass,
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


def _pose_tipped_onto_face(
    problem: VerticalPlaneProblem, pose: PlanarPose, corner: int, face: int
) -> PlanarPose:
    """Returns the pose with face down on the table and the corner where it is at pose.

    Face i is down when R(θ) nᵢ = (0, −1), where nᵢ is its outward normal, so θ = −π/2 − ∠nᵢ, with
    ∠nᵢ the angle of nᵢ. The position is p = w − R(θ) c, where c is the corner in the object frame
    and w the corner in the world frame at pose.
    """
    _, _, normal = problem.face(face)
    theta = -np.pi / 2 - np.arctan2(normal[1], normal[0])
    corner_B = problem.object_vertices[corner]
    corner_W = np.array([pose.x, pose.y]) + _rotation(pose.theta) @ corner_B
    position = corner_W - _rotation(theta) @ corner_B
    return PlanarPose(position[0], position[1], theta)


def _rotation(theta: float) -> npt.NDArray[np.float64]:
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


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


def _tip_triangle() -> Case:
    side = 0.15
    height = side * np.sqrt(3) / 2
    problem = polygon_problem(
        np.array([[side / 2, 0.0], [0.0, height], [-side / 2, 0.0]]),
        np.array([0.0, height / 3]),
        0.1,
        1,
        1.0,
        0.5,
        np.inf,
    )
    initial_pose = PlanarPose(0.0, height / 3, 0.0)
    return Case(
        name="tip_triangle",
        description="An equilateral triangle of side 0.15 m tipped by -120 degrees about its bottom "
        "right corner from its bottom face onto its right face, with one finger on its left face. The "
        "table's friction coefficient is 1, since with 0.5 the restriction of this sequence is "
        "infeasible.",
        problem=problem,
        object_states=[_flat(2), _flat(2), _pivot(0), _pivot(0), _pivot(0), _flat(0)],
        finger_states=[
            (_free(1),),
            (_free(1),),
            (_contact(1),),
            (_contact(1),),
            (_contact(1),),
            (_contact(1),),
        ],
        initial_pose=initial_pose,
        initial_finger_positions=np.array([[-0.15, 0.0]]),
        target_pose=_pose_tipped_onto_face(problem, initial_pose, corner=0, face=0),
    )


def _roll_hexagon() -> Case:
    side = 0.06
    angles = np.deg2rad(-60.0 + 60.0 * np.arange(6))
    problem = polygon_problem(
        side * np.column_stack([np.cos(angles), np.sin(angles)]),
        np.zeros(2),
        0.1,
        1,
        0.5,
        0.5,
        np.inf,
    )
    initial_pose = PlanarPose(0.0, side * np.sqrt(3) / 2, 0.0)
    return Case(
        name="roll_hexagon",
        description="A regular hexagon of side 0.06 m rolled by -60 degrees about its bottom right "
        "corner from its bottom face onto the next face, with one finger on its upper left face.",
        problem=problem,
        object_states=[_flat(5), _flat(5), _pivot(0), _pivot(0), _flat(0)],
        finger_states=[
            (_free(3),),
            (_free(3),),
            (_contact(3),),
            (_contact(3),),
            (_contact(3),),
        ],
        initial_pose=initial_pose,
        initial_finger_positions=np.array([[-0.12, 0.03]]),
        target_pose=_pose_tipped_onto_face(problem, initial_pose, corner=0, face=0),
    )


def _tip_trapezoid() -> Case:
    # The trapezoid is a 0.1 x 0.1 m square with a right triangle of legs 0.1 m on its left, so its
    # center of mass is the area-weighted mean (2 (0.05, 0.05) + (−0.1/3, 0.1/3)) / 3.
    center_of_mass = np.array([1 / 45, 2 / 45])
    problem = polygon_problem(
        np.array([[0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [-0.1, 0.0]]),
        center_of_mass,
        0.1,
        1,
        0.5,
        0.5,
        np.inf,
    )
    initial_pose = PlanarPose(0.0, center_of_mass[1], 0.0)
    return Case(
        name="tip_trapezoid",
        description="A right trapezoid, 0.2 m at the bottom, 0.1 m at the top and 0.1 m high, with "
        "the slanted face on the left and its center of mass 0.078 m left of the bottom right "
        "corner, tipped by -90 degrees about that corner onto its right face, with one finger on "
        "its top face.",
        problem=problem,
        object_states=[_flat(3), _flat(3), _pivot(0), _pivot(0), _flat(0)],
        finger_states=[(_free(2),), (_free(1),), (_contact(1),), (_contact(1),), (_contact(1),)],
        initial_pose=initial_pose,
        initial_finger_positions=np.array([[-0.2, 0.0]]),
        target_pose=_pose_tipped_onto_face(problem, initial_pose, corner=0, face=0),
    )
