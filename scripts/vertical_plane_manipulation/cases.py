"""Test cases for an object on a table in a vertical plane: each a problem and a fixed state sequence.

Faces of a box are numbered counterclockwise from the right face: right (0), top (1), left (2) and
bottom (3). Corner i is the start of face i, so corner 0 is the bottom right corner and corner 3 the
bottom left one. Poses are (x, z, θ), with PlanarPose.y as the height z, and finger positions are in
the object frame.
"""

import dataclasses
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    Hand,
    ObjectState,
    ParallelJawGripper,
    RoundingOptions,
    TableContact,
    TwoLinkArm,
    VerticalPlaneProblem,
    Wall,
    WallContact,
)

GRAVITY = 9.81
FINGER_RADIUS = 0.015
WORKSPACE_HALF_WIDTH = 0.5
OBJECT_DISPLACEMENT_WEIGHT = 100.0
ROTATION_CHANGE_WEIGHT = 100.0
FINGER_DISPLACEMENT_WEIGHT = 10.0
HAND_DISPLACEMENT_WEIGHT = 10 * FINGER_DISPLACEMENT_WEIGHT
HAND_INITIAL_POSE_WEIGHT = 10 * FINGER_DISPLACEMENT_WEIGHT
PARALLEL_JAW_GRIPPER = ParallelJawGripper(
    palm_width=0.35,
    jaw_length=0.1,
    palm_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
    opening_change_weight=FINGER_DISPLACEMENT_WEIGHT,
    rotates=False,
)
# The weight ρ_a of the change of a rotating jaw axis a. A turn of a by a small angle Δ then costs
# as much as a move of the palm by about Δ / √10 m.
GRIPPER_ROTATION_CHANGE_WEIGHT = 1.0
FORCE_WEIGHT = 1.0
TABLE_FORCE_WEIGHT = 0.1
# The arms' elbow angle margin ε, so that every elbow angle q₂ has |q₂| ∈ [ε, π − ε].
ELBOW_ANGLE_MARGIN = np.radians(10)
# The link lengths of the arms on a hand, in m. SHORT_HAND_ARM_LINK_LENGTH is 2/3 of
# HAND_ARM_LINK_LENGTH.
HAND_ARM_LINK_LENGTH = 0.1875
SHORT_HAND_ARM_LINK_LENGTH = HAND_ARM_LINK_LENGTH * 2 / 3
# The width and height of the hand, in m.
HAND_WIDTH = 0.3
HAND_HEIGHT = 0.04
# SNOPT's guess of the arms' angles from inverse kinematics, a cost on the change of each joint's
# r = (cos q, sin q) between consecutive knot points, and a cap on each joint's turn there.
ARM_ROUNDING_OPTIONS = RoundingOptions(
    arm_guess_from_inverse_kinematics=True,
    joint_angle_change_weight=1.0,
    max_joint_angle_change=np.radians(45),
)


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
        _pivot_one_finger_with_arm(),
        _pivot_two_fingers(),
        _pivot_two_fingers_with_arms(),
        _pivot_two_fingers_with_hand(),
        _pivot_two_fingers_with_fixed_hand(),
        _slide_box(),
        _grasp_and_lift_box(),
        _grasp_and_lift_box_with_arms(),
        _grasp_and_lift_box_with_fixed_hand(),
        _pick_up_card(),
        _pick_up_card_with_arms(),
        _pick_up_card_with_hand(),
        _pick_up_card_with_fixed_hand(),
        _reorient_box_90_degrees_with_hand(),
        _grasp_and_lift_box_with_parallel_jaw_gripper(),
        _pick_up_box_with_parallel_jaw_gripper(),
        _pick_up_card_with_parallel_jaw_gripper(),
        _pivot_against_wall_one_finger(),
        _pivot_against_wall_two_fingers(),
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
        contact_margin_from_face_ends=FINGER_RADIUS,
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
WALL_X = 0.2


def _against_wall(
    state: ObjectState, wall_contact: WallContact, wall_index: int, wall_sliding: int = 0
) -> ObjectState:
    return state._replace(
        wall_contact=wall_contact, wall_index=wall_index, wall_sliding=wall_sliding
    )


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


def _pivot_one_finger_with_arm() -> Case:
    pivot = _pivot_one_finger()
    return pivot._replace(
        name="pivot_one_finger_with_arm",
        description="The one-finger pivot with the finger at the tip of a two-link arm with its "
        "base at (0.04, 0.39), above the box, links of 0.225 m and the elbow to the right in W of "
        "the line from the base to the tip.",
        problem=dataclasses.replace(
            pivot.problem,
            arms=(
                _arm(
                    (0.04, 0.39),
                    (0.225, 0.225),
                    elbow_sign=-1,
                    shoulder_angle_range_degrees=(-105, -10),
                ),
            ),
        ),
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


def _arm(
    base: tuple[float, float],
    link_lengths: tuple[float, float],
    elbow_sign: int,
    shoulder_angle_range_degrees: tuple[float, float],
) -> TwoLinkArm:
    """Returns a TwoLinkArm with ELBOW_ANGLE_MARGIN and the shoulder angle range given in
    degrees."""
    return TwoLinkArm(
        base,
        link_lengths,
        elbow_sign,
        elbow_angle_margin=ELBOW_ANGLE_MARGIN,
        shoulder_angle_range=(
            np.radians(shoulder_angle_range_degrees[0]),
            np.radians(shoulder_angle_range_degrees[1]),
        ),
    )


def _with_arms(case: Case, arms: tuple[TwoLinkArm, ...], placement: str) -> Case:
    """Returns case with arms as its problem's arms, named <case name>_with_arms, with placement
    appended to its description."""
    return case._replace(
        name=f"{case.name}_with_arms",
        description=f"{case.description} Each finger is the tip of a two-link arm, {placement}",
        problem=dataclasses.replace(case.problem, arms=arms),
    )


def _pivot_two_fingers_with_arms() -> Case:
    return _with_arms(
        _pivot_two_fingers(),
        (
            _arm(
                (-0.25, 0.45),
                (0.225, 0.225),
                elbow_sign=1,
                shoulder_angle_range_degrees=(-125, -30),
            ),
            _arm(
                (0.1, 0.45),
                (0.1875, 0.1875),
                elbow_sign=-1,
                shoulder_angle_range_degrees=(-95, -40),
            ),
        ),
        "with bases above the box at (-0.25, 0.45) and (0.1, 0.45), the left arm's elbow left of "
        "the line from its base to its tip and the right arm's elbow right of it.",
    )


def _grasp_and_lift_box_with_arms() -> Case:
    return _with_arms(
        _grasp_and_lift_box(),
        (
            _arm(
                (-0.3, 0.41), (0.225, 0.225), elbow_sign=1, shoulder_angle_range_degrees=(-110, -55)
            ),
            _arm(
                (0.1, 0.41), (0.225, 0.225), elbow_sign=-1, shoulder_angle_range_degrees=(-85, -45)
            ),
        ),
        "with bases above the box at (-0.3, 0.41) and (0.1, 0.41), the left arm's elbow left of "
        "the line from its base to its tip and the right arm's elbow right of it.",
    )


def _pick_up_card_with_arms() -> Case:
    return _with_arms(
        _pick_up_card(),
        (
            _arm(
                (0.2, 0.35), (0.25, 0.25), elbow_sign=1, shoulder_angle_range_degrees=(-190, -135)
            ),
            _arm(
                (0.4, 0.35), (0.35, 0.35), elbow_sign=-1, shoulder_angle_range_degrees=(-105, -50)
            ),
        ),
        "with bases above and right of the card's target pose, at (0.2, 0.35) and (0.4, 0.35).",
    )


def _with_arms_on_hand(
    case: Case,
    name: str,
    link_length: float,
    hand_center: tuple[float, float],
    shoulder_angle_ranges_degrees: tuple[tuple[float, float], tuple[float, float]],
    hand_displacement_weight: float,
    hand_initial_pose_weight: float,
    is_pose_fixed: bool,
) -> Case:
    """Returns case, renamed to name, with each of its two fingers at the tip of a two-link arm on
    a HAND_WIDTH x HAND_HEIGHT hand.

    - Each link of each arm has length link_length.
    - The left finger's arm is based at the hand's left end, with its elbow left in W of the line
      from its base to its tip (elbow_sign 1). The right finger's arm is based at the hand's right
      end, with its elbow right of that line (elbow_sign −1).
    - shoulder_angle_ranges_degrees holds the range of the shoulder angle q₁ of the left arm, then
      of the right arm, in degrees.
    - The hand starts level with its center at hand_center. If is_pose_fixed, its pose is fixed at
      every knot point, and otherwise at the first knot point only.
    - The hand's displacement_weight is hand_displacement_weight and its initial_pose_weight is
      hand_initial_pose_weight.
    """
    if case.problem.num_fingers != 2:
        raise ValueError(
            f"Case {case.name} has {case.problem.num_fingers} fingers, and arms on a hand need "
            "two. Give a case with two fingers."
        )
    link_lengths = (link_length, link_length)
    left_range, right_range = shoulder_angle_ranges_degrees
    fixed_knot_points = "every knot point" if is_pose_fixed else "the first knot point only"
    return case._replace(
        name=name,
        description=f"{case.description} Each finger is the tip of a two-link arm with links of "
        f"{link_length:.4g} m, on a {HAND_WIDTH} x {HAND_HEIGHT} m hand that starts level with its "
        f"center at {hand_center}. The left finger's arm is based at the hand's left end and the "
        "right finger's at its right end. The left arm's elbow bends to the left in W and the "
        f"right arm's to the right. The hand's pose is fixed at {fixed_knot_points}. The "
        f"hand's displacement weight is {hand_displacement_weight:g} and its initial pose weight "
        f"{hand_initial_pose_weight:g}.",
        problem=dataclasses.replace(
            case.problem,
            arms=(
                _arm(
                    (-HAND_WIDTH / 2, 0.0),
                    link_lengths,
                    elbow_sign=1,
                    shoulder_angle_range_degrees=left_range,
                ),
                _arm(
                    (HAND_WIDTH / 2, 0.0),
                    link_lengths,
                    elbow_sign=-1,
                    shoulder_angle_range_degrees=right_range,
                ),
            ),
            hand=Hand(
                width=HAND_WIDTH,
                height=HAND_HEIGHT,
                initial_pose=PlanarPose(hand_center[0], hand_center[1], 0.0),
                displacement_weight=hand_displacement_weight,
                initial_pose_weight=hand_initial_pose_weight,
                is_pose_fixed=is_pose_fixed,
            ),
        ),
    )


def _pivot_two_fingers_with_hand() -> Case:
    return _with_arms_on_hand(
        _pivot_two_fingers(),
        "pivot_two_fingers_with_hand",
        link_length=HAND_ARM_LINK_LENGTH,
        hand_center=(0.0, 0.4),
        shoulder_angle_ranges_degrees=((-150, -55), (-85, -15)),
        hand_displacement_weight=HAND_DISPLACEMENT_WEIGHT,
        hand_initial_pose_weight=HAND_INITIAL_POSE_WEIGHT,
        is_pose_fixed=False,
    )


def _pivot_two_fingers_with_fixed_hand() -> Case:
    return _with_arms_on_hand(
        _pivot_two_fingers(),
        "pivot_two_fingers_with_fixed_hand",
        link_length=SHORT_HAND_ARM_LINK_LENGTH,
        hand_center=(0.05, 0.26),
        shoulder_angle_ranges_degrees=((-180, -20), (-145, 10)),
        hand_displacement_weight=HAND_DISPLACEMENT_WEIGHT,
        hand_initial_pose_weight=HAND_INITIAL_POSE_WEIGHT,
        is_pose_fixed=True,
    )


def _grasp_and_lift_box_with_fixed_hand() -> Case:
    return _with_arms_on_hand(
        _grasp_and_lift_box(),
        "grasp_and_lift_box_with_fixed_hand",
        link_length=SHORT_HAND_ARM_LINK_LENGTH,
        hand_center=(0.0, 0.26),
        shoulder_angle_ranges_degrees=((-165, -90), (-90, -15)),
        hand_displacement_weight=HAND_DISPLACEMENT_WEIGHT,
        hand_initial_pose_weight=HAND_INITIAL_POSE_WEIGHT,
        is_pose_fixed=True,
    )


def _pick_up_card_with_fixed_hand() -> Case:
    return _with_arms_on_hand(
        _pick_up_card(),
        "pick_up_card_with_fixed_hand",
        link_length=SHORT_HAND_ARM_LINK_LENGTH,
        hand_center=(0.1, 0.19),
        shoulder_angle_ranges_degrees=((-177, -36), (-116, -10)),
        hand_displacement_weight=HAND_DISPLACEMENT_WEIGHT,
        hand_initial_pose_weight=HAND_INITIAL_POSE_WEIGHT,
        is_pose_fixed=True,
    )


def _pick_up_card_with_hand() -> Case:
    return _with_arms_on_hand(
        _pick_up_card(),
        "pick_up_card_with_hand",
        link_length=SHORT_HAND_ARM_LINK_LENGTH,
        hand_center=(-0.05, 0.25),
        shoulder_angle_ranges_degrees=((-177, -36), (-116, -10)),
        hand_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
        hand_initial_pose_weight=0.0,
        is_pose_fixed=False,
    )


def _reorient_box_90_degrees() -> Case:
    """Returns the case of a 0.1 x 0.1 m box turned by −90 degrees onto its right face by two
    fingers, in 6 segments. The hand-picked sequence is flat on face 3 for two segments, a pivot
    about corner 0 for two and flat on face 0 for two. Finger 0 is beside face 2 and then on it.
    Finger 1 is beside face 0, then beside face 1 and then on it."""
    return Case(
        name="reorient_box_90_degrees",
        description="A 0.1 x 0.1 m box that starts flat on its bottom face, face 3, and ends flat "
        "on its right face, face 0, turned by -90 degrees, with its center 0.1 m to the right of "
        "its start, as after a pivot about its bottom right corner.",
        problem=box_problem(0.1, 0.1, 0.1, 2, 0.5, 0.5, np.inf),
        object_states=[_flat(3), _flat(3), _pivot(0), _pivot(0), _flat(0), _flat(0)],
        finger_states=[
            (_free(2), _free(0)),
            (_free(2), _free(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
            (_contact(2), _contact(1)),
        ],
        initial_pose=PlanarPose(0.0, 0.05, 0.0),
        initial_finger_positions=np.array([[-0.1, 0.0], [0.1, 0.0]]),
        target_pose=PlanarPose(0.1, 0.05, -np.pi / 2),
    )


def _reorient_box_90_degrees_with_hand() -> Case:
    return _with_arms_on_hand(
        _reorient_box_90_degrees(),
        "reorient_box_90_degrees_with_hand",
        link_length=SHORT_HAND_ARM_LINK_LENGTH,
        hand_center=(0.0, 0.22),
        shoulder_angle_ranges_degrees=((-180, -20), (-145, 10)),
        hand_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
        hand_initial_pose_weight=0.0,
        is_pose_fixed=False,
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


def _with_parallel_jaw_gripper(case: Case, jaw_length: float) -> Case:
    """Returns case with PARALLEL_JAW_GRIPPER with the given jaw_length, named
    <case name>_with_parallel_jaw_gripper, with a sentence on the gripper added to its description.
    The jaw length changes only the drawing of the jaws and the palm."""
    return case._replace(
        name=f"{case.name}_with_parallel_jaw_gripper",
        description=f"{case.description} The fingers are the jaw tips of a parallel-jaw gripper "
        f"with a palm {PARALLEL_JAW_GRIPPER.palm_width} m wide, so an opening of at most "
        f"{PARALLEL_JAW_GRIPPER.palm_width} m.",
        problem=dataclasses.replace(
            case.problem,
            parallel_jaw_gripper=dataclasses.replace(PARALLEL_JAW_GRIPPER, jaw_length=jaw_length),
        ),
    )


def _grasp_and_lift_box_with_parallel_jaw_gripper() -> Case:
    # The shortest jaw length, in steps of 5 mm from 0.05 m to 0.1 m, at which no drawn jaw or palm
    # comes within 5 mm of the box in the videos of the fixed and the rotating jaw axis.
    return _with_parallel_jaw_gripper(_grasp_and_lift_box(), jaw_length=0.075)


def _pick_up_box_with_parallel_jaw_gripper() -> Case:
    return _with_parallel_jaw_gripper(
        Case(
            name="pick_up_box",
            description="A 0.1 x 0.1 m box pushed by the left finger on its left face over the "
            "table's edge at x = 0.15 until it overhangs, then held between the fingers on its "
            "left and right faces, and lifted to 0.05 m above the table beyond the edge.",
            problem=box_problem(0.1, 0.1, 0.1, 2, 0.3, 1.0, 0.15),
            object_states=[
                _flat(3),
                _flat(3),
                _flat(3, sliding=1),
                _overhang(3, sliding=1),
                _overhang(3),
                NO_TABLE_CONTACT,
            ],
            finger_states=[
                (_free(2), _free(0)),
                (_contact(2), _free(0)),
                (_contact(2), _free(0)),
                (_contact(2), _free(0, beyond_table_edge=True)),
                (_contact(2), _contact(0, beyond_table_edge=True)),
                (_contact(2), _contact(0, beyond_table_edge=True)),
            ],
            initial_pose=PlanarPose(0.0, 0.05, 0.0),
            initial_finger_positions=np.array([[-0.1, 0.0], [0.1, 0.0]]),
            target_pose=PlanarPose(0.25, 0.1, 0.0),
        ),
        # The upper end of the search of _grasp_and_lift_box_with_parallel_jaw_gripper, since at
        # every jaw length of the search a drawn jaw or the palm comes within 5 mm of the box.
        jaw_length=0.1,
    )


def with_rotating_jaw_axis(case: Case) -> Case:
    """Returns case with its parallel-jaw gripper's jaw axis rotating, with the rotation change
    weight GRIPPER_ROTATION_CHANGE_WEIGHT, and a sentence on the rotation added to its
    description. Returns case as it is when its jaw axis already rotates."""
    gripper = case.problem.parallel_jaw_gripper
    if gripper is None:
        raise ValueError(f"Case {case.name} has no parallel-jaw gripper. Give a case with one.")
    if gripper.rotates:
        return case
    return case._replace(
        description=f"{case.description} The jaw axis rotates, at any angle.",
        problem=dataclasses.replace(
            case.problem,
            parallel_jaw_gripper=dataclasses.replace(
                gripper, rotates=True, rotation_change_weight=GRIPPER_ROTATION_CHANGE_WEIGHT
            ),
        ),
    )


def _pick_up_card_with_parallel_jaw_gripper() -> Case:
    return Case(
        name="pick_up_card_with_parallel_jaw_gripper",
        description="A 0.2 x 0.01 m card dragged by the upper jaw on its top face over the "
        "table's edge at x = 0.15, then pinched between the jaws on its top and bottom faces past "
        "the edge, and lifted. The fingers cannot touch the card's 0.01 m sides, since the "
        "contact point keeps the finger radius 0.015 m from the ends of its face. So the jaw axis "
        "rotates, at any angle, from horizontal at the start to vertical for the pinch, with "
        "jaw 0 the lower jaw. The palm is 0.12 m wide, which holds the start opening of 0.1 m and "
        "the pinch opening of 0.04 m, the card's thickness plus two finger radii.",
        problem=dataclasses.replace(
            box_problem(0.2, 0.01, 0.02, 2, 0.3, 1.0, 0.15),
            parallel_jaw_gripper=ParallelJawGripper(
                palm_width=0.12,
                jaw_length=0.1,
                palm_displacement_weight=FINGER_DISPLACEMENT_WEIGHT,
                opening_change_weight=FINGER_DISPLACEMENT_WEIGHT,
                rotates=True,
                rotation_change_weight=GRIPPER_ROTATION_CHANGE_WEIGHT,
            ),
        ),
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
            (_free(1), _contact(1)),
            (_free(0, beyond_table_edge=True), _contact(1)),
            (_free(3, beyond_table_edge=True), _contact(1)),
            (_contact(3, beyond_table_edge=True), _contact(1)),
            (_contact(3, beyond_table_edge=True), _contact(1)),
        ],
        initial_pose=PlanarPose(0.0, 0.005, 0.0),
        initial_finger_positions=np.array([[-0.05, 0.06], [0.05, 0.06]]),
        target_pose=PlanarPose(0.2, 0.05, 0.0),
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


def _box_next_to_wall(num_fingers: int) -> VerticalPlaneProblem:
    return dataclasses.replace(
        box_problem(0.2, 0.1, 0.1, num_fingers, 0.5, 0.5, np.inf), wall=Wall(WALL_X, 0.5)
    )


PIVOT_ON_CORNER_0_AGAINST_WALL = _against_wall(_pivot(0), WallContact.CORNER, 1)
PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL = _against_wall(
    _pivot(0)._replace(sliding=-1), WallContact.CORNER, 1, wall_sliding=-1
)


def _pivot_against_wall_one_finger() -> Case:
    return Case(
        name="pivot_against_wall_one_finger",
        description="A 0.2 x 0.1 m box lying 0.05 m from a wall at x = 0.2, tipped up by one finger "
        "onto its short side, with its top face against the wall. The finger on the top face turns "
        "the box about its bottom right corner until the top right corner touches the wall, then "
        "further, with the bottom right corner sliding left on the table and the top right corner "
        "sliding down the wall. The box rests against the wall while the finger moves to the left "
        "face, which finishes the turn.",
        problem=_box_next_to_wall(1),
        object_states=[
            _flat(3),
            _pivot(0),
            PIVOT_ON_CORNER_0_AGAINST_WALL,
            PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL,
            PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL,
            PIVOT_ON_CORNER_0_AGAINST_WALL,
            PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL,
            _against_wall(_flat(0), WallContact.CORNER, 1),
        ],
        finger_states=[
            (_free(1),),
            (_contact(1),),
            (_contact(1),),
            (_contact(1),),
            (_contact(1),),
            (_free(1),),
            (_free(2),),
            (_contact(2),),
        ],
        initial_pose=PlanarPose(0.05, 0.05, 0.0),
        initial_finger_positions=np.array([[0.0, 0.15]]),
        target_pose=PlanarPose(WALL_X - 0.05, 0.1, -np.pi / 2),
    )


def _pivot_against_wall_two_fingers() -> Case:
    return Case(
        name="pivot_against_wall_two_fingers",
        description="The same tip-up against the wall with two fingers: one on the top face turns "
        "the box, and one on the left face takes over before the top face reaches the wall.",
        problem=_box_next_to_wall(2),
        object_states=[
            _flat(3),
            _pivot(0),
            PIVOT_ON_CORNER_0_AGAINST_WALL,
            PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL,
            PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL,
            PIVOT_ON_CORNER_0_SLIDING_AGAINST_WALL,
            _against_wall(_flat(0), WallContact.CORNER, 1),
        ],
        finger_states=[
            (_free(1), _free(2)),
            (_contact(1), _free(2)),
            (_contact(1), _contact(2)),
            (_contact(1), _contact(2)),
            (_free(1), _contact(2)),
            (_free(2), _contact(2)),
            (_free(2), _contact(2)),
        ],
        initial_pose=PlanarPose(0.05, 0.05, 0.0),
        initial_finger_positions=np.array([[0.0, 0.15], [-0.2, 0.0]]),
        target_pose=PlanarPose(WALL_X - 0.05, 0.1, -np.pi / 2),
    )
