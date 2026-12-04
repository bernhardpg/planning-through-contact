import contextlib
import dataclasses
from typing import Any

import numpy as np
import pytest
from pydrake.solvers import MathematicalProgram, MosekSolver, SolverOptions

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.time_expanded_graph import is_infeasible
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    Hand,
    ObjectState,
    ParallelJawGripper,
    RelaxationMethod,
    TableContact,
    TwoLinkArm,
    VerticalPlaneProblem,
    add_orientation_of_face_on_table,
    all_object_states,
    object_next_states,
    pose_values,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    NoPathThroughGraphsError,
    _add_graphs,
    _allows_transition,
    _contact_face_program,
    _every_plan_slides_or_lifts,
    _pair_program,
    _contact_faces_by_segment,
    _summed_finger_wrench_set,
    plan,
    plan_object_states,
    plan_object_states_then_fingers,
)
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    FORCE_COMPONENT_BOUND,
)

FLAT = ObjectState(TableContact.FLAT, 3, 0)
FLAT_SLIDING_RIGHT = ObjectState(TableContact.FLAT, 3, 1)
PIVOT = ObjectState(TableContact.PIVOT, 0, 0)


# TODO: Move the box problem to a module that both the tests and the scripts import.
def _box(table_edge_x: float = np.inf, num_fingers: int = 1) -> VerticalPlaneProblem:
    """Returns a 0.2 x 0.1 m box of mass 0.1 kg with num_fingers fingers. Face 0 is the right face,
    face 2 the left face, face 3 the bottom face, and corner 0 the bottom face's right end.
    """
    return VerticalPlaneProblem(
        object_vertices=np.array([[0.1, -0.05], [0.1, 0.05], [-0.1, 0.05], [-0.1, -0.05]]),
        mass=0.1,
        gravity=9.81,
        table_friction_coeff=0.5,
        table_edge_x=table_edge_x,
        num_fingers=num_fingers,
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


@pytest.mark.parametrize("face", range(4))
def test_orientation_of_face_on_table_turns_the_face_down(face: int) -> None:
    """The orientation fixed for face i is the rotation that maps the face's outward normal to
    (0, −1), which is the only orientation with the face on the table and the box above it."""
    problem = _box()
    prog = MathematicalProgram()
    pose = prog.NewContinuousVariables(4, "pose")
    add_orientation_of_face_on_table(prog, problem, face, [pose])
    cos_th, sin_th = MosekSolver().Solve(prog).GetSolution(pose)[2:]
    R = np.array([[cos_th, -sin_th], [sin_th, cos_th]])
    _, _, normal = problem.face(face)
    np.testing.assert_allclose(R @ normal, [0.0, -1.0], atol=1e-9)


def test_transition_from_flat_to_pivot_needs_a_finger_in_contact() -> None:
    """At the first knot point of a pivot from flat on the bottom face, the box still lies flat,
    with its center of mass beside the pivot corner. Gravity and a table force at that corner do
    not balance, so a free finger does not allow the transition. A finger on the top face does."""
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)

    def allows(finger_state: FingerState) -> bool:
        return _allows_transition(
            _box(), FLAT, PIVOT, finger_state, None, None, 3, False, None, options, {}
        )

    assert not allows(FingerState(1, False))
    assert allows(FingerState(1, True))


@pytest.mark.parametrize("table_edge_x", [np.inf, 0.3])
@pytest.mark.parametrize("allow_sliding", [False, True])
def test_next_states_are_states_of_the_graph(table_edge_x: float, allow_sliding: bool) -> None:
    """Every state of all_object_states is followed by itself and only by states of
    all_object_states, so a graph over these states is closed. The states overhang only when the
    table has an edge, and slide only if allow_sliding."""
    problem = _box(table_edge_x)
    states = all_object_states(problem, allow_sliding)
    for state in states:
        next_states = object_next_states(problem, state, allow_sliding)
        assert state in next_states
        assert set(next_states) <= set(states)
    has_overhang = any(state.contact == TableContact.OVERHANG for state in states)
    assert has_overhang == np.isfinite(table_edge_x)
    assert any(state.sliding != 0 for state in states) == allow_sliding


def test_lifted_box_needs_a_finger_in_contact() -> None:
    """Off the table, only the fingers hold the box against gravity. So the set with both fingers
    free is infeasible, and the set with the fingers on the left and right faces is not."""
    problem = _box(num_fingers=2)
    lifted = ObjectState(TableContact.NONE, 0, 0)
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)

    def is_contact_face_set_infeasible(contact_faces: tuple[int | None, ...]) -> bool:
        program = _contact_face_program(
            problem,
            lifted,
            contact_faces,
            3,
            None,
            None,
            first_hand_pose=None,
            with_first_and_last_second_moments=False,
        )
        return is_infeasible(program.convex_program, options)

    assert is_contact_face_set_infeasible((None, None))
    assert not is_contact_face_set_infeasible((2, 0))


def test_contact_face_sets_without_pairs_raises() -> None:
    """plan raises for contact_face_sets without pairwise_coupling, since the combinations of
    contact faces are built from the pair programs."""
    with pytest.raises(ValueError, match="contact_face_sets needs pairwise_coupling"):
        plan(
            _box(num_fingers=2),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0], [0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=False,
            contact_face_sets=True,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=False,
            cut_paths_without_sliding_or_lifting=False,
        )


def test_tying_second_moments_without_pairs_raises() -> None:
    """plan raises for tie_second_moments_across_segments without pairwise_coupling, since the
    second moments are tied through the pairs."""
    with pytest.raises(ValueError, match="tie_second_moments_across_segments needs pairwise"):
        plan(
            _box(),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=False,
            contact_face_sets=False,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=True,
            cut_paths_without_sliding_or_lifting=False,
        )


@pytest.mark.parametrize(
    "hand",
    [
        None,
        Hand(
            width=0.2,
            height=0.04,
            initial_pose=PlanarPose(-0.2, 0.4, 0.0),
            displacement_weight=100.0,
            initial_pose_weight=100.0,
        ),
    ],
)
def test_arms_without_pairs_raises(hand: Hand | None) -> None:
    """plan raises for a problem with arms, with or without a hand, without pairwise_coupling,
    since only the pair sets hold both the object's pose and a finger's position, which the arm
    constraints need."""
    arm = TwoLinkArm(base=(-0.2, 0.0), link_lengths=(0.25, 0.25), elbow_sign=-1)
    with pytest.raises(ValueError, match="A problem with arms needs pairwise_coupling"):
        plan(
            dataclasses.replace(_box(), arms=(arm,), hand=hand),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=False,
            contact_face_sets=False,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=False,
            cut_paths_without_sliding_or_lifting=False,
        )


def test_finger_displacement_in_world_frame_without_pairs_raises() -> None:
    """plan raises for a problem with the finger's displacement cost in W without
    pairwise_coupling, since only the pair sets hold both the object's pose and a finger's
    position, which the finger's position in W needs."""
    with pytest.raises(
        ValueError, match="finger_displacement_in_world_frame needs pairwise_coupling"
    ):
        plan(
            dataclasses.replace(_box(), finger_displacement_in_world_frame=True),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=False,
            contact_face_sets=False,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=False,
            cut_paths_without_sliding_or_lifting=False,
        )


def test_contact_face_sets_keep_a_lower_bound_at_least_as_high() -> None:
    """The contact face sets only add constraints that every plan meets, on top of the pairs. On a
    two-finger box that stays where it is, the bound with them is at least the bound without them,
    and both relaxations solve."""

    def relaxed_cost(contact_face_sets: bool) -> float:
        result = plan(
            _box(num_fingers=2),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0], [0.2, 0.0]]),
            PlanarPose(0.0, 0.05, 0.0),
            allow_sliding=False,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=contact_face_sets,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=True,
            cut_paths_without_sliding_or_lifting=False,
        )
        assert result.relaxed_success
        return result.relaxed_cost

    assert relaxed_cost(True) >= relaxed_cost(False) - 1e-6


def test_tying_second_moments_keeps_the_bound_between_the_untied_bound_and_a_rounded_plan() -> None:
    """Tying the second moments across segments adds only constraints that every plan meets. On a
    one-finger box that moves 5 cm to the right in two segments, the relaxation's optimal cost with
    the tie is at least the one without it and at most the cost of the best rounded plan."""

    def solve(tie: bool):
        return plan(
            _box(),
            2,
            3,
            PlanarPose(0.0, 0.05, 0.0),
            np.array([[-0.2, 0.0]]),
            PlanarPose(0.05, 0.05, 0.0),
            allow_sliding=True,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=False,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=tie,
            cut_paths_without_sliding_or_lifting=False,
        )

    tied, untied = solve(True), solve(False)
    assert tied.relaxed_success and untied.relaxed_success
    assert tied.relaxed_cost >= untied.relaxed_cost - 1e-6
    assert tied.best.rounded.success
    assert tied.relaxed_cost <= tied.best.rounded.cost + 1e-5


@pytest.mark.parametrize(
    "target_pose, num_segments, every_plan_slides_or_lifts",
    [
        (PlanarPose(0.0, 0.05, 0.0), 2, False),
        (PlanarPose(0.15, 0.1, -np.pi / 2), 2, False),
        (PlanarPose(0.16, 0.1, -np.pi / 2), 2, True),
        (PlanarPose(0.3, 0.05, -np.pi), 2, False),
        (PlanarPose(0.3, 0.05, -np.pi), 1, True),
        (PlanarPose(0.05, 0.05, 0.0), 2, True),
        (PlanarPose(0.0, 0.1, 0.0), 2, True),
    ],
)
def test_every_plan_slides_or_lifts(
    target_pose: PlanarPose, num_segments: int, every_plan_slides_or_lifts: bool
) -> None:
    """_every_plan_slides_or_lifts returns True exactly when a target corner at height 0 is not an
    initial corner's x plus at most num_segments face lengths, or no corner is at height 0.

    The box starts flat at x = 0, with its bottom corners at x = ±0.1, and its face lengths are 0.1
    and 0.2. The targets are:

    - the initial pose, with 2 segments: False
    - pivoted by −90° about the bottom right corner, with corners at 0.1 and 0.2: False
    - the same, 1 cm further right: True
    - flat at x = 0.3 upside down, with corners at 0.2 = 0.1 + 0.1 and 0.4 = 0.1 + 0.1 + 0.2,
      with 2 segments: False
    - the same with 1 segment: True
    - moved 5 cm to the right: True
    - lifted off the table: True
    """
    result = _every_plan_slides_or_lifts(
        _box(), num_segments, pose_values(PlanarPose(0.0, 0.05, 0.0)), pose_values(target_pose)
    )
    assert result == every_plan_slides_or_lifts


def test_cut_on_paths_without_sliding_or_lifting_keeps_a_sliding_plan() -> None:
    """Moving the box 5 cm to the right in two segments needs a slide or a lift, so
    _every_plan_slides_or_lifts returns True and plan adds the cut. Adding a constraint cannot
    lower the optimal cost. Every plan meets the cut, so the relaxation with the cut solves, and its
    optimal cost is at most the cost of the best rounded plan, which slides."""
    initial_pose, target_pose = PlanarPose(0.0, 0.05, 0.0), PlanarPose(0.05, 0.05, 0.0)
    assert _every_plan_slides_or_lifts(
        _box(), 2, pose_values(initial_pose), pose_values(target_pose)
    )

    def solve(cut: bool):
        return plan(
            _box(),
            2,
            3,
            initial_pose,
            np.array([[-0.2, 0.0]]),
            target_pose,
            allow_sliding=True,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=False,
            num_sampled_paths=0,
            num_mosek_threads=1,
            tie_second_moments_across_segments=True,
            cut_paths_without_sliding_or_lifting=cut,
        )

    with_cut, without_cut = solve(True), solve(False)
    assert with_cut.relaxed_success and without_cut.relaxed_success
    assert with_cut.relaxed_cost >= without_cut.relaxed_cost - 1e-6
    assert with_cut.best.rounded.success
    assert any(state.sliding != 0 for state in with_cut.best.object_states)
    assert with_cut.relaxed_cost <= with_cut.best.rounded.cost + 1e-5


@pytest.mark.parametrize("allow_fingers_on_same_face", [False, True])
def test_contact_face_sets_have_two_fingers_on_one_face_only_when_allowed(
    allow_fingers_on_same_face: bool,
) -> None:
    """On a two-finger box that stays where it is over two segments, with both fingers starting
    beside face 2, the graph has a contact face set in which both fingers are in contact with the
    same face if and only if the problem allows it."""
    box_pose_values = pose_values(PlanarPose(0.0, 0.05, 0.0))
    _, _, _, contact_face_sets_by_segment = _add_graphs(
        MathematicalProgram(),
        dataclasses.replace(
            _box(num_fingers=2), allow_fingers_on_same_face=allow_fingers_on_same_face
        ),
        2,  # segments
        3,  # knot points per segment
        box_pose_values,
        np.array([[-0.2, 0.0], [-0.2, 0.0]]),
        box_pose_values,
        allow_sliding=False,
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        pairwise_coupling=True,
        contact_face_sets=True,
        with_first_and_last_second_moments=False,
        num_mosek_threads=1,
        object_state_sequence=None,
        program_cache=None,
        separate_kinematics_and_force_groups=False,
    )
    has_two_fingers_on_one_face = any(
        faces[0] is not None and faces[0] == faces[1]
        for sets in contact_face_sets_by_segment
        for (_, faces) in sets
    )
    assert has_two_fingers_on_one_face == allow_fingers_on_same_face


def test_summed_finger_wrench_sets_hold_every_finger_wrench() -> None:
    """In the first segment every finger is free, so the summed wrench set is {0}. In the third
    segment, two fingers on faces their graphs allow, at points at least the margin from the face
    ends, with forces in their friction cones, apply a summed wrench in the set."""
    problem = _box(num_fingers=2)
    faces = _contact_faces_by_segment(problem, 3, 3, np.array([[0.0, 0.3], [-0.3, 0.05]]))
    assert _summed_finger_wrench_set(problem, faces[0]) is None
    assert all(faces[2])
    A, b = _summed_finger_wrench_set(problem, faces[2])
    rng = np.random.default_rng(0)
    for _ in range(1000):
        wrench = np.zeros(3)
        for finger_faces in faces[2]:
            face = finger_faces[int(rng.integers(len(finger_faces)))]
            start, end, normal = problem.face(face)
            tangent = np.array([-normal[1], normal[0]])
            margin = problem.contact_margin_from_face_ends / np.linalg.norm(end - start)
            point = start + (margin + rng.random() * (1 - 2 * margin)) * (end - start)
            normal_force = rng.random() * FORCE_COMPONENT_BOUND / 2
            friction = (2 * rng.random() - 1) * problem.finger_object_friction_coeff * normal_force
            f = -normal_force * normal + friction * tangent
            f *= min(1.0, FORCE_COMPONENT_BOUND / np.max(np.abs(f)))
            wrench += [*f, point[0] * f[1] - point[1] * f[0]]
        assert np.all(A @ wrench <= b + 1e-9)


def _plan_sliding_right(object_state_sequence: list[ObjectState], program_cache: dict | None):
    """Returns plan's outcome for a one-finger box that moves 5 cm to the right, with the object's
    states fixed to object_state_sequence, pairs and 2 sampled sequences."""
    return plan(
        _box(),
        len(object_state_sequence),
        3,
        PlanarPose(0.0, 0.05, 0.0),
        np.array([[-0.2, 0.0]]),
        PlanarPose(0.05, 0.05, 0.0),
        allow_sliding=True,
        relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
        pairwise_coupling=True,
        contact_face_sets=False,
        num_sampled_paths=2,
        num_mosek_threads=1,
        object_state_sequence=object_state_sequence,
        program_cache=program_cache,
    )


def test_plan_with_object_state_sequence_rounds_only_that_sequence() -> None:
    """With object_state_sequence, the object's graph has only the vertex of the sequence's state
    in each segment. So every candidate has exactly these object states, here a slide in the
    second of three segments."""
    sequence = [FLAT, FLAT_SLIDING_RIGHT, FLAT]
    result = _plan_sliding_right(sequence, None)
    assert result.relaxed_success
    assert result.candidates
    assert all(candidate.object_states == sequence for candidate in result.candidates)


def test_plan_with_a_shared_program_cache_has_the_same_relaxed_cost() -> None:
    """The program cache only stores programs and verdicts keyed by the arguments they are built
    from. So a call that builds into the cache and a call that reuses it solve the same
    relaxation as a call without the cache."""
    sequence = [FLAT, FLAT_SLIDING_RIGHT, FLAT]
    without_cache = _plan_sliding_right(sequence, None).relaxed_cost
    program_cache: dict = {}
    for _ in range(2):
        with_cache = _plan_sliding_right(sequence, program_cache).relaxed_cost
        np.testing.assert_allclose(with_cache, without_cache, rtol=1e-4)


def test_object_states_then_fingers_bound_is_at_most_the_rounded_cost() -> None:
    """The object graph's first relaxed cost is a lower bound on the cost of every plan. On a
    one-finger box that moves 5 cm to the right in two segments, the search finds a rounded plan,
    and the bound is at most its cost."""
    result = plan_object_states_then_fingers(
        _box(),
        2,
        3,
        PlanarPose(0.0, 0.05, 0.0),
        np.array([[-0.2, 0.0]]),
        PlanarPose(0.05, 0.05, 0.0),
        allow_sliding=True,
        num_sampled_paths=2,
        num_mosek_threads=1,
        num_rounding_processes=1,
        seconds_after_first_plan=0.0,
        max_seconds=60.0,
    )
    assert result.root.relaxed_success
    assert result.best is not None
    assert result.root.relaxed_cost <= result.best_cost + 1e-5


@pytest.mark.parametrize("final_angle_change, has_plan", [(0.0, True), (-0.2, False)])
def test_graphs_have_a_path_only_to_a_target_where_the_box_rests(
    final_angle_change: float, has_plan: bool
) -> None:
    """Checks that, with one segment and the finger starting at (0, 0.2) in the box's frame, from
    the box on corner 0 at θ₀ = −arctan 2, the relaxations of plan and of plan_object_states solve
    when the target pose equals the initial pose, and raise NoPathThroughGraphsError for a target tipped 0.2 rad
    further.

    At θ₀ the center of mass is above corner 0, so the box rests on the corner with no finger
    force. Tipped further, a finger must hold the box at the last knot point, where the force
    balance holds. With one segment, the finger starts free and stays free, so no pair or object
    set of the segment is feasible.
    """
    problem = _box()

    def pose_on_corner_0(angle: float) -> PlanarPose:
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        x, z = -R @ problem.object_vertices[0]
        return PlanarPose(x, z, angle)

    balanced_angle = -np.arctan(2.0)
    arguments: dict[str, Any] = dict(
        problem=problem,
        num_segments=1,
        n=3,
        initial_pose=pose_on_corner_0(balanced_angle),
        initial_finger_positions=np.array([[0.0, 0.2]]),
        target_pose=pose_on_corner_0(balanced_angle + final_angle_change),
        allow_sliding=False,
        num_mosek_threads=1,
    )
    expectation = contextlib.nullcontext() if has_plan else pytest.raises(NoPathThroughGraphsError)
    with expectation:
        assert plan_object_states(**arguments).relaxed_success
    with expectation:
        assert plan(
            **arguments,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES,
            pairwise_coupling=True,
            contact_face_sets=False,
            num_sampled_paths=0,
        ).relaxed_success


def test_separate_kinematics_and_force_groups_shrink_the_moment_matrices() -> None:
    """Builds the pair set of the box pivoting on corner 0 with a finger in contact with face 1 at
    the tip of an arm on a hand, with and without separate_kinematics_and_force_groups.

    The relaxation raises if a product of two variables in a constraint or a cost term is an entry
    of no moment matrix. So building the set with separate_kinematics_and_force_groups checks that
    every such product is an entry of one. The largest moment matrix of that set is smaller than the
    largest moment matrix of the set without it, and MOSEK does not report that set infeasible."""
    arm = TwoLinkArm(base=(0.0, 0.0), link_lengths=(0.25, 0.25), elbow_sign=-1)
    hand = Hand(
        width=0.2,
        height=0.04,
        initial_pose=PlanarPose(0.0, 0.4, 0.0),
        displacement_weight=100.0,
        initial_pose_weight=100.0,
    )
    problem = dataclasses.replace(_box(), arms=(arm,), hand=hand)

    def build(separate: bool) -> MathematicalProgram:
        return _pair_program(
            problem,
            PIVOT,
            FingerState(1, True),
            arm,
            jaw=None,
            n=3,
            with_object_cost=True,
            fingers_free=False,
            first_pose=None,
            first_finger_position=None,
            last_pose=None,
            separate_kinematics_and_force_groups=separate,
        ).convex_program

    def largest_moment_matrix(program: MathematicalProgram) -> int:
        return max(b.evaluator().matrix_rows() for b in program.positive_semidefinite_constraints())

    joint, separate = build(False), build(True)
    assert largest_moment_matrix(separate) < largest_moment_matrix(joint)
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)
    assert not is_infeasible(separate, options)


@pytest.mark.parametrize("face, is_feasible", [(2, True), (0, False)])
def test_pair_set_of_jaw_0_holds_only_faces_on_its_inner_side(face: int, is_feasible: bool) -> None:
    """Builds the pair set of the box flat on face 3 with finger 0, the tip of jaw 0 of a
    parallel-jaw gripper, in contact with a face. Jaw 0's inner side faces +x, so it can touch the
    left face, whose outward normal is −e_x, and not the right face, whose outward normal is e_x.
    Checks that MOSEK reports the set infeasible only for the right face."""
    gripper = ParallelJawGripper(
        palm_width=0.35,
        jaw_length=0.1,
        palm_displacement_weight=10.0,
        opening_change_weight=10.0,
        rotates=False,
    )
    problem = dataclasses.replace(_box(num_fingers=2), parallel_jaw_gripper=gripper)
    program = _pair_program(
        problem,
        FLAT,
        FingerState(face, True),
        None,
        jaw=0,
        n=3,
        with_object_cost=True,
        fingers_free=False,
        first_pose=None,
        first_finger_position=None,
        last_pose=None,
    )
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", 1)
    assert is_infeasible(program.convex_program, options) != is_feasible
