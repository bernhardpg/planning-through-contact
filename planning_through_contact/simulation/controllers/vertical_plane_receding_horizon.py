"""Finger commands from planned knot points, and a receding-horizon controller that re-solves the
convex restriction of a fixed state sequence from the simulated state.

A plan of a state sequence has segments of knot points, as in vertical_plane_manipulation. Each
knot point k of a segment gets a time t_k. Between t_k and t_{k+1} the object's position p, its
angle θ and each finger's position x in the object frame B are interpolated linearly, and the
finger's commanded position in W is w = p + R(θ) x. The commanded force of a finger is its planned
force at knot point k, in W, held constant from t_k to t_{k+1}.

The receding-horizon controller plans segment s from time s T to (s + 1) T, with its n knot points
evenly spaced, where T is the segment duration. At time t it keeps the segments that have not ended
and, of the current segment, the knot point times later than t + T / (4 (n − 1)). It then solves the
restriction from the measured state at time t over those knot points, with a cost on the last
pose's distance to the target pose. With the target as a constraint, the restriction is infeasible
whenever a table contact that sticks until the end has moved, since that contact's x is then not
the one of the target pose.

Optionally, the controller changes the state sequence when the restriction is infeasible, its
solution is rejected, or its last pose z is far from the target, ‖z − target‖ > ε, where
z = (x, z, cos θ, sin θ). It tries, in this order:

1. Nearby sequences, solved in order until a time budget runs out. When the current solution is
   used and its last pose is off in x, these start with sequences that add segments in which one
   finger slides the object back along x (see _sliding_sequences), which lengthens the plan. Then
   come the other sequences the graph rounded, and the sequences that differ from the remaining one
   in one place. Such a sequence has
   a switch of the object's state or of one finger's state one segment earlier or later, a sticking
   table state replaced by a sliding one, a finger free instead of in contact or the reverse, or a
   finger on a neighbouring face. Only sequences whose transitions the graphs allow are tried.
2. If no nearby sequence has ‖z − target‖ ≤ ε, the graph planner from the measured state over the
   remaining segments, with the graphs limited to the states a few transitions from a state of the
   remaining sequence. Its lower bound then holds only for plans through those states. The first
   of these segments runs from the current time to the end of the current segment. The graph
   planner runs at most once per segment.

The controller switches to the tried sequence of lowest restriction cost among those it would use.
When it would use the current sequence's solution, it only switches to a sequence with
‖z − target‖ ≤ ε.
"""

import dataclasses
import time
from enum import Enum
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.planar.multi_finger_pushing_time_expanded import (
    finger_next_states,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    ObjectState,
    RelaxationMethod,
    RestrictionSolution,
    TableContact,
    VerticalPlaneProblem,
    object_next_states,
    solve_state_sequence_restriction,
)
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import (
    GraphStates,
    plan,
)
from planning_through_contact.simulation.vertical_plane_manipulation import SimulationState

# A knot point time of the current segment is kept when it is more than this fraction of the
# segment's interval between knot points after the current time.
MIN_FIRST_INTERVAL_FRACTION = 0.25
# A solution is used only when its first knot point's pose and finger positions differ from the
# initial state by at most this much in every entry. MOSEK can report success for a solution that
# violates the initial state's equality constraints.
INITIAL_STATE_TOLERANCE = 1e-4


class TimedSegment(NamedTuple):
    """The times and the knot points of one segment, ordered as in knot_point_values."""

    times: npt.NDArray[np.float64]
    knot_points: npt.NDArray[np.float64]


class KnotPointFingerCommand:
    """The finger command of the module docstring for timed segments of knot points."""

    def __init__(self, segments: list[TimedSegment], num_fingers: int):
        self._segments = segments
        self._num_fingers = num_fingers

    def evaluate(
        self, t: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Returns the fingers' positions, velocities and forces in W at time t. Before the first
        knot point it holds the first, and after the last it holds the last with zero velocity and
        force."""
        F = self._num_fingers
        segment = next((seg for seg in self._segments if t < seg.times[-1]), None)
        if segment is None:
            last = self._segments[-1].knot_points[-1]
            positions = _finger_positions_in_world(last, F)
            return positions, np.zeros((F, 2)), np.zeros((F, 2))
        k = max(int(np.searchsorted(segment.times, t, side="right")) - 1, 0)
        start, end = segment.knot_points[k], segment.knot_points[k + 1]
        duration = segment.times[k + 1] - segment.times[k]
        a = np.clip((t - segment.times[k]) / duration, 0.0, 1.0)
        theta_start = np.arctan2(start[3], start[2])
        theta_change = _wrap_angle(np.arctan2(end[3], end[2]) - theta_start)
        theta = theta_start + a * theta_change
        R = _rotation(theta)
        dR = np.array([[-np.sin(theta), -np.cos(theta)], [np.cos(theta), -np.sin(theta)]])
        p = (1 - a) * start[:2] + a * end[:2]
        x_start, x_end = _finger_positions_in_body(start, F), _finger_positions_in_body(end, F)
        x = (1 - a) * x_start + a * x_end
        positions = p + x @ R.T
        # ẇ = ṗ + θ̇ R′(θ) x + R ẋ
        velocities = (
            (end[:2] - start[:2]) / duration
            + (theta_change / duration) * x @ dR.T
            + (x_end - x_start) / duration @ R.T
        )
        forces = _finger_forces_in_body(start, F) @ _rotation(theta_start).T
        return positions, velocities, forces


def timed_segments_of_plan(
    knot_points: list[npt.NDArray[np.float64]], n: int, segment_duration: float
) -> list[TimedSegment]:
    """Returns the segments of a plan with n knot points per segment, listed one per segment and
    knot point as solve_state_sequence_with_snopt returns them, with segment s from s T to (s + 1) T
    and its knot points evenly spaced, where T = segment_duration."""
    num_segments = len(knot_points) // n
    return [
        TimedSegment(
            np.linspace(s * segment_duration, (s + 1) * segment_duration, n),
            np.array(knot_points[s * n : (s + 1) * n]),
        )
        for s in range(num_segments)
    ]


class StateSequence(NamedTuple):
    """One object state and one state per finger for each segment."""

    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]

    def name(self) -> str:
        return ", ".join(
            f"{o.name()} ({' '.join(f.name() for f in fingers)})"
            for o, fingers in zip(self.object_states, self.finger_states)
        )


@dataclasses.dataclass(frozen=True)
class FallbackConfig:
    """The parameters of the controller's changes of the state sequence, as the module docstring
    describes them.

    target_error_tolerance is ε. A nearby sequence that changes the current segment's states is
    tried only when moving the measured state onto that segment's constraints changes the object's
    position, its angle in radians, and each finger's position in W by at most
    projection_tolerance. other_sequences are the graph's other rounded sequences, over every
    segment of the plan. A sliding sequence adds at most max_extra_segments segments, each of the
    plan's segment duration, at the end of the plan. The local graph holds the states at most local_graph_num_transitions
    transitions from a state of the remaining sequence, and rounds num_sampled_paths sampled
    sequences besides the one of largest weight.
    """

    target_error_tolerance: float
    nearby_time_budget: float
    projection_tolerance: float
    other_sequences: tuple[StateSequence, ...]
    max_extra_segments: int
    num_sampled_paths: int
    local_graph_num_transitions: int


class FallbackKind(Enum):
    NEARBY_SEQUENCES = "nearby sequences"
    LOCAL_GRAPH = "local graph"


class FallbackRecord(NamedTuple):
    """One try of the sequences of one fallback kind at one time.

    num_tried is the number of sequences whose restriction was solved, and num_used the number of
    those the controller would use. chosen is the sequence the controller switched to, from the
    current segment on, with the change that makes it, or None when it kept its sequence.
    wall_time is the time of the whole try. For the local graph, graph_build_wall_time,
    graph_mosek_time and graph_success are the graph planner's, and graph_wall_time is the time of
    the graph planner with its rounding.
    """

    time: float
    segment: int
    kind: FallbackKind
    num_tried: int
    num_used: int
    chosen: str | None
    chosen_change: str | None
    chosen_target_error: float | None
    wall_time: float
    graph_build_wall_time: float | None
    graph_mosek_time: float | None
    graph_success: bool | None
    graph_wall_time: float | None


class RecedingHorizonStep(NamedTuple):
    """One solve of the receding-horizon controller: the time, the index of the current segment,
    the number of knot points of each remaining segment, and the restriction's verdict, cost, wall
    times of building and solving, and MOSEK's reported solve time. initial_state_violation is the
    largest difference between the first knot point's pose and finger positions and the initial
    state, used says whether the controller commanded the solution, and target_error is ‖z − target‖
    for the last pose z. wall_time is the time of the whole step, with its fallbacks."""

    time: float
    segment: int
    knot_point_counts: list[int]
    success: bool
    cost: float
    build_wall_time: float
    solve_wall_time: float
    mosek_time: float
    initial_state_violation: float
    used: bool
    target_error: float
    wall_time: float


class _SequenceSolve(NamedTuple):
    """The restriction of the remaining sequence from the measured state, and whether the
    controller would use its solution."""

    remaining: StateSequence
    change: str
    solution: RestrictionSolution
    initial_state_violation: float
    used: bool
    target_error: float


class RecedingHorizonController:
    """The receding-horizon controller of the module docstring.

    Calling it with a measured state returns the finger command of the restriction's first moments,
    or None when the plan's last segment has ended, or when no restriction is used because it is
    infeasible or its solution violates the initial state by more than INITIAL_STATE_TOLERANCE.
    Every solve of the current sequence is recorded in steps, and every fallback in fallbacks.
    """

    def __init__(
        self,
        problem: VerticalPlaneProblem,
        sequence: StateSequence,
        n: int,
        segment_duration: float,
        target_pose: npt.NDArray[np.float64],
        relaxation_method: RelaxationMethod,
        num_mosek_threads: int,
        target_pose_weight: float,
        fallback: FallbackConfig | None,
    ):
        """target_pose is (x, z, cos θ, sin θ). The restriction has the cost
        target_pose_weight ‖z − target_pose‖² on its last pose z instead of the constraint z =
        target_pose. The controller keeps the sequence when fallback is None."""
        self._problem = problem
        self._sequence = sequence
        self._n = n
        T = segment_duration
        self._segment_duration = segment_duration
        self._knot_point_times = [
            np.linspace(s * T, (s + 1) * T, n) for s in range(len(sequence.object_states))
        ]
        self._target_pose = target_pose
        self._relaxation_method = relaxation_method
        self._num_mosek_threads = num_mosek_threads
        self._target_pose_weight = target_pose_weight
        self._fallback = fallback
        self._segments_with_local_graph: set[int] = set()
        self.steps: list[RecedingHorizonStep] = []
        self.fallbacks: list[FallbackRecord] = []

    def __call__(self, state: SimulationState) -> KnotPointFingerCommand | None:
        step_start = time.time()
        remaining = self._remaining_knot_point_times(state.time)
        if remaining is None:
            return None
        segment, times = remaining
        current = self._solve(
            _sequence_from(self._sequence, segment), "", [len(t) for t in times], state
        )
        best = current
        if self._fallback is not None and (
            not current.used or current.target_error > self._fallback.target_error_tolerance
        ):
            best = self._best_with_fallbacks(state, segment, times, current)
        self.steps.append(
            RecedingHorizonStep(
                state.time,
                segment,
                [len(t) for t in times],
                bool(current.solution.success),
                current.solution.cost,
                current.solution.build_wall_time,
                current.solution.solve_wall_time,
                current.solution.mosek_time,
                current.initial_state_violation,
                current.used,
                current.target_error,
                time.time() - step_start,
            )
        )
        if not best.used:
            return None
        if best is not current:
            self._sequence = StateSequence(
                self._sequence.object_states[:segment] + best.remaining.object_states,
                self._sequence.finger_states[:segment] + best.remaining.finger_states,
            )
            end = self._knot_point_times[-1][-1]
            T = self._segment_duration
            self._knot_point_times += [
                np.linspace(end + e * T, end + (e + 1) * T, self._n)
                for e in range(len(self._sequence.object_states) - len(self._knot_point_times))
            ]
        return self._command(best, state.time)

    def _command(self, solve: _SequenceSolve, t: float) -> KnotPointFingerCommand:
        """Returns the command of the solution, timed by the knot point times from t on."""
        remaining = self._remaining_knot_point_times(t)
        assert remaining is not None
        _, times = remaining
        counts = [len(segment_times) for segment_times in times]
        starts = np.cumsum([0] + counts)
        segments = [
            TimedSegment(
                segment_times,
                np.array(solve.solution.knot_points[start : start + len(segment_times)]),
            )
            for segment_times, start in zip(times, starts)
        ]
        return KnotPointFingerCommand(segments, self._problem.num_fingers)

    def _best_with_fallbacks(
        self,
        state: SimulationState,
        segment: int,
        times: list[npt.NDArray[np.float64]],
        current: _SequenceSolve,
    ) -> _SequenceSolve:
        """Returns the solve of the sequence the controller switches to, as the module docstring
        describes, or current. The local graph also replaces the knot point times of the current
        segment when its sequence is chosen."""
        assert self._fallback is not None
        tolerance = self._fallback.target_error_tolerance
        best = self._best_nearby_sequence(state, segment, times, current)
        if best.used and best.target_error <= tolerance:
            return best
        if segment in self._segments_with_local_graph:
            return best
        self._segments_with_local_graph.add(segment)
        return self._best_local_graph_sequence(state, segment, best)

    def _best_nearby_sequence(
        self,
        state: SimulationState,
        segment: int,
        times: list[npt.NDArray[np.float64]],
        current: _SequenceSolve,
    ) -> _SequenceSolve:
        assert self._fallback is not None
        start = time.time()
        remaining = _sequence_from(self._sequence, segment)
        # The x error of the last pose, or 0 when the current solution is not used.
        x_error = current.solution.knot_points[-1][0] - self._target_pose[0] if current.used else 0.0
        sliding = [
            candidate
            for direction in ([-int(np.sign(x_error))] if x_error != 0.0 else [])
            for candidate in _sliding_sequences(
                self._problem, remaining, direction, self._fallback.max_extra_segments
            )
        ]
        candidates = (
            sliding
            + [
                (_sequence_from(other, segment), "other rounded sequence of the graph")
                for other in self._fallback.other_sequences
            ]
            + _nearby_sequences(self._problem, remaining)
        )
        seen = {_key(remaining)}
        solves = []
        for candidate, change in candidates:
            if time.time() - start > self._fallback.nearby_time_budget:
                break
            if _key(candidate) in seen or len(candidate.object_states) < len(times):
                continue
            seen.add(_key(candidate))
            if (
                _projection_distance(self._problem, candidate, state)
                > self._fallback.projection_tolerance
            ):
                continue
            # Added segments have n knot points each.
            counts = [len(t) for t in times]
            counts += [self._n] * (len(candidate.object_states) - len(times))
            solves.append(self._solve(candidate, change, counts, state))
        best = _best_solve(current, solves, self._fallback.target_error_tolerance)
        self.fallbacks.append(
            _fallback_record(
                state, segment, FallbackKind.NEARBY_SEQUENCES, solves, best, current, start, None
            )
        )
        return best

    def _best_local_graph_sequence(
        self, state: SimulationState, segment: int, current: _SequenceSolve
    ) -> _SequenceSolve:
        """Runs the graph planner from the measured state over the remaining segments and returns
        the solve of the sequence the controller switches to, of the graph's rounded sequences, or
        current. The graph starts from the measured state moved onto the constraints of the states
        of _project_onto_nearest_states. When a graph sequence is chosen, the current segment's knot
        point times become n times evenly spaced from the current time to the segment's end."""
        assert self._fallback is not None
        start = time.time()
        remaining = _sequence_from(self._sequence, segment)
        graph_states = _states_within_transitions(
            self._problem, remaining, self._fallback.local_graph_num_transitions
        )
        pose, finger_positions = _project_onto_nearest_states(self._problem, graph_states, state)
        num_segments = len(remaining.object_states)
        graph_start = time.time()
        result = plan(
            self._problem,
            num_segments,
            self._n,
            _planar_pose(pose),
            finger_positions,
            _planar_pose(self._target_pose),
            allow_sliding=True,
            relaxation_method=self._relaxation_method,
            pairwise_coupling=True,
            contact_face_sets=True,
            num_sampled_paths=self._fallback.num_sampled_paths,
            num_mosek_threads=self._num_mosek_threads,
            graph_states=graph_states,
        )
        graph_wall_time = time.time() - graph_start
        counts = [self._n] * num_segments
        solves = [
            self._solve(
                StateSequence(c.object_states, c.finger_states), "local graph", counts, state
            )
            for c in result.candidates
        ]
        best = _best_solve(current, solves, self._fallback.target_error_tolerance)
        if best is not current:
            end = self._knot_point_times[segment][-1]
            self._knot_point_times[segment] = np.linspace(state.time, end, self._n)
        self.fallbacks.append(
            _fallback_record(
                state,
                segment,
                FallbackKind.LOCAL_GRAPH,
                solves,
                best,
                current,
                start,
                (result.graph_build_wall_time, result.relaxed_mosek_time, result.relaxed_success,
                 graph_wall_time),
            )
        )
        return best

    def _solve(
        self,
        remaining: StateSequence,
        change: str,
        knot_point_counts: list[int],
        state: SimulationState,
    ) -> _SequenceSolve:
        """Solves the restriction of the remaining sequence from the measured state."""
        pose, finger_positions = _project_onto_segment_constraints(
            self._problem,
            remaining.object_states[0],
            remaining.finger_states[0],
            state.object_pose,
            state.finger_positions,
        )
        solution = solve_state_sequence_restriction(
            self._problem,
            remaining.object_states,
            remaining.finger_states,
            knot_point_counts,
            pose,
            finger_positions,
            self._target_pose,
            self._relaxation_method,
            self._num_mosek_threads,
            self._target_pose_weight,
        )
        num_entries = 4 + 2 * self._problem.num_fingers
        initial_state = np.concatenate([pose, finger_positions.flatten()])
        violation = float(np.max(np.abs(solution.knot_points[0][:num_entries] - initial_state)))
        used = bool(solution.success) and violation <= INITIAL_STATE_TOLERANCE
        target_error = float(np.linalg.norm(solution.knot_points[-1][:4] - self._target_pose))
        return _SequenceSolve(remaining, change, solution, violation, used, target_error)

    def _remaining_knot_point_times(
        self, t: float
    ) -> tuple[int, list[npt.NDArray[np.float64]]] | None:
        """Returns the index of the current segment and the knot point times of it and every later
        segment, with the current segment's first knot point at t, or None after the last segment.
        A knot point time of the current segment is kept when it is more than
        MIN_FIRST_INTERVAL_FRACTION T / (n − 1) after t, where T is the segment's duration."""
        for segment, segment_times in enumerate(self._knot_point_times):
            duration = segment_times[-1] - segment_times[0]
            margin = MIN_FIRST_INTERVAL_FRACTION * duration / (self._n - 1)
            later = segment_times[segment_times > t + margin]
            if len(later) > 0:
                return segment, [np.concatenate([[t], later])] + self._knot_point_times[
                    segment + 1 :
                ]
        return None


def _sequence_from(sequence: StateSequence, segment: int) -> StateSequence:
    return StateSequence(sequence.object_states[segment:], sequence.finger_states[segment:])


def _key(sequence: StateSequence) -> tuple:
    return tuple(sequence.object_states), tuple(sequence.finger_states)


def _best_solve(
    current: _SequenceSolve, solves: list[_SequenceSolve], target_error_tolerance: float
) -> _SequenceSolve:
    """Returns the used solve of lowest restriction cost among solves, or current if there is none.
    When current is used, only solves with target_error ≤ target_error_tolerance count."""
    candidates = [
        solve
        for solve in solves
        if solve.used and (not current.used or solve.target_error <= target_error_tolerance)
    ]
    return min(candidates, key=lambda solve: solve.solution.cost) if candidates else current


def _fallback_record(
    state: SimulationState,
    segment: int,
    kind: FallbackKind,
    solves: list[_SequenceSolve],
    best: _SequenceSolve,
    current: _SequenceSolve,
    start: float,
    graph: tuple[float, float, bool, float] | None,
) -> FallbackRecord:
    chosen = best is not current
    return FallbackRecord(
        state.time,
        segment,
        kind,
        len(solves),
        sum(solve.used for solve in solves),
        best.remaining.name() if chosen else None,
        best.change if chosen else None,
        best.target_error if chosen else None,
        time.time() - start,
        *(graph if graph is not None else (None, None, None, None)),
    )


def _nearby_sequences(
    problem: VerticalPlaneProblem, sequence: StateSequence
) -> list[tuple[StateSequence, str]]:
    """Returns the sequences that differ from sequence in one place, as the module docstring lists
    them, with a description of each change, keeping those whose transitions the graphs allow."""
    num_segments = len(sequence.object_states)
    candidates = []
    # A switch at segment s is a state change between segments s − 1 and s. Moving it one segment
    # earlier sets segment s − 1 to segment s's state, and one later sets segment s to s − 1's.
    for s in range(1, num_segments):
        before, after = sequence.object_states[s - 1], sequence.object_states[s]
        if before != after:
            change = f"object switch at segment {s} one"
            candidates += [
                (_with_object_state(sequence, s - 1, after), f"{change} earlier"),
                (_with_object_state(sequence, s, before), f"{change} later"),
            ]
        for j in range(problem.num_fingers):
            before, after = sequence.finger_states[s - 1][j], sequence.finger_states[s][j]
            if before != after:
                change = f"finger {j} switch at segment {s} one"
                candidates += [
                    (_with_finger_state(sequence, s - 1, j, after), f"{change} earlier"),
                    (_with_finger_state(sequence, s, j, before), f"{change} later"),
                ]
    for s, o in enumerate(sequence.object_states):
        if o.contact in (TableContact.FLAT, TableContact.OVERHANG) and o.sliding == 0:
            candidates += [
                (
                    _with_object_state(sequence, s, o._replace(sliding=sliding)),
                    f"segment {s}: {o.name()} to {o._replace(sliding=sliding).name()}",
                )
                for sliding in (1, -1)
            ]
    finger_changes = [
        lambda f: [f._replace(is_contact=not f.is_contact)],
        lambda f: [
            f._replace(face_idx=(f.face_idx + step) % problem.num_faces) for step in (-1, 1)
        ],
    ]
    for new_states in finger_changes:
        for s in range(num_segments):
            for j, finger in enumerate(sequence.finger_states[s]):
                candidates += [
                    (
                        _with_finger_state(sequence, s, j, new_state),
                        f"segment {s}: finger {j} {finger.name()} to {new_state.name()}",
                    )
                    for new_state in new_states(finger)
                ]
    return [(c, change) for c, change in candidates if _is_allowed(problem, c)]


def _sliding_sequences(
    problem: VerticalPlaneProblem,
    sequence: StateSequence,
    direction: int,
    max_extra_segments: int,
) -> list[tuple[StateSequence, str]]:
    """Returns sequences that add to sequence, after one of its segments t ≥ 1, segments in which
    the object is flat on a face i and one finger slides it in direction along x, with fewest
    added segments first.

    The added segments are a ≥ 1 segments flat on face i and sticking, one segment sliding in
    direction with finger j in contact with face k, and r ≥ 0 more segments flat and sticking.
    Finger j is free beyond face k in the segment before the slide. Face k pushes the object in
    direction: its outward normal n in W has d nₓ < −1/2, where d = direction. The object's
    transitions must be ones the graphs allow, with sliding allowed. Each finger's states are the
    closest, as _closest_finger_states measures it, to its states in sequence, with the states of
    segment t − 1 in the added segments. For each t, i, j and k, only the smallest a + r up to
    max_extra_segments for which such finger states exist is kept.
    """
    num_segments = len(sequence.object_states)
    flat_states = [ObjectState(TableContact.FLAT, i, 0) for i in range(problem.num_faces)]
    candidates = []
    for t in range(1, num_segments + 1):
        before = sequence.object_states[t - 1]
        after = sequence.object_states[t] if t < num_segments else None
        for o in flat_states:
            if o != before and o not in object_next_states(problem, before, True):
                continue
            if after is not None and after not in object_next_states(problem, o, True):
                continue
            R = _rotation(_angle_of_face_on_table(problem, o.index))
            pushing_faces = [
                k
                for k in range(problem.num_faces)
                if direction * (R @ problem.face(k)[2])[0] < -0.5
            ]
            for j in range(problem.num_fingers):
                for k in pushing_faces:
                    candidate = _first_sliding_sequence(
                        problem, sequence, t, o, direction, j, k, max_extra_segments
                    )
                    if candidate is not None:
                        candidates.append(candidate)
    return sorted(candidates, key=lambda c: len(c[0].object_states))


def _first_sliding_sequence(
    problem: VerticalPlaneProblem,
    sequence: StateSequence,
    t: int,
    o: ObjectState,
    direction: int,
    j: int,
    k: int,
    max_extra_segments: int,
) -> tuple[StateSequence, str] | None:
    """Returns the sequence of _sliding_sequences for t, o, j and k with the smallest a + r, and a
    description, or None if there is none with a + 1 + r ≤ max_extra_segments."""
    for num_extra in range(2, max_extra_segments + 1):
        for a in range(1, num_extra):
            r = num_extra - 1 - a
            object_states = (
                list(sequence.object_states[:t])
                + [o] * a
                + [o._replace(sliding=direction)]
                + [o] * r
                + list(sequence.object_states[t:])
            )
            slide = t + a
            paths = []
            for i in range(problem.num_fingers):
                reference = (
                    [fingers[i] for fingers in sequence.finger_states[:t]]
                    + [sequence.finger_states[t - 1][i]] * num_extra
                    + [fingers[i] for fingers in sequence.finger_states[t:]]
                )
                fixed = {0: sequence.finger_states[0][i]}
                if i == j:
                    fixed |= {slide - 1: FingerState(k, False), slide: FingerState(k, True)}
                paths.append(_closest_finger_states(problem, object_states, reference, fixed))
            if any(path is None for path in paths):
                continue
            finger_states = [tuple(path[s] for path in paths) for s in range(len(object_states))]
            change = (
                f"{num_extra} segments added after segment {t}: {o.name()}, sliding "
                f"{direction:+d} in segment {slide} pushed by finger {j} on face {k}"
            )
            return StateSequence(object_states, finger_states), change
    return None


def _closest_finger_states(
    problem: VerticalPlaneProblem,
    object_states: list[ObjectState],
    reference: list[FingerState],
    fixed: dict[int, FingerState],
) -> list[FingerState] | None:
    """Returns the finger states, one per segment, with fixed[s] in segment s, only transitions the
    graphs allow, and no state on the face the object is flat on, that differ least from reference,
    or None if there are none. Two states differ by 1 for a different face plus 1 for a different
    contact flag, and the difference is summed over the segments. Found by dynamic programming over
    the segments."""
    states = [FingerState(i, c) for i in range(problem.num_faces) for c in (False, True)]

    def allowed(t: int) -> list[FingerState]:
        o = object_states[t]
        return [
            f
            for f in ([fixed[t]] if t in fixed else states)
            if not (o.contact == TableContact.FLAT and f.face_idx == o.index)
        ]

    def difference(f: FingerState, t: int) -> int:
        return int(f.face_idx != reference[t].face_idx) + int(f.is_contact != reference[t].is_contact)

    # best[f] = (difference, states) of the least different states up to segment t that end in f
    best = {f: (difference(f, 0), [f]) for f in allowed(0)}
    for t in range(1, len(object_states)):
        best = {
            f: min(
                (
                    (cost + difference(f, t), path + [f])
                    for prev, (cost, path) in best.items()
                    if f in finger_next_states(problem, prev)
                ),
                key=lambda entry: entry[0],
                default=None,
            )
            for f in allowed(t)
        }
        best = {f: entry for f, entry in best.items() if entry is not None}
    return min(best.values(), key=lambda entry: entry[0])[1] if best else None


def _with_object_state(sequence: StateSequence, segment: int, state: ObjectState) -> StateSequence:
    object_states = list(sequence.object_states)
    object_states[segment] = state
    return StateSequence(object_states, sequence.finger_states)


def _with_finger_state(
    sequence: StateSequence, segment: int, finger: int, state: FingerState
) -> StateSequence:
    finger_states = list(sequence.finger_states)
    fingers = list(finger_states[segment])
    fingers[finger] = state
    finger_states[segment] = tuple(fingers)
    return StateSequence(sequence.object_states, finger_states)


def _is_allowed(problem: VerticalPlaneProblem, sequence: StateSequence) -> bool:
    """Returns whether every transition is one of the graphs', with sliding allowed, and no finger
    is on or beyond the face the object is flat on."""
    object_states, finger_states = sequence
    for o, next_o in zip(object_states[:-1], object_states[1:]):
        if next_o not in object_next_states(problem, o, True):
            return False
    for fingers, next_fingers in zip(finger_states[:-1], finger_states[1:]):
        if any(n not in finger_next_states(problem, f) for f, n in zip(fingers, next_fingers)):
            return False
    return not any(
        o.contact == TableContact.FLAT and f.face_idx == o.index
        for o, fingers in zip(object_states, finger_states)
        for f in fingers
    )


def _states_within_transitions(
    problem: VerticalPlaneProblem, sequence: StateSequence, num_transitions: int
) -> GraphStates:
    """Returns the states at most num_transitions transitions of the graphs, with sliding allowed,
    from a state of sequence."""
    object_states = set(sequence.object_states)
    finger_states = [set(states) for states in zip(*sequence.finger_states)]
    for _ in range(num_transitions):
        object_states |= {n for o in object_states for n in object_next_states(problem, o, True)}
        finger_states = [
            {n for f in states for n in finger_next_states(problem, f)} for states in finger_states
        ]
    return GraphStates(frozenset(object_states), tuple(frozenset(s) for s in finger_states))


def _projection_distance(
    problem: VerticalPlaneProblem, sequence: StateSequence, state: SimulationState
) -> float:
    """Returns the largest change of the object's position, its angle in radians and each finger's
    position in W when the measured state moves onto the first segment's constraints."""
    pose, finger_positions = _project_onto_segment_constraints(
        problem, sequence.object_states[0], sequence.finger_states[0], state.object_pose,
        state.finger_positions,
    )
    theta = float(np.arctan2(pose[3], pose[2]))
    finger_positions_W = pose[:2] + finger_positions @ _rotation(theta).T
    return float(
        max(
            np.max(np.abs(pose[:2] - state.object_pose[:2])),
            abs(_wrap_angle(theta - state.object_pose[2])),
            np.max(np.abs(finger_positions_W - state.finger_positions)),
        )
    )


def _project_onto_nearest_states(
    problem: VerticalPlaneProblem, graph_states: GraphStates, state: SimulationState
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the pose (x, z, cos θ, sin θ) and the fingers' positions in B of the measured state
    moved, as _project_onto_segment_constraints moves it, onto the constraints of these states:

    - the object state of graph_states with a table contact whose constraints move the object's
      position and angle in radians the least, measured by the largest change of an entry, and
    - for finger j, the free state of graph_states on the face i with the largest nᵢᵀx − nᵢᵀvᵢ,
      where x is the finger's position in B, nᵢ the face's outward normal and vᵢ its start.
    """
    object_states = sorted(
        (o for o in graph_states.object_states if o.contact != TableContact.NONE),
        key=ObjectState.name,
    )

    def pose_change(object_state: ObjectState) -> float:
        pose, _ = _project_onto_segment_constraints(
            problem, object_state, (), state.object_pose, state.finger_positions[:0]
        )
        theta = float(np.arctan2(pose[3], pose[2]))
        return max(
            float(np.max(np.abs(pose[:2] - state.object_pose[:2]))),
            abs(_wrap_angle(theta - state.object_pose[2])),
        )

    object_state = min(object_states, key=pose_change)
    pose, _ = _project_onto_segment_constraints(
        problem, object_state, (), state.object_pose, state.finger_positions[:0]
    )
    x = (state.finger_positions - pose[:2]) @ _rotation(float(np.arctan2(pose[3], pose[2])))

    def distance_beyond_face(finger_state: FingerState, j: int) -> float:
        start, _, normal = problem.face(finger_state.face_idx)
        return float(normal @ (x[j] - start))

    finger_states = tuple(
        max(
            sorted((f for f in states if not f.is_contact), key=FingerState.name),
            key=lambda f, j=j: distance_beyond_face(f, j),
        )
        for j, states in enumerate(graph_states.finger_states)
    )
    return _project_onto_segment_constraints(
        problem, object_state, finger_states, state.object_pose, state.finger_positions
    )


def _planar_pose(pose: npt.NDArray[np.float64]) -> PlanarPose:
    """Returns the PlanarPose of (x, z, cos θ, sin θ), with z as PlanarPose.y."""
    return PlanarPose(pose[0], pose[1], float(np.arctan2(pose[3], pose[2])))


def _project_onto_segment_constraints(
    problem: VerticalPlaneProblem,
    object_state: ObjectState,
    finger_states: tuple[FingerState, ...],
    pose: npt.NDArray[np.float64],
    finger_positions_W: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the pose (x, z, cos θ, sin θ) and the fingers' positions in B, from a measured pose
    (x, z, θ) and finger positions in W, moved onto the equality constraints of the segment's
    states.

    - Flat on face i: θ is set to the angle at which face i is on the table.
    - Pivoting on corner i: θ is clamped to the angles between those at which face i and face i − 1
      are on the table, at which every corner is at or above corner i.
    - Every state with corners at height 0: z is shifted so that the lowest of those corners is at
      height 0.
    - A finger in contact with face i: x is projected onto face i offset by r along nᵢ, with r the
      finger radius and nᵢ the face's outward normal, and clamped to the face's ends.
    - A free finger beyond face i: x is projected onto nᵢᵀx ≥ nᵢᵀvᵢ + r, with vᵢ the face's start.
    """
    p, theta = pose[:2].copy(), pose[2]
    if object_state.contact in (TableContact.FLAT, TableContact.OVERHANG):
        theta = _angle_of_face_on_table(problem, object_state.index)
    if object_state.contact == TableContact.PIVOT:
        theta = _clamp_pivot_angle(problem, object_state.index, theta)
    R = _rotation(theta)
    corners = object_state.corners_at_zero_height(problem.num_faces)
    if corners:
        heights = [(p + R @ problem.object_vertices[c])[1] for c in corners]
        p[1] -= min(heights)
    x = (finger_positions_W - p) @ R
    for j, state in enumerate(finger_states):
        start, end, normal = problem.face(state.face_idx)
        offset = normal @ start + problem.finger_radius
        if state.is_contact:
            tangent = np.array([-normal[1], normal[0]])
            along = np.clip(tangent @ x[j], tangent @ start, tangent @ end)
            x[j] = offset * normal + along * tangent
        elif normal @ x[j] < offset:
            x[j] += (offset - normal @ x[j]) * normal
    return np.array([p[0], p[1], np.cos(theta), np.sin(theta)]), x


def _clamp_pivot_angle(problem: VerticalPlaneProblem, corner: int, theta: float) -> float:
    """Returns the angle nearest to theta in the arc that runs counterclockwise from θᵢ to θᵢ₋₁,
    where θᵢ and θᵢ₋₁ are the angles at which face i = corner and face i − 1 are on the table."""
    lower = _angle_of_face_on_table(problem, corner)
    upper = _angle_of_face_on_table(problem, (corner - 1) % problem.num_faces)
    arc = (upper - lower) % (2 * np.pi)
    offset = (theta - lower) % (2 * np.pi)
    if offset <= arc:
        return theta
    return upper if offset - arc < 2 * np.pi - offset else lower


def _angle_of_face_on_table(problem: VerticalPlaneProblem, face: int) -> float:
    """Returns θ = atan2(−n_x, −n_z), the object's angle at which face is on the table, where
    (n_x, n_z) is the face's outward normal in B."""
    _, _, normal = problem.face(face)
    return float(np.arctan2(-normal[0], -normal[1]))


def _finger_positions_in_body(z: npt.NDArray[np.float64], num_fingers: int) -> npt.NDArray[np.float64]:
    return z[4 : 4 + 2 * num_fingers].reshape(num_fingers, 2)


def _finger_forces_in_body(z: npt.NDArray[np.float64], num_fingers: int) -> npt.NDArray[np.float64]:
    return z[4 + 2 * num_fingers : 4 + 4 * num_fingers].reshape(num_fingers, 2)


def _finger_positions_in_world(z: npt.NDArray[np.float64], num_fingers: int) -> npt.NDArray[np.float64]:
    return z[:2] + _finger_positions_in_body(z, num_fingers) @ _rotation(np.arctan2(z[3], z[2])).T


def _rotation(theta: float) -> npt.NDArray[np.float64]:
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi
