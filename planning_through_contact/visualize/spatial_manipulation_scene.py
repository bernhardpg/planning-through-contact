"""A plan of a box on a table in 3D, sampled at a fixed frame rate for video.

The world frame W has x and y horizontal and z up, and the table top is at z = 0. The object frame
B has its origin at the box's center and its axes along the box's edges. Face 2a has the outward
normal +e_a and face 2a + 1 the outward normal −e_a, for a = 0, 1, 2. A knot point holds the pose
(p, R) with R row by row, the finger centers xⱼ and forces fⱼ in B, and one table force λ_c in W
per corner c, ordered as in knot_point_values of spatial_manipulation.

Knot point k is shown at time k Δt, for a fixed time step Δt. Between knot points:
- R turns about one axis per knot interval. With R_kᵀR_{k+1} = exp(φ_k [a_k]×), for a unit axis
  a_k in B and an angle φ_k ≥ 0, R(t) = R_k exp((s(t) − s_k) [a_k]×) for t_k ≤ t ≤ t_{k+1}. Here
  s_k = φ₀ + … + φ_{k−1} is the angle turned up to knot point k, and s(t) follows the piecewise
  cubic Hermite interpolant that keeps monotone data monotone (PCHIP) through the s_k. So R is
  exact at every knot point, its angular speed is continuous, and a box that pivots about an edge
  turns about that edge between knot points.
- each xⱼ follows PCHIP through all knot points. A finger in contact stays on its face.
- the position follows from an anchor point a on the box. Within a segment, a is the first corner
  on the table, or the origin of B when no corner is on the table. Its world position
  a_W = p + R a follows PCHIP through the segment's knot points, and p = a_W − R a. So a sticking
  corner stays where it is, and the pose is exact at every knot point.
- each force is linear between the knot points of its own segment, and from the segment's last
  knot point with a force to the segment's end it keeps that value. At a segment boundary every
  force steps to the next segment's value. A force is 0 for the whole of a segment whose states
  say the contact is absent: a free finger, or a corner not on the table. The segment's last knot
  point is the next segment's first, so the forces of segment s come from its first n − 1 knot
  points, the ones that carry its forces. A finger force is interpolated in B and a table force
  in W. This is force_interpolation "linear_within_segment".
- with force_interpolation "linear_within_mode", a force is instead linear between the knot points
  of the run of consecutive segments in which its contact is active: the same finger on the same
  face, or the same corner on the table. It keeps the value of the run's last knot point with a
  force to the run's end. So it steps only where its contact starts or stops.
A force acts at its contact point at the interpolated pose: a finger's at xⱼ − r nᵢ, with r the
finger's radius and nᵢ the outward normal of the face of the finger's state, and a table force at
its corner.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from planning_through_contact.planning.spatial.spatial_manipulation import nearest_rotation

Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class Force:
    """A force in newtons acting at a point, both in W."""

    point: Vector3
    vector: Vector3


@dataclass(frozen=True)
class Frame:
    """The box's pose, the finger centers in W, and the forces at one instant.

    object_rotation is R row by row. table_forces has one entry per corner of the box. A force that
    does not act has the zero vector.
    """

    time: float
    object_position: Vector3
    object_rotation: tuple[float, ...]
    finger_positions: list[Vector3]
    finger_forces: list[Force]
    table_forces: list[Force]


@dataclass(frozen=True)
class Scene:
    """The box's half extents and corners in B, the finger radius, and one Frame per video frame.

    knot_point_times holds the time of every knot point.
    """

    half_extents: Vector3
    corners: list[Vector3]
    finger_radius: float
    frames_per_second: float
    knot_point_times: list[float]
    frames: list[Frame]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text())
        return cls(
            half_extents=tuple(data["half_extents"]),
            corners=[tuple(c) for c in data["corners"]],
            finger_radius=data["finger_radius"],
            frames_per_second=data["frames_per_second"],
            knot_point_times=data["knot_point_times"],
            frames=[_frame_from_dict(frame) for frame in data["frames"]],
        )


class _Segment(NamedTuple):
    """The corners of a segment's object state on the table, and per finger whether it is in
    contact and the face of its state."""

    corners_on_table: list[int]
    finger_is_contact: list[bool]
    finger_faces: list[int]


class _KnotPointLayout:
    """Reads the entries of knot point values (p, R, x₀, …, f₀, …, λ₀, …)."""

    def __init__(self, num_corners: int, num_fingers: int) -> None:
        self.num_corners = num_corners
        self.num_fingers = num_fingers
        self.size = 12 + 6 * num_fingers + 3 * num_corners

    def position(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return z[..., 0:3]

    def rotation(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return z[..., 3:12].reshape(*z.shape[:-1], 3, 3)

    def finger_position(self, z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
        return z[..., 12 + 3 * j : 15 + 3 * j]

    def finger_force(self, z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
        start = 12 + 3 * self.num_fingers + 3 * j
        return z[..., start : start + 3]

    def table_force(self, z: npt.NDArray[np.float64], c: int) -> npt.NDArray[np.float64]:
        start = 12 + 6 * self.num_fingers + 3 * c
        return z[..., start : start + 3]


def make_scene_from_run_case(
    problem: dict,
    case: dict,
    knot_interval_duration: float,
    frames_per_second: float,
    force_interpolation: str = "linear_within_segment",
) -> Scene:
    """Returns the Scene of the rounded plan of one case of a run.json.

    problem is the run's problem entry and case one of its cases, as written by solve_cases.py or
    plan_with_graph.py. knot_interval_duration is the time Δt between consecutive knot points.
    force_interpolation is "linear_within_segment" or "linear_within_mode", as in the module
    docstring.
    """
    if force_interpolation not in ("linear_within_segment", "linear_within_mode"):
        raise ValueError(f"Unknown force_interpolation {force_interpolation}.")
    rounding = case["rounding"]
    if not rounding["success"]:
        raise ValueError(f"The rounded plan of {case['name']} failed. Pick a case whose rounding succeeded.")
    corners = np.array(problem["corners"])
    half_extents = np.array(problem["half_extents"])
    num_fingers = problem["num_fingers"]
    knot_points = np.array(rounding["knot_points"])
    segments = [
        _segment_from_state_names(o, f, corners, half_extents)
        for o, f in zip(case["object_states"], case["finger_states"])
    ]
    num_intervals = len(knot_points) - 1
    if num_intervals % len(segments) != 0:
        raise ValueError(f"{len(knot_points)} knot points do not split into {len(segments)} segments.")
    intervals_per_segment = num_intervals // len(segments)
    layout = _KnotPointLayout(len(corners), num_fingers)
    if knot_points.shape[1] != layout.size:
        raise ValueError(f"Knot points have {knot_points.shape[1]} entries, the layout expects {layout.size}.")

    knot_times = knot_interval_duration * np.arange(len(knot_points))
    times = np.arange(0.0, knot_times[-1] + 1e-9, 1.0 / frames_per_second)
    knot_rotations = np.array([nearest_rotation(R) for R in layout.rotation(knot_points)])
    rotations = _interpolate_rotations(knot_rotations, knot_times, times)
    fingers_in_B_at = [
        PchipInterpolator(knot_times, layout.finger_position(knot_points, j)) for j in range(num_fingers)
    ]
    # Frame i lies in segment s when s m Δt ≤ t < (s + 1) m Δt, with m knot intervals per
    # segment. The small offset keeps a time on a boundary in the later segment.
    segment_indices = np.array(
        [
            min(int(t / knot_interval_duration + 1e-9) // intervals_per_segment, len(segments) - 1)
            for t in times
        ]
    )
    anchors = [corners[segment.corners_on_table[0]] if segment.corners_on_table else np.zeros(3) for segment in segments]
    positions = _interpolate_positions(
        layout.position(knot_points), knot_rotations, knot_times, anchors, intervals_per_segment, rotations, times, segment_indices
    )
    frames = [
        _make_frame(
            t,
            positions[i],
            rotations[i],
            [finger_at(t) for finger_at in fingers_in_B_at],
            _segment_forces(
                knot_points, knot_times, segments, s, intervals_per_segment, t, layout, force_interpolation
            ),
            segments[s],
            corners,
            half_extents,
            problem["finger_radius"],
            layout,
        )
        for i, (t, s) in enumerate(zip(times, segment_indices))
    ]
    return Scene(
        half_extents=tuple(half_extents.tolist()),
        corners=[tuple(c) for c in corners.tolist()],
        finger_radius=problem["finger_radius"],
        frames_per_second=frames_per_second,
        knot_point_times=knot_times.tolist(),
        frames=frames,
    )


def _face(i: int, half_extents: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float]:
    """Returns (nᵢ, dᵢ) of face i: its outward normal and its plane nᵢᵀy = dᵢ."""
    # TODO: the same rule as SpatialManipulationProblem.face, which needs the full problem.
    axis, sign = i // 2, 1.0 - 2.0 * (i % 2)
    return sign * np.eye(3)[axis], float(half_extents[axis])


def _segment_from_state_names(
    object_state_name: str,
    finger_state_names: list[str],
    corners: npt.NDArray[np.float64],
    half_extents: npt.NDArray[np.float64],
) -> _Segment:
    """Returns the segment of the states named as in run.json, such as pivot_0_5 and contact_4.

    The corners on the table are the corners c with nᵢᵀc = dᵢ for every face i of the object state.
    """
    faces = [int(i) for i in object_state_name.split("_")[1:]]
    corners_on_table = [
        c
        for c, corner in enumerate(corners)
        if faces and all(np.isclose(n @ corner, d) for n, d in (_face(i, half_extents) for i in faces))
    ]
    return _Segment(
        corners_on_table=corners_on_table,
        finger_is_contact=[name.split("_")[0] == "contact" for name in finger_state_names],
        finger_faces=[int(name.split("_")[1]) for name in finger_state_names],
    )


def _interpolate_rotations(
    knot_rotations: npt.NDArray[np.float64], knot_times: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Returns R at each time, turning about one axis per knot interval as in the module docstring."""
    knots = Rotation.from_matrix(knot_rotations)
    # steps[k] = φ_k a_k, with R_kᵀR_{k+1} = exp(φ_k [a_k]×).
    steps = (knots[:-1].inv() * knots[1:]).as_rotvec()
    angles = np.linalg.norm(steps, axis=1)
    s_at = PchipInterpolator(knot_times, np.concatenate([[0.0], np.cumsum(angles)]))
    s_knots = s_at(knot_times)
    intervals = np.clip(np.searchsorted(knot_times, times, side="right") - 1, 0, len(steps) - 1)
    turned = [
        steps[k] * (s_at(t) - s_knots[k]) / angles[k] if angles[k] > 0.0 else np.zeros(3)
        for t, k in zip(times, intervals)
    ]
    return (knots[intervals] * Rotation.from_rotvec(turned)).as_matrix()


def _interpolate_positions(
    knot_positions: npt.NDArray[np.float64],
    knot_rotations: npt.NDArray[np.float64],
    knot_times: npt.NDArray[np.float64],
    anchors: list[npt.NDArray[np.float64]],
    intervals_per_segment: int,
    rotations: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    segment_indices: npt.NDArray[np.int_],
) -> npt.NDArray[np.float64]:
    """Returns p at each time, from the anchor point a of each segment, as in the module docstring."""
    positions = np.zeros((len(times), 3))
    for s, a in enumerate(anchors):
        k = slice(s * intervals_per_segment, (s + 1) * intervals_per_segment + 1)
        anchor_W_at = PchipInterpolator(knot_times[k], knot_positions[k] + knot_rotations[k] @ a)
        in_segment = segment_indices == s
        positions[in_segment] = anchor_W_at(times[in_segment]) - rotations[in_segment] @ a
    return positions


def _segment_forces(
    knot_points: npt.NDArray[np.float64],
    knot_times: npt.NDArray[np.float64],
    segments: list[_Segment],
    s: int,
    intervals_per_segment: int,
    t: float,
    layout: _KnotPointLayout,
    force_interpolation: str,
) -> npt.NDArray[np.float64]:
    """Returns the knot point values at time t in segment s, with every force as in the module
    docstring. The other entries are not used."""

    def own_knot_points(first_segment: int, last_segment: int) -> slice:
        # np.interp holds the last value past the last of these knot points.
        return slice(first_segment * intervals_per_segment, (last_segment + 1) * intervals_per_segment)

    def interpolate(columns: npt.NDArray[np.float64], k: slice) -> npt.NDArray[np.float64]:
        return np.array([np.interp(t, knot_times[k], columns[k, i]) for i in range(columns.shape[1])])

    def run(contact_of: callable) -> slice:
        """Returns the own knot points of the run of segments around s with the contact of s."""
        if force_interpolation == "linear_within_segment":
            return own_knot_points(s, s)
        first, last = s, s
        while first > 0 and contact_of(segments[first - 1]) == contact_of(segments[s]):
            first -= 1
        while last < len(segments) - 1 and contact_of(segments[last + 1]) == contact_of(segments[s]):
            last += 1
        return own_knot_points(first, last)

    z = interpolate(knot_points, own_knot_points(s, s))
    segment = segments[s]
    for j, is_contact in enumerate(segment.finger_is_contact):
        force = layout.finger_force(z, j)
        if not is_contact:
            force[:] = 0.0
            continue
        k = run(lambda g: (g.finger_is_contact[j], g.finger_faces[j]))
        force[:] = interpolate(layout.finger_force(knot_points, j), k)
    for c in range(layout.num_corners):
        force = layout.table_force(z, c)
        if c not in segment.corners_on_table:
            force[:] = 0.0
            continue
        k = run(lambda g: c in g.corners_on_table)
        force[:] = interpolate(layout.table_force(knot_points, c), k)
    return z


def _make_frame(
    t: float,
    p: npt.NDArray[np.float64],
    R: npt.NDArray[np.float64],
    fingers_in_B: list[npt.NDArray[np.float64]],
    z: npt.NDArray[np.float64],
    segment: _Segment,
    corners: npt.NDArray[np.float64],
    half_extents: npt.NDArray[np.float64],
    finger_radius: float,
    layout: _KnotPointLayout,
) -> Frame:
    finger_forces = [
        Force(
            _triple(p + R @ (x - finger_radius * _face(face, half_extents)[0])),
            _triple(R @ layout.finger_force(z, j)),
        )
        for j, (x, face) in enumerate(zip(fingers_in_B, segment.finger_faces))
    ]
    return Frame(
        time=float(t),
        object_position=_triple(p),
        object_rotation=tuple(float(v) for v in R.flatten()),
        finger_positions=[_triple(p + R @ x) for x in fingers_in_B],
        finger_forces=finger_forces,
        table_forces=[
            Force(_triple(p + R @ c), _triple(layout.table_force(z, i))) for i, c in enumerate(corners)
        ],
    )


def _frame_from_dict(data: dict) -> Frame:
    def force(entry: dict) -> Force:
        return Force(tuple(entry["point"]), tuple(entry["vector"]))

    return Frame(
        time=data["time"],
        object_position=tuple(data["object_position"]),
        object_rotation=tuple(data["object_rotation"]),
        finger_positions=[tuple(x) for x in data["finger_positions"]],
        finger_forces=[force(f) for f in data["finger_forces"]],
        table_forces=[force(f) for f in data["table_forces"]],
    )


def _triple(v: npt.NDArray[np.float64]) -> Vector3:
    return (float(v[0]), float(v[1]), float(v[2]))
