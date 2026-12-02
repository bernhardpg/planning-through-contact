"""A plan of an object on a table in a vertical plane, sampled at a fixed frame rate for video.

The world frame W has x horizontal and z up, and the table top is at z = 0. The object frame B has
its origin at the object's center of mass, and the object has vertices c₀, …, c_{F−1} in B,
counterclockwise. A knot point holds the object's pose (p, cos θ, sin θ), the finger positions xⱼ
and forces fⱼ in B, the table forces λ_c at the corners, the force λ_e at the table's edge point,
and, when the problem has a wall, the wall forces at the corners, all ordered as in
knot_point_values of vertical_plane_manipulation. The table, edge and wall forces are in W.

Knot point k is shown at time k Δt, for a fixed time step Δt. Between knot points:
- θ and each xⱼ follow the piecewise cubic Hermite interpolant that keeps monotone data monotone
  (PCHIP) through all knot points. A quantity that is constant over two knot intervals stays
  constant between them, so a finger in contact stays on its face and a flat object stays flat.
- the position follows from an anchor point a on the object. Within a segment, a is the first
  corner on the table, or the origin of B when no corner is on the table. Its world position
  a_W = p + R a follows PCHIP through the segment's knot points, and p = a_W − R(θ) a. So a
  sticking corner stays where it is, and the pose is exact at every knot point.
- each force, in W, is linear between the knot points of its own segment, and from the
  segment's last knot point with a force to the segment's end it keeps that value. At a segment
  boundary every force steps to the next segment's value. A force is 0 for the whole of a segment
  whose states say the contact is absent: a free finger, a corner not on the table or not against
  the wall, and the edge when the object does not overhang. The segment's last knot point is the
  next segment's first, so the forces of segment s come from its first n − 1 knot points, the ones
  that carry its forces.
A force acts at its contact point at the interpolated pose: a finger's at xⱼ − r nᵢ, with r the
finger's radius and nᵢ the outward normal of the face of the finger's state, a corner force at
the corner, and the edge force at the edge point (x_e, 0).

Each frame also holds the friction cone of every contact that its segment's states say is
active, at the force's contact point. The normal of a finger's cone is −nᵢ in W, of a table or
edge cone the z axis, and of a wall cone the −x axis. The friction coefficient is the
finger-object one for a finger, the table's for the table and the edge, and the wall's for the
wall, as in the constraints of vertical_plane_manipulation.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator

from planning_through_contact.planning.planar.multi_finger_pushing import polygon_face


@dataclass(frozen=True)
class Force:
    """A force in newtons acting at a point, both in W as (x, z)."""

    point: tuple[float, float]
    vector: tuple[float, float]


@dataclass(frozen=True)
class FrictionCone:
    """The friction cone of a contact: the forces in W at the point whose angle to the unit normal
    is at most atan(μ), with μ the friction coefficient. The normal points into the object."""

    point: tuple[float, float]
    normal: tuple[float, float]
    friction_coeff: float


@dataclass(frozen=True)
class Frame:
    """The object's pose (x, z, θ), the finger centers in W, and the forces at one instant.

    table_forces has one entry per corner of the object, and wall_forces one per corner or none
    when there is no wall. A force that does not act has the zero vector. friction_cones has one
    entry per contact that is active in the frame's segment.
    """

    time: float
    object_pose: tuple[float, float, float]
    finger_positions: list[tuple[float, float]]
    finger_forces: list[Force]
    table_forces: list[Force]
    edge_force: Force
    wall_forces: list[Force]
    friction_cones: list[FrictionCone] = field(default_factory=list)


@dataclass(frozen=True)
class Scene:
    """The problem's geometry and one Frame per video frame.

    table_edge_x and wall_x are None when the table has no edge or there is no wall. The wall
    covers x ≥ wall_x. knot_point_times holds the time of every knot point.
    """

    object_vertices: list[tuple[float, float]]
    finger_radius: float
    table_edge_x: float | None
    wall_x: float | None
    frames_per_second: float
    knot_point_times: list[float]
    frames: list[Frame]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text())
        return cls(
            object_vertices=[tuple(v) for v in data["object_vertices"]],
            finger_radius=data["finger_radius"],
            table_edge_x=data["table_edge_x"],
            wall_x=data["wall_x"],
            frames_per_second=data["frames_per_second"],
            knot_point_times=data["knot_point_times"],
            frames=[_frame_from_dict(frame) for frame in data["frames"]],
        )


class _KnotPointLayout:
    """Reads the entries of knot point values (p, cos θ, sin θ, x₀, …, f₀, …, λ₀, …, λ_e, λ_w₀, …)."""

    def __init__(self, num_corners: int, num_fingers: int, has_wall: bool) -> None:
        self.num_corners = num_corners
        self.num_fingers = num_fingers
        self.has_wall = has_wall
        self.edge_start = 4 + 4 * num_fingers + 2 * num_corners
        self.size = self.edge_start + 2 + (2 * num_corners if has_wall else 0)

    def finger_position(self, z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
        return z[..., 4 + 2 * j : 6 + 2 * j]

    def finger_force(self, z: npt.NDArray[np.float64], j: int) -> npt.NDArray[np.float64]:
        start = 4 + 2 * self.num_fingers + 2 * j
        return z[..., start : start + 2]

    def table_force(self, z: npt.NDArray[np.float64], c: int) -> npt.NDArray[np.float64]:
        start = 4 + 4 * self.num_fingers + 2 * c
        return z[..., start : start + 2]

    def edge_force(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return z[..., self.edge_start : self.edge_start + 2]

    def wall_force(self, z: npt.NDArray[np.float64], c: int) -> npt.NDArray[np.float64]:
        start = self.edge_start + 2 + 2 * c
        return z[..., start : start + 2]


def make_scene_from_run_case(
    case: dict, knot_interval_duration: float, frames_per_second: float
) -> Scene:
    """Returns the Scene of the rounded plan of one case entry of a run.json.

    case is the entry as written by plan_cases_with_graph, with one setting in results, and
    knot_interval_duration is the time Δt between consecutive knot points.
    """
    problem = case["problem"]
    vertices = np.array(problem["object_vertices"])
    num_fingers = problem["num_fingers"]
    wall_x = problem["wall"]["x"] if problem.get("wall") else None
    (setting,) = case["results"].values()
    rounding = setting["rounding"]
    if not rounding["success"]:
        raise ValueError(f"The rounded plan of {case['name']} failed. Pick a case whose rounding succeeded.")
    knot_points = np.array(rounding["knot_points"])
    segments = case["segments"]
    num_intervals = len(knot_points) - 1
    if num_intervals % len(segments) != 0:
        raise ValueError(f"{len(knot_points)} knot points do not split into {len(segments)} segments.")
    intervals_per_segment = num_intervals // len(segments)
    layout = _KnotPointLayout(len(vertices), num_fingers, wall_x is not None)
    if knot_points.shape[1] != layout.size:
        raise ValueError(f"Knot points have {knot_points.shape[1]} entries, the layout expects {layout.size}.")

    knot_times = knot_interval_duration * np.arange(len(knot_points))
    times = np.arange(0.0, knot_times[-1] + 1e-9, 1.0 / frames_per_second)
    theta = np.unwrap(np.arctan2(knot_points[:, 3], knot_points[:, 2]))
    theta_at = PchipInterpolator(knot_times, theta)
    fingers_in_B_at = [
        PchipInterpolator(knot_times, layout.finger_position(knot_points, j)) for j in range(num_fingers)
    ]
    positions = _interpolate_positions(
        knot_points, knot_times, theta, segments, intervals_per_segment, vertices, times
    )
    # Frame i lies in segment s when s m Δt ≤ t < (s + 1) m Δt, with m knot intervals per
    # segment. The small offset keeps a time on a boundary in the later segment.
    segment_indices = [
        min(int(t / knot_interval_duration + 1e-9) // intervals_per_segment, len(segments) - 1)
        for t in times
    ]
    frames = [
        _make_frame(
            t,
            positions[i],
            float(theta_at(t)),
            [finger_at(t) for finger_at in fingers_in_B_at],
            _segment_forces(knot_points, knot_times, segments, s, intervals_per_segment, t, layout),
            segments[s],
            problem,
            layout,
        )
        for i, (t, s) in enumerate(zip(times, segment_indices))
    ]
    return Scene(
        object_vertices=[tuple(v) for v in vertices.tolist()],
        finger_radius=problem["finger_radius"],
        table_edge_x=problem["table_edge_x"],
        wall_x=wall_x,
        frames_per_second=frames_per_second,
        knot_point_times=knot_times.tolist(),
        frames=frames,
    )


def _interpolate_positions(
    knot_points: npt.NDArray[np.float64],
    knot_times: npt.NDArray[np.float64],
    theta: npt.NDArray[np.float64],
    segments: list[dict],
    intervals_per_segment: int,
    vertices: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Returns p at each time, from the anchor point of each segment, as in the module docstring."""
    theta_at = PchipInterpolator(knot_times, theta)
    positions = np.zeros((len(times), 2))
    for s, segment in enumerate(segments):
        corners = segment["corners_on_table"]
        anchor = vertices[corners[0]] if corners else np.zeros(2)
        k = slice(s * intervals_per_segment, (s + 1) * intervals_per_segment + 1)
        anchor_W = knot_points[k, 0:2] + np.array([_rotation(th) @ anchor for th in theta[k]])
        anchor_W_at = PchipInterpolator(knot_times[k], anchor_W)
        is_last = s == len(segments) - 1
        in_segment = (times >= knot_times[k][0]) & ((times <= knot_times[k][-1]) if is_last else (times < knot_times[k][-1]))
        positions[in_segment] = [
            anchor_W_at(t) - _rotation(float(theta_at(t))) @ anchor for t in times[in_segment]
        ]
    return positions


def _segment_forces(
    knot_points: npt.NDArray[np.float64],
    knot_times: npt.NDArray[np.float64],
    segments: list[dict],
    s: int,
    intervals_per_segment: int,
    t: float,
    layout: _KnotPointLayout,
) -> npt.NDArray[np.float64]:
    """Returns the knot point values at time t in segment s, with every force as in the module
    docstring. The other entries are not used."""
    first = s * intervals_per_segment
    own = slice(first, first + intervals_per_segment)
    # np.interp holds the last value past the last of the segment's own knot points.
    z = np.array([np.interp(t, knot_times[own], knot_points[own, i]) for i in range(knot_points.shape[1])])
    segment = segments[s]
    for j, finger in enumerate(segment["fingers"]):
        if not finger["is_contact"]:
            layout.finger_force(z, j)[:] = 0.0
    for c in range(layout.num_corners):
        if c not in segment["corners_on_table"]:
            layout.table_force(z, c)[:] = 0.0
        if layout.has_wall and c not in _corners_against_wall(segment["object_state"], layout.num_corners):
            layout.wall_force(z, c)[:] = 0.0
    if not segment["edge_contact"]:
        layout.edge_force(z)[:] = 0.0
    return z


def _corners_against_wall(object_state_name: str, num_corners: int) -> list[int]:
    """Returns the corners against the wall, read from an object state name that ends in
    _wall_face_i_<motion> (corners i and i + 1) or _wall_corner_i_<motion> (corner i)."""
    match = re.search(r"_wall_(face|corner)_(\d+)_", object_state_name)
    if match is None:
        return []
    i = int(match.group(2))
    return [i, (i + 1) % num_corners] if match.group(1) == "face" else [i]


def _make_frame(
    t: float,
    p: npt.NDArray[np.float64],
    theta: float,
    fingers_in_B: list[npt.NDArray[np.float64]],
    z: npt.NDArray[np.float64],
    segment: dict,
    problem: dict,
    layout: _KnotPointLayout,
) -> Frame:
    R = _rotation(theta)
    vertices = np.array(problem["object_vertices"])
    corners_W = [p + R @ c for c in vertices]
    finger_radius = problem["finger_radius"]
    table_edge_x = problem["table_edge_x"]
    finger_normals_W = [R @ polygon_face(vertices, finger["face"])[2] for finger in segment["fingers"]]
    finger_forces = [
        Force(
            _pair(p + R @ x - finger_radius * normal),
            _pair(R @ layout.finger_force(z, j)),
        )
        for j, (x, normal) in enumerate(zip(fingers_in_B, finger_normals_W))
    ]
    finger_cones = [
        FrictionCone(force.point, _pair(-normal), problem["finger_object_friction_coeff"])
        for force, normal, finger in zip(finger_forces, finger_normals_W, segment["fingers"])
        if finger["is_contact"]
    ]
    edge_point = (table_edge_x, 0.0) if table_edge_x is not None else (0.0, 0.0)
    return Frame(
        time=float(t),
        object_pose=(float(p[0]), float(p[1]), theta),
        finger_positions=[_pair(p + R @ x) for x in fingers_in_B],
        finger_forces=finger_forces,
        table_forces=[Force(_pair(c), _pair(layout.table_force(z, i))) for i, c in enumerate(corners_W)],
        edge_force=Force(edge_point, _pair(layout.edge_force(z))),
        wall_forces=[Force(_pair(c), _pair(layout.wall_force(z, i))) for i, c in enumerate(corners_W)]
        if layout.has_wall
        else [],
        friction_cones=finger_cones + table_and_wall_friction_cones(problem, segment, corners_W),
    )


def table_and_wall_friction_cones(
    problem: dict, segment: dict, corners_W: list[npt.NDArray[np.float64]]
) -> list[FrictionCone]:
    """Returns the friction cones of the segment's corners on the table, its edge contact and its
    corners against the wall, for the object's corners at corners_W."""
    table = [
        FrictionCone(_pair(corners_W[c]), (0.0, 1.0), problem["table_friction_coeff"])
        for c in segment["corners_on_table"]
    ]
    if segment["edge_contact"]:
        table.append(FrictionCone((problem["table_edge_x"], 0.0), (0.0, 1.0), problem["table_friction_coeff"]))
    wall = (
        [
            FrictionCone(_pair(corners_W[c]), (-1.0, 0.0), problem["wall"]["friction_coeff"])
            for c in _corners_against_wall(segment["object_state"], len(corners_W))
        ]
        if problem.get("wall")
        else []
    )
    return table + wall


def _frame_from_dict(data: dict) -> Frame:
    def force(entry: dict) -> Force:
        return Force(tuple(entry["point"]), tuple(entry["vector"]))

    return Frame(
        time=data["time"],
        object_pose=tuple(data["object_pose"]),
        finger_positions=[tuple(x) for x in data["finger_positions"]],
        finger_forces=[force(f) for f in data["finger_forces"]],
        table_forces=[force(f) for f in data["table_forces"]],
        edge_force=force(data["edge_force"]),
        wall_forces=[force(f) for f in data["wall_forces"]],
        friction_cones=[
            FrictionCone(tuple(cone["point"]), tuple(cone["normal"]), cone["friction_coeff"])
            for cone in data.get("friction_cones", [])
        ],
    )


def _rotation(theta: float) -> npt.NDArray[np.float64]:
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def _pair(v: npt.NDArray[np.float64]) -> tuple[float, float]:
    return (float(v[0]), float(v[1]))
