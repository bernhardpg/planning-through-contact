"""Animates each case of a run of solve_cases.py in Meshcat, as standalone HTML files and one page.

The rounded (SNOPT) trajectory is drawn solid and the relaxed one (first moments) translucent, with
the target pose in red, the fingers in orange, and the finger and table forces as black arrows. Each
trajectory's box, fingers and forces are in one group, "rounded" or "relaxed", so that Meshcat's
controls show or hide them together. The relaxed forces are the first moments of the force
variables, drawn as they are. The relaxed rotations are drawn as their nearest rotation matrix.

The force at knot point k acts over the time step from t_k to t_{k+1}. Each force arrow is a
child of its box, so it moves with the box. Its contact point and its vector are fixed in the box
frame from t_k until one frame before t_{k+1}. There it switches to the values of the next knot
point, or is hidden. A table force is given in the world frame at knot point k. Its arrow is drawn
as the same vector in the box frame over the whole time step. An arrow is a cylinder for its shaft
and a cone for its head, with its tail at the contact point: a finger's at x − r nᵢ on the face of
its state, and a corner force's at the corner. Its length is FORCE_ARROW_LENGTH_PER_NEWTON times
the force's norm, of which the head takes ARROW_HEAD_FRACTION. When the box overhangs the table's
edge, the table also pushes at the two points where the table's edge crosses the face the box is
flat on,
and each of these forces has an arrow at its crossing point.

Behind the arrows, every contact that is active in the segment of knot point k, as the case's
object and finger states say, has its friction pyramid drawn as a translucent yellow pyramid of
fixed height, with the same timing and frame as the arrows. Each force lies in its pyramid
|tᵀf| ≤ μ nᵀf for both tangents t. The table's contacts are the corners on the table and, when the
box overhangs the edge, the two crossing points. A table pyramid has its apex at the contact, n = z
and the tangents x and y of the world frame, and μ the table's friction coefficient. A finger's pyramid
has its apex at the contact point x − r nᵢ, n = −nᵢ and the face's tangents, and μ the
finger-object friction coefficient. Both coefficients are read from the problem in run.json.

Everything is read from the run's run.json. The table is drawn over −TABLE_HALF_WIDTH ≤ x ≤ x_e
for a case with the table edge x_e, and over −TABLE_HALF_WIDTH ≤ x ≤ TABLE_HALF_WIDTH for a case
without one. A case's table edge is its table_edge_x, or, when the case has no such key, the
table_edge_x of the run's problem. Next to it, per case, this writes meshcat_<case>.html
with both trajectories in one view, and meshcat_<case>_relaxed.html and meshcat_<case>_rounded.html
with one trajectory each. The page cases.html shows, per case, the relaxed and the rounded view side
by side, with the same camera.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/spatial_manipulation/show_cases_in_meshcat.py <run folder>
"""

import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.geometry import Box, Cylinder, Meshcat, MeshcatCone, Rgba, Sphere
from pydrake.math import RigidTransform, RollPitchYaw, RotationMatrix

from planning_through_contact.planning.planar.multi_finger_pushing import FingerState
from planning_through_contact.planning.spatial.spatial_manipulation import ObjectState, nearest_rotation

SECONDS_PER_KNOT_POINT = 0.6
FRAMES_PER_SECOND = 30
# Length in metres of a force arrow for a force of 1 N.
FORCE_ARROW_LENGTH_PER_NEWTON = 0.15
FORCE_ARROW_RADIUS = 0.002
# The head's length as a fraction of the arrow's length, and its radius at the base.
ARROW_HEAD_FRACTION = 0.2
ARROW_HEAD_RADIUS = 2.5 * FORCE_ARROW_RADIUS
FORCE_DRAWING_TOLERANCE = 1e-6
TABLE_HALF_WIDTH = 0.25
# The camera looks at the middle between the start and the target from this offset.
CAMERA_OFFSET = np.array([0.1, -0.45, 0.25])
BLUE = Rgba(0.12, 0.47, 0.71, 1.0)
BLUE_TRANSLUCENT = Rgba(0.12, 0.47, 0.71, 0.3)
ORANGE = Rgba(1.0, 0.5, 0.05, 1.0)
ORANGE_TRANSLUCENT = Rgba(1.0, 0.5, 0.05, 0.3)
RED_TRANSLUCENT = Rgba(0.84, 0.15, 0.16, 0.25)
GREY = Rgba(0.8, 0.8, 0.8, 1.0)
BLACK = Rgba(0.0, 0.0, 0.0, 1.0)
BLACK_TRANSLUCENT = Rgba(0.0, 0.0, 0.0, 0.3)
# Height in metres of a friction pyramid along its contact normal.
FRICTION_PYRAMID_HEIGHT = 0.04
YELLOW_TRANSLUCENT = Rgba(0.98, 0.84, 0.42, 0.45)
YELLOW_MORE_TRANSLUCENT = Rgba(0.98, 0.84, 0.42, 0.2)
IFRAME_HEIGHT_PX = 420
# The number of points where the table's edge crosses the face the box is flat on, when the box
# overhangs.
NUM_CROSSING_POINTS = 2


class SceneGeometry(NamedTuple):
    """The box's half extents, its corners in the box frame in the order of the table forces, the
    number of fingers, the finger radius, and the friction coefficients of the table and of the
    fingers on the box."""

    half_extents: npt.NDArray[np.float64]
    corners: npt.NDArray[np.float64]
    num_fingers: int
    finger_radius: float
    table_friction_coeff: float
    finger_object_friction_coeff: float


class Trajectory(NamedTuple):
    """The group name, the colors of the box, fingers, forces and friction pyramids, and the knot
    points of one solution. Each knot point is (p, R, x₀, …, f₀, …, λ₀, …, λ₇), with R flattened
    row by row, the finger positions x and forces f in the box frame, and one table force λ per
    corner in the world frame, 0 when the corner is not on the table. With a table edge, it ends
    with (s₀, s₁, λ_e₀, λ_e₁, γ₀, γ₁): for each crossing edge e of an overhang, the fraction s_e
    along it of the crossing point, and the crossing point's force in the world frame, λ_e, and in
    the box frame, γ_e, all 0 when the box does not overhang."""

    name: str
    box_color: Rgba
    finger_color: Rgba
    force_color: Rgba
    pyramid_color: Rgba
    knot_points: list[npt.NDArray[np.float64]]


def main() -> None:
    run_dir = Path(sys.argv[1])
    run = json.loads((run_dir / "run.json").read_text())
    problem = run["problem"]
    geometry = SceneGeometry(
        np.array(problem["half_extents"]),
        np.array(problem["corners"]),
        problem["num_fingers"],
        problem["finger_radius"],
        problem["table_friction_coeff"],
        problem["finger_object_friction_coeff"],
    )
    for case in run["cases"]:
        case = case | {"table_edge_x": _table_edge_x(run, case)}
        relaxed = Trajectory(
            "relaxed",
            BLUE_TRANSLUCENT,
            ORANGE_TRANSLUCENT,
            BLACK_TRANSLUCENT,
            YELLOW_MORE_TRANSLUCENT,
            [np.array(z) for z in case["relaxation"]["knot_points"]],
        )
        rounded = Trajectory(
            "rounded", BLUE, ORANGE, BLACK, YELLOW_TRANSLUCENT, [np.array(z) for z in case["rounding"]["knot_points"]]
        )
        for suffix, trajectories in (("", [rounded, relaxed]), ("_relaxed", [relaxed]), ("_rounded", [rounded])):
            path = run_dir / f"meshcat_{case['name']}{suffix}.html"
            path.write_text(_make_html(geometry, case, trajectories))
            print(f"Wrote {path}")
    page_path = run_dir / "cases.html"
    page_path.write_text(_make_page(run["cases"]))
    print(f"Wrote {page_path}")


def _table_edge_x(run: dict, case: dict) -> float | None:
    """Returns the table_edge_x of a case of run.json, or that of the run's problem when the case has
    none. Raises ValueError when neither has the key."""
    if "table_edge_x" in case:
        return case["table_edge_x"]
    if "table_edge_x" in run["problem"]:
        return run["problem"]["table_edge_x"]
    raise ValueError(
        f"Case {case['name']} of run.json has no table_edge_x, and nor does the run's problem. Plan "
        "the run again with the scripts of scripts/spatial_manipulation, which write it."
    )


def _make_html(geometry: SceneGeometry, case: dict, trajectories: list[Trajectory]) -> str:
    """Returns the standalone HTML of the animation of the trajectories of one case of run.json."""
    meshcat = Meshcat()
    _add_scene(meshcat, geometry, case, trajectories)
    meshcat.StartRecording(FRAMES_PER_SECOND, set_visualizations_while_recording=False)
    for trajectory in trajectories:
        _record_trajectory(meshcat, geometry, case, trajectory)
    meshcat.StopRecording()
    meshcat.PublishRecording()
    return meshcat.StaticHtml()


def _add_scene(meshcat: Meshcat, geometry: SceneGeometry, case: dict, trajectories: list[Trajectory]) -> None:
    meshcat.SetProperty("/Grid", "visible", False)
    meshcat.SetProperty("/Axes", "visible", False)
    target_pose = np.array(case["target_pose"])
    middle = 0.5 * (np.array(case["initial_pose"][:3]) + target_pose[:3])
    meshcat.SetCameraPose(middle + CAMERA_OFFSET, middle)
    size = 2 * geometry.half_extents
    table_edge_x = case["table_edge_x"]
    table_end_x = TABLE_HALF_WIDTH if table_edge_x is None else table_edge_x
    meshcat.SetObject("table", Box(table_end_x + TABLE_HALF_WIDTH, 2 * TABLE_HALF_WIDTH, 0.01), GREY)
    meshcat.SetTransform("table", RigidTransform([0.5 * (table_end_x - TABLE_HALF_WIDTH), 0.0, -0.005]))
    meshcat.SetObject("target", Box(*size), RED_TRANSLUCENT)
    meshcat.SetTransform("target", _pose(target_pose))
    for trajectory in trajectories:
        name = trajectory.name
        meshcat.SetObject(f"{name}/box", Box(*size), trajectory.box_color)
        for j in range(geometry.num_fingers):
            meshcat.SetObject(f"{name}/finger_{j}", Sphere(geometry.finger_radius), trajectory.finger_color)
            _set_arrow_object(meshcat, f"{name}/box/forces/finger_{j}", trajectory.force_color)
        for c in range(len(geometry.corners)):
            _set_arrow_object(meshcat, f"{name}/box/forces/corner_{c}", trajectory.force_color)
        for e in range(NUM_CROSSING_POINTS):
            _set_arrow_object(meshcat, f"{name}/box/forces/edge_{e}", trajectory.force_color)
        for j in range(geometry.num_fingers):
            _set_pyramid_object(
                meshcat, f"{name}/box/pyramids/finger_{j}", geometry.finger_object_friction_coeff, trajectory
            )
        for c in range(len(geometry.corners)):
            _set_pyramid_object(meshcat, f"{name}/box/pyramids/corner_{c}", geometry.table_friction_coeff, trajectory)
        for e in range(NUM_CROSSING_POINTS):
            _set_pyramid_object(meshcat, f"{name}/box/pyramids/edge_{e}", geometry.table_friction_coeff, trajectory)


def _set_arrow_object(meshcat: Meshcat, path: str, color: Rgba) -> None:
    """Sets an arrow's shaft, a cylinder of length 1 centred on its origin along z, and its head, a
    cone of height 1 with its apex at its origin, opening along +z. _set_arrow places and scales
    both."""
    meshcat.SetObject(f"{path}/shaft", Cylinder(FORCE_ARROW_RADIUS, 1.0), color)
    meshcat.SetObject(f"{path}/head", MeshcatCone(1.0, ARROW_HEAD_RADIUS, ARROW_HEAD_RADIUS), color)


def _set_pyramid_object(meshcat: Meshcat, path: str, mu: float, trajectory: Trajectory) -> None:
    """Sets a pyramid with its apex at the origin, its axis along +z with height h, and its base
    the square with half width μ h along x and y."""
    h = FRICTION_PYRAMID_HEIGHT
    w = mu * h
    vertices = np.array([[0.0, 0.0, 0.0], [w, w, h], [-w, w, h], [-w, -w, h], [w, -w, h]]).T
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 3, 2], [1, 4, 3]], dtype=np.int32).T
    meshcat.SetTriangleMesh(path, np.asfortranarray(vertices), np.asfortranarray(faces), trajectory.pyramid_color)
    meshcat.SetProperty(path, "visible", False)


def _record_trajectory(meshcat: Meshcat, geometry: SceneGeometry, case: dict, trajectory: Trajectory) -> None:
    """Records the box and fingers at every knot point, and each force arrow and friction pyramid
    as a step.

    Knot point k is at frame k F, with F frames per knot point. The arrows of knot point k are set
    at frame k F and again at frame (k + 1) F − 1, so that they stay fixed in the box frame over the
    step. The last knot point carries no force.
    """
    name = trajectory.name
    frames_per_knot_point = round(SECONDS_PER_KNOT_POINT * FRAMES_PER_SECOND)
    num_fingers = geometry.num_fingers
    for k, z in enumerate(trajectory.knot_points):
        time = k * frames_per_knot_point / FRAMES_PER_SECOND
        X_WB = _pose(z)
        meshcat.SetTransform(f"{name}/box", X_WB, time)
        positions = z[12 : 12 + 3 * num_fingers].reshape(num_fingers, 3)
        for j, x in enumerate(positions):
            meshcat.SetTransform(f"{name}/finger_{j}", RigidTransform(X_WB @ x), time)
        end_time = ((k + 1) * frames_per_knot_point - 1) / FRAMES_PER_SECOND
        is_last = k == len(trajectory.knot_points) - 1
        s = _segment_index(case, k, len(trajectory.knot_points))
        object_state = ObjectState.from_name(case["object_states"][s])
        finger_states = [FingerState.from_name(name) for name in case["finger_states"][s]]
        arrows = _force_arrows_in_box_frame(geometry, z, X_WB.rotation().matrix(), object_state, finger_states)
        for path, start_B, force_B in arrows:
            if is_last:
                force_B = np.zeros(3)
            _set_arrow(meshcat, f"{name}/box/forces/{path}", start_B, force_B, time)
            if not is_last:
                _set_arrow(meshcat, f"{name}/box/forces/{path}", start_B, force_B, end_time)
        active = {} if is_last else _active_pyramids_in_box_frame(geometry, object_state, finger_states, z)
        paths = (
            [f"finger_{j}" for j in range(num_fingers)]
            + [f"corner_{c}" for c in range(len(geometry.corners))]
            + [f"edge_{e}" for e in range(NUM_CROSSING_POINTS)]
        )
        for path in paths:
            pose = active.get(path)
            for t in (time,) if is_last else (time, end_time):
                meshcat.SetProperty(f"{name}/box/pyramids/{path}", "visible", pose is not None, t)
                if pose is not None:
                    meshcat.SetTransform(f"{name}/box/pyramids/{path}", pose, t)


def _active_pyramids_in_box_frame(
    geometry: SceneGeometry,
    object_state: ObjectState,
    finger_states: list[FingerState],
    z: npt.NDArray[np.float64],
) -> dict[str, RigidTransform]:
    """Returns the pose in the box frame of the friction pyramid of every contact that is active in
    object_state and finger_states, keyed by the pyramid's path below pyramids/, with the pose of
    the box and the crossing points taken from the knot point values z. The pose of a pyramid maps
    +z to its normal and x and y to its two tangents.
    """
    R_WB = _pose(z).rotation()
    table_contacts = [(f"corner_{c}", geometry.corners[c]) for c in _corners_on_table(geometry, object_state)]
    table_contacts += [
        (f"edge_{e}", point) for e, (point, _) in enumerate(_crossing_points_and_forces(geometry, object_state, z))
    ]
    poses = {path: RigidTransform(R_WB.inverse(), point) for path, point in table_contacts}
    positions = z[12 : 12 + 3 * geometry.num_fingers].reshape(geometry.num_fingers, 3)
    for j, (state, x) in enumerate(zip(finger_states, positions)):
        if not state.is_contact:
            continue
        normal = _face_normal(state.face_idx)
        tangents = [np.eye(3)[a] for a in range(3) if a != state.face_idx // 2]
        # The columns are the two tangents and −nᵢ, with the second tangent's sign chosen so that
        # the matrix is a rotation.
        rotation = np.column_stack([tangents[0], tangents[1], -normal])
        rotation[:, 1] *= np.sign(np.linalg.det(rotation))
        poses[f"finger_{j}"] = RigidTransform(RotationMatrix(rotation), x - geometry.finger_radius * normal)
    return poses


# TODO: Share _corners_on_faces, _corners_on_table and _overhang_crossing_edges with
# SpatialManipulationProblem.corners_on_faces, corners_on_table and overhang_crossing_edges of
# spatial_manipulation, which need a whole problem instead of the box's half extents.
def _corners_on_faces(geometry: SceneGeometry, faces: tuple[int, ...]) -> list[int]:
    """Returns the indices of the corners that lie on every face in faces. Corner c lies on face i
    when nᵢᵀc = h_a, for the face's outward normal nᵢ and its axis a = i // 2."""
    return [
        c
        for c, corner in enumerate(geometry.corners)
        if all(np.isclose(_face_normal(i) @ corner, geometry.half_extents[i // 2]) for i in faces)
    ]


def _corners_on_table(geometry: SceneGeometry, state: ObjectState) -> list[int]:
    """Returns the corners on the table in the state: those on every face of state.faces, none when
    lifted, and without the two corners beyond the table's edge when overhanging."""
    if not state.faces:
        return []
    beyond = [] if state.overhang_face is None else _corners_on_faces(geometry, (*state.faces, state.overhang_face))
    return [c for c in _corners_on_faces(geometry, state.faces) if c not in beyond]


def _overhang_crossing_edges(geometry: SceneGeometry, state: ObjectState) -> list[tuple[int, int]]:
    """Returns, for a box flat on face i and overhanging with face j, the two edges of face i that
    cross the table's edge, each as (corner on the table, corner beyond the edge), and no edge
    otherwise. These are the edges of face i with the two faces whose normals are on the axis of
    neither i nor j."""
    if state.overhang_face is None:
        return []
    (i,), j = state.faces, state.overhang_face
    # j ^ 1 is the face opposite j, as faces 2a and 2a + 1 have opposite normals on axis a.
    third_axis = 3 - i // 2 - j // 2
    return [
        (_corners_on_faces(geometry, (i, k, j ^ 1))[0], _corners_on_faces(geometry, (i, k, j))[0])
        for k in (2 * third_axis, 2 * third_axis + 1)
    ]


def _crossing_points_and_forces(
    geometry: SceneGeometry, state: ObjectState, z: npt.NDArray[np.float64]
) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Returns, for each crossing edge e of an overhang, the crossing point u_e = c + s_e (c′ − c)
    and its force γ_e, both in the box frame, where c is the edge's corner on the table and c′ its
    corner beyond the edge. Returns nothing when the box does not overhang."""
    edges = _overhang_crossing_edges(geometry, state)
    if not edges:
        return []
    start = 12 + 6 * geometry.num_fingers + 3 * len(geometry.corners)
    # The edge values are (s₀, s₁, λ_e₀, λ_e₁, γ_e₀, γ_e₁), with s_e a number and λ_e and γ_e vectors
    # in R³.
    fractions = z[start : start + NUM_CROSSING_POINTS]
    gamma_start = start + 4 * NUM_CROSSING_POINTS
    forces_in_B = z[gamma_start : gamma_start + 3 * NUM_CROSSING_POINTS].reshape(NUM_CROSSING_POINTS, 3)
    corners = geometry.corners
    return [
        (corners[near] + s_e * (corners[far] - corners[near]), gamma_e)
        for (near, far), s_e, gamma_e in zip(edges, fractions, forces_in_B)
    ]


def _segment_index(case: dict, k: int, num_knot_points: int) -> int:
    """Returns the segment of knot point k. The trajectory has as many segments as
    case["object_states"] and they share their boundary knot points, so knot point k with
    k < K − 1, for K knot points, is in segment k // m, with m = (K − 1) / (number of segments)."""
    num_segments = len(case["object_states"])
    return min(k // ((num_knot_points - 1) // num_segments), num_segments - 1)


def _face_normal(i: int) -> npt.NDArray[np.float64]:
    """Returns the outward normal of face i of the box: ±e_(i // 2), with + for even i."""
    return (1.0 - 2.0 * (i % 2)) * np.eye(3)[i // 2]


def _force_arrows_in_box_frame(
    geometry: SceneGeometry,
    z: npt.NDArray[np.float64],
    R: npt.NDArray[np.float64],
    object_state: ObjectState,
    finger_states: list[FingerState],
) -> list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Returns (path, start, force) of every force arrow of knot point z, in the box frame.

    A finger in contact with face i, as its state in finger_states says, has its arrow start at the
    contact point x − r nᵢ, for its center x and radius r, with the force f, which is in the box
    frame. A free finger's arrow starts at x, and its force is zero. A corner c's arrow starts at c
    and has Rᵀλ, for the table force λ in the world frame. A crossing point u_e of an overhang has
    its force γ_e, which is in the box frame. Without an overhang, both crossing arrows have zero
    force.
    """
    num_fingers = geometry.num_fingers
    positions = z[12 : 12 + 3 * num_fingers].reshape(num_fingers, 3)
    forces = z[12 + 3 * num_fingers : 12 + 6 * num_fingers].reshape(num_fingers, 3)
    num_corners = len(geometry.corners)
    table_forces = z[12 + 6 * num_fingers : 12 + 6 * num_fingers + 3 * num_corners].reshape(num_corners, 3)
    finger_arrows = [
        (f"finger_{j}", _finger_contact_point(geometry, x, state), f)
        for j, (x, f, state) in enumerate(zip(positions, forces, finger_states))
    ]
    corner_arrows = [
        (f"corner_{c}", corner, R.T @ force)
        for c, (corner, force) in enumerate(zip(geometry.corners, table_forces))
    ]
    crossings = _crossing_points_and_forces(geometry, object_state, z)
    if not crossings:
        crossings = [(np.zeros(3), np.zeros(3))] * NUM_CROSSING_POINTS
    edge_arrows = [(f"edge_{e}", point, force) for e, (point, force) in enumerate(crossings)]
    return finger_arrows + corner_arrows + edge_arrows


def _finger_contact_point(
    geometry: SceneGeometry, x: npt.NDArray[np.float64], state: FingerState
) -> npt.NDArray[np.float64]:
    """Returns x − r nᵢ for a finger in contact with face i, and x for a free finger."""
    return x - geometry.finger_radius * _face_normal(state.face_idx) if state.is_contact else x


def _set_arrow(
    meshcat: Meshcat, path: str, start: npt.NDArray[np.float64], force: npt.NDArray[np.float64], time: float
) -> None:
    """Shows a force as an arrow of length L from start along the force, or hides it if the force
    is zero.

    The arrow's frame has its origin at start and its z axis along the force. In it, the shaft runs
    from 0 to (1 − h) L along z, for the head fraction h, and the head from (1 − h) L to its apex at
    L. Only the z axes of the shaft and the head are scaled.
    """
    length = np.linalg.norm(force) * FORCE_ARROW_LENGTH_PER_NEWTON
    is_visible = bool(np.linalg.norm(force) > FORCE_DRAWING_TOLERANCE)
    meshcat.SetProperty(path, "visible", is_visible, time)
    if not is_visible:
        return
    direction = force / np.linalg.norm(force)
    meshcat.SetTransform(path, RigidTransform(RotationMatrix.MakeFromOneVector(direction, 2), start), time)
    shaft_length = (1.0 - ARROW_HEAD_FRACTION) * length
    meshcat.SetTransform(f"{path}/shaft", RigidTransform([0.0, 0.0, 0.5 * shaft_length]), time)
    meshcat.SetProperty(f"{path}/shaft", "scale", [1.0, 1.0, shaft_length], time)
    # The head's apex is at L and it opens back along −z.
    meshcat.SetTransform(f"{path}/head", RigidTransform(RollPitchYaw(np.pi, 0.0, 0.0), [0.0, 0.0, length]), time)
    meshcat.SetProperty(f"{path}/head", "scale", [1.0, 1.0, ARROW_HEAD_FRACTION * length], time)


def _make_page(cases: list[dict]) -> str:
    """Returns a page with one row per case: its name, description and numbers, and the relaxed
    and the rounded Meshcat views side by side."""
    rows = "\n".join(_page_row(case) for case in cases)
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Spatial manipulation cases</title>
<style>
  body {{ font-family: sans-serif; margin: 16px; background: #fff; color: #222; }}
  h2 {{ font-size: 16px; margin: 24px 0 4px; }}
  p {{ margin: 2px 0; font-size: 13px; }}
  .views {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 6px; }}
  .views div {{ font-size: 12px; color: #555; }}
  iframe {{ width: 100%; height: {IFRAME_HEIGHT_PX}px; border: 1px solid #ccc; }}
</style>
</head>
<body>
<h1 style="font-size: 20px">Cube on a table in 3D: relaxed and rounded solutions per case</h1>
{rows}
</body>
</html>
"""


def _page_row(case: dict) -> str:
    lower, upper = case["relaxation"]["cost"], case["rounding"]["cost"]
    gap = f"{100 * (upper - lower) / upper:.2f} %" if case["rounding"]["success"] else "n/a (SNOPT failed)"
    name = case["name"]
    return f"""<h2>{name}</h2>
<p>{case["description"]}</p>
<p>L = {lower:.4f}, U = {upper:.4f}, gap (U &minus; L)/U = {gap}, Mosek time =
{case["relaxation"]["mosek_reported_solve_time"]:.2f} s</p>
<div class="views">
  <div>relaxed (first moments)<iframe src="meshcat_{name}_relaxed.html"></iframe></div>
  <div>rounded (SNOPT)<iframe src="meshcat_{name}_rounded.html"></iframe></div>
</div>"""


def _pose(z: npt.NDArray[np.float64]) -> RigidTransform:
    """Returns the pose (p, R) of z, with R replaced by the nearest rotation matrix."""
    R = nearest_rotation(np.asarray(z[3:12]).reshape(3, 3))
    return RigidTransform(RotationMatrix(R), np.asarray(z[:3]))


if __name__ == "__main__":
    main()
