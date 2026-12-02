"""Animates each case of a run of solve_cases.py in Meshcat, as standalone HTML files and one page.

The rounded (SNOPT) trajectory is drawn solid and the relaxed one (first moments) translucent, with
the target pose in red, the fingers in orange, and the finger and table forces as black arrows. Each
trajectory's box, fingers and forces are in one group, "rounded" or "relaxed", so that Meshcat's
controls show or hide them together. The relaxed forces are the first moments of the force
variables, drawn as they are. The relaxed rotations are drawn as their nearest rotation matrix.

The force at knot point k acts over the time step from t_k to t_{k+1}. Each force arrow is a child
of its box, so it moves with the box. Its contact point and its vector are fixed in the box frame
from t_k until one frame before t_{k+1}. There it switches to the values of the next knot point, or
is hidden. A table force is given in the world frame at knot point k. Its arrow is drawn as the same
vector in the box frame over the whole time step.

Everything is read from the run's run.json. Next to it, per case, this writes meshcat_<case>.html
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
from pydrake.geometry import Box, Cylinder, Meshcat, Rgba, Sphere
from pydrake.math import RigidTransform, RotationMatrix

from planning_through_contact.planning.spatial.spatial_manipulation import nearest_rotation

SECONDS_PER_KNOT_POINT = 0.6
FRAMES_PER_SECOND = 30
# Length in metres of a force arrow for a force of 1 N.
FORCE_ARROW_LENGTH_PER_NEWTON = 0.15
FORCE_ARROW_RADIUS = 0.002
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
IFRAME_HEIGHT_PX = 420


class SceneGeometry(NamedTuple):
    """The box's half extents, its corners in the box frame in the order of the table forces, the
    number of fingers and the finger radius."""

    half_extents: npt.NDArray[np.float64]
    corners: npt.NDArray[np.float64]
    num_fingers: int
    finger_radius: float


class Trajectory(NamedTuple):
    """The group name, the colors of the box, fingers and forces, and the knot points of one
    solution. Each knot point is (p, R, x₀, …, f₀, …, λ₀, …, λ₇), with R flattened row by row, the
    finger positions x and forces f in the box frame, and one table force λ per corner in the
    world frame, 0 when the corner is not on the table."""

    name: str
    box_color: Rgba
    finger_color: Rgba
    force_color: Rgba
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
    )
    for case in run["cases"]:
        relaxed = Trajectory(
            "relaxed",
            BLUE_TRANSLUCENT,
            ORANGE_TRANSLUCENT,
            BLACK_TRANSLUCENT,
            [np.array(z) for z in case["relaxation"]["knot_points"]],
        )
        rounded = Trajectory("rounded", BLUE, ORANGE, BLACK, [np.array(z) for z in case["rounding"]["knot_points"]])
        for suffix, trajectories in (("", [rounded, relaxed]), ("_relaxed", [relaxed]), ("_rounded", [rounded])):
            path = run_dir / f"meshcat_{case['name']}{suffix}.html"
            path.write_text(_make_html(geometry, case, trajectories))
            print(f"Wrote {path}")
    page_path = run_dir / "cases.html"
    page_path.write_text(_make_page(run["cases"]))
    print(f"Wrote {page_path}")


def _make_html(geometry: SceneGeometry, case: dict, trajectories: list[Trajectory]) -> str:
    """Returns the standalone HTML of the animation of the trajectories of one case of run.json."""
    meshcat = Meshcat()
    _add_scene(meshcat, geometry, case, trajectories)
    meshcat.StartRecording(FRAMES_PER_SECOND, set_visualizations_while_recording=False)
    for trajectory in trajectories:
        _record_trajectory(meshcat, geometry, trajectory)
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
    meshcat.SetObject("table", Box(2 * TABLE_HALF_WIDTH, 2 * TABLE_HALF_WIDTH, 0.01), GREY)
    meshcat.SetTransform("table", RigidTransform([0.0, 0.0, -0.005]))
    meshcat.SetObject("target", Box(*size), RED_TRANSLUCENT)
    meshcat.SetTransform("target", _pose(target_pose))
    for trajectory in trajectories:
        name = trajectory.name
        meshcat.SetObject(f"{name}/box", Box(*size), trajectory.box_color)
        for j in range(geometry.num_fingers):
            meshcat.SetObject(f"{name}/finger_{j}", Sphere(geometry.finger_radius), trajectory.finger_color)
            meshcat.SetObject(
                f"{name}/box/forces/finger_{j}", Cylinder(FORCE_ARROW_RADIUS, 1.0), trajectory.force_color
            )
        for c in range(len(geometry.corners)):
            meshcat.SetObject(
                f"{name}/box/forces/corner_{c}", Cylinder(FORCE_ARROW_RADIUS, 1.0), trajectory.force_color
            )


def _record_trajectory(meshcat: Meshcat, geometry: SceneGeometry, trajectory: Trajectory) -> None:
    """Records the box and fingers at every knot point, and each force arrow as a step.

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
        for path, start_B, force_B in _force_arrows_in_box_frame(geometry, z, X_WB.rotation().matrix()):
            if is_last:
                force_B = np.zeros(3)
            _set_arrow(meshcat, f"{name}/box/forces/{path}", start_B, force_B, time)
            if not is_last:
                _set_arrow(meshcat, f"{name}/box/forces/{path}", start_B, force_B, end_time)


def _force_arrows_in_box_frame(
    geometry: SceneGeometry, z: npt.NDArray[np.float64], R: npt.NDArray[np.float64]
) -> list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Returns (path, start, force) of every force arrow of knot point z, in the box frame.

    A finger's arrow starts at the finger's surface, a distance r, the finger radius, back along
    the force from its center x, and has the force f, which is in the box frame. A corner c's arrow
    starts at c and has Rᵀλ, for the table force λ in the world frame.
    """
    num_fingers = geometry.num_fingers
    positions = z[12 : 12 + 3 * num_fingers].reshape(num_fingers, 3)
    forces = z[12 + 3 * num_fingers : 12 + 6 * num_fingers].reshape(num_fingers, 3)
    table_forces = z[12 + 6 * num_fingers :].reshape(-1, 3)
    finger_arrows = [
        (f"finger_{j}", x - geometry.finger_radius * f / max(np.linalg.norm(f), 1e-12), f)
        for j, (x, f) in enumerate(zip(positions, forces))
    ]
    corner_arrows = [
        (f"corner_{c}", corner, R.T @ force)
        for c, (corner, force) in enumerate(zip(geometry.corners, table_forces))
    ]
    return finger_arrows + corner_arrows


def _set_arrow(
    meshcat: Meshcat, path: str, start: npt.NDArray[np.float64], force: npt.NDArray[np.float64], time: float
) -> None:
    """Shows a force as a cylinder from start along the force, or hides it if the force is zero."""
    length = np.linalg.norm(force) * FORCE_ARROW_LENGTH_PER_NEWTON
    is_visible = bool(np.linalg.norm(force) > FORCE_DRAWING_TOLERANCE)
    meshcat.SetProperty(path, "visible", is_visible, time)
    if not is_visible:
        return
    direction = force / np.linalg.norm(force)
    rotation = RotationMatrix.MakeFromOneVector(direction, 2)
    meshcat.SetTransform(path, RigidTransform(rotation, start + 0.5 * length * direction), time)
    meshcat.SetProperty(path, "scale", [1.0, 1.0, length], time)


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
