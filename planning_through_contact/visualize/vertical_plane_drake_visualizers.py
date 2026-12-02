"""Drake visualizations of a Scene of vertical_plane_scene: a Meshcat recording and a planar video.

The plane of the Scene is the x-z plane of Drake's world, with z up. The object is its polygon
extruded into a slab of depth OBJECT_DEPTH along y, the table is a box with its top at z = 0 that
ends at the table's edge, the wall is a box covering x ≥ x_w, and each finger is a sphere. A pose
(x, z, θ) of the Scene is the transform with translation (x, 0, z) and the rotation by −θ about y,
which turns the x-z plane by θ counterclockwise as seen from −y.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FFMpegWriter
from pydrake.geometry import (
    Box,
    Convex,
    Cylinder,
    FramePoseVector,
    GeometryFrame,
    GeometryInstance,
    IllustrationProperties,
    Meshcat,
    MeshcatCone,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    Rgba,
    SceneGraph,
    Shape,
    Sphere,
)
from pydrake.math import RigidTransform, RollPitchYaw, RotationMatrix
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder, LeafSystem
from pydrake.systems.planar_scenegraph_visualizer import ConnectPlanarSceneGraphVisualizer
from pydrake.common.value import AbstractValue

from planning_through_contact.visualize.vertical_plane_scene import Force, Frame, Scene

OBJECT_DEPTH = 0.1
TABLE_THICKNESS = 0.03
TABLE_DEPTH = 0.3
# Distance in x by which the table and wall reach past the farthest object or finger position.
TABLE_MARGIN = 0.15
OBJECT_COLOR = Rgba(0.55, 0.68, 0.88, 1.0)
TABLE_COLOR = Rgba(0.85, 0.74, 0.58, 1.0)
WALL_COLOR = Rgba(0.8, 0.8, 0.8, 1.0)
FINGER_COLORS = [Rgba(0.91, 0.52, 0.48, 1.0), Rgba(0.56, 0.77, 0.6, 1.0), Rgba(0.7, 0.62, 0.86, 1.0)]
FORCE_COLOR = Rgba(0.25, 0.25, 0.25, 1.0)
# Length in metres of a force arrow for a force of 1 N.
FORCE_ARROW_LENGTH_PER_NEWTON = 0.05
FORCE_ARROW_SHAFT_RADIUS = 0.002
FORCE_ARROW_HEAD_LENGTH = 0.012
FORCE_ARROW_HEAD_RADIUS = 0.005
# Forces below this norm in newtons are not drawn.
SMALLEST_DRAWN_FORCE = 1e-3


def record_scene_in_meshcat(scene: Scene, html_path: Path) -> None:
    """Saves a static Meshcat HTML that plays the Scene, with the forces as arrows.

    The arrows lie in the plane y = −OBJECT_DEPTH/2 − 0.002, just in front of the object's front
    face, so that they are not hidden inside the object or the table.
    """
    meshcat = Meshcat()
    builder = DiagramBuilder()
    scene_graph = _add_scene_geometry(builder, scene)
    visualizer = MeshcatVisualizer.AddToBuilder(
        builder,
        scene_graph,
        meshcat,
        MeshcatVisualizerParams(publish_period=1.0 / scene.frames_per_second),
    )
    simulator = Simulator(builder.Build())
    visualizer.StartRecording(set_transforms_while_recording=False)
    simulator.AdvanceTo(scene.frames[-1].time)
    visualizer.StopRecording()
    _add_force_arrows(meshcat, visualizer.get_mutable_recording(), scene)
    meshcat.SetProperty("/Grid", "visible", False)
    meshcat.SetProperty("/Axes", "visible", False)
    center = _scene_center(scene)
    meshcat.SetCameraPose(center + np.array([0.3, -0.9, 0.35]), center)
    visualizer.PublishRecording()
    html_path.write_text(meshcat.StaticHtml())


def record_scene_with_planar_visualizer(scene: Scene, video_path: Path) -> None:
    """Saves an MP4 of the Scene drawn by Drake's planar scene graph visualizer, seen from −y.

    The planar visualizer draws only geometry, so the video shows no forces.
    """
    builder = DiagramBuilder()
    scene_graph = _add_scene_geometry(builder, scene)
    xlim, zlim = _planar_limits(scene)
    visualizer = ConnectPlanarSceneGraphVisualizer(
        builder,
        scene_graph,
        xlim=xlim,
        ylim=zlim,
        show=False,
    )
    visualizer.set_name("planar_visualizer")
    simulator = Simulator(builder.Build())
    visualizer.start_recording()
    simulator.AdvanceTo(scene.frames[-1].time)
    visualizer.stop_recording()
    animation = visualizer.get_recording_as_animation()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    animation.save(video_path, writer=FFMpegWriter(fps=scene.frames_per_second))
    plt.close(visualizer.fig)


class _ScenePoses(LeafSystem):
    """Outputs the poses of the object and finger frames at the Scene's frame nearest in time."""

    def __init__(self, scene: Scene, object_frame, finger_frames: list) -> None:
        super().__init__()
        self._scene = scene
        self._object_frame = object_frame
        self._finger_frames = finger_frames
        self.DeclareAbstractOutputPort(
            "poses", lambda: AbstractValue.Make(FramePoseVector()), self._calc_poses
        )

    def _calc_poses(self, context, output) -> None:
        frame = _frame_at(self._scene, context.get_time())
        poses = output.get_mutable_value()
        poses.clear()
        x, z, theta = frame.object_pose
        poses.set_value(self._object_frame, _pose_in_plane(x, z, theta))
        for frame_id, (fx, fz) in zip(self._finger_frames, frame.finger_positions):
            poses.set_value(frame_id, _pose_in_plane(fx, fz, 0.0))


def _add_scene_geometry(builder: DiagramBuilder, scene: Scene) -> SceneGraph:
    """Adds a SceneGraph with the Scene's geometry, with its frames posed by a _ScenePoses."""
    scene_graph = builder.AddSystem(SceneGraph())
    source = scene_graph.RegisterSource("plan")
    object_frame = scene_graph.RegisterFrame(source, GeometryFrame("object"))
    _register(scene_graph, source, object_frame, _make_object_slab(scene), "object", OBJECT_COLOR)
    finger_frames = [
        scene_graph.RegisterFrame(source, GeometryFrame(f"finger_{j}"))
        for j in range(len(scene.frames[0].finger_positions))
    ]
    for j, frame_id in enumerate(finger_frames):
        _register(scene_graph, source, frame_id, Sphere(scene.finger_radius), f"finger_{j}", FINGER_COLORS[j])
    x_min, x_max = _x_extent(scene)
    table_x_max = scene.table_edge_x if scene.table_edge_x is not None else x_max + TABLE_MARGIN
    table_x_min = x_min - TABLE_MARGIN
    table_pose = RigidTransform([(table_x_min + table_x_max) / 2, 0.0, -TABLE_THICKNESS / 2])
    table = Box(table_x_max - table_x_min, TABLE_DEPTH, TABLE_THICKNESS)
    _register(scene_graph, source, None, table, "table", TABLE_COLOR, table_pose)
    if scene.wall_x is not None:
        height = 0.4
        wall_pose = RigidTransform([scene.wall_x + 0.025, 0.0, height / 2])
        _register(scene_graph, source, None, Box(0.05, TABLE_DEPTH, height), "wall", WALL_COLOR, wall_pose)
    poses = builder.AddSystem(_ScenePoses(scene, object_frame, finger_frames))
    builder.Connect(poses.get_output_port(), scene_graph.get_source_pose_port(source))
    return scene_graph


def _register(
    scene_graph: SceneGraph,
    source,
    frame_id,
    shape: Shape,
    name: str,
    color: Rgba,
    pose: RigidTransform = RigidTransform(),
) -> None:
    """Registers the shape with an illustration color, on frame_id or anchored when it is None."""
    instance = GeometryInstance(pose, shape, name)
    properties = IllustrationProperties()
    properties.AddProperty("phong", "diffuse", color)
    instance.set_illustration_properties(properties)
    if frame_id is None:
        scene_graph.RegisterAnchoredGeometry(source, instance)
    else:
        scene_graph.RegisterGeometry(source, frame_id, instance)


def _make_object_slab(scene: Scene) -> Convex:
    """Returns the object's polygon in the x-z plane extruded to y ∈ [−OBJECT_DEPTH/2, OBJECT_DEPTH/2]."""
    vertices = np.array(scene.object_vertices)
    points = np.vstack(
        [
            np.column_stack([vertices[:, 0], np.full(len(vertices), y), vertices[:, 1]])
            for y in (-OBJECT_DEPTH / 2, OBJECT_DEPTH / 2)
        ]
    )
    return Convex(points.T, "object")


def _add_force_arrows(meshcat: Meshcat, animation, scene: Scene) -> None:
    """Adds one arrow per force of the Scene to the recording, keyframed at every frame.

    Arrow i sits at /forces/i with its z axis along the force. Its shaft is a unit cylinder at
    /forces/i/shaft/scaled, scaled in z to the shaft's length, and its head a cone at
    /forces/i/head with the apex at the arrow's tip.
    """
    num_forces = len(_forces(scene.frames[0]))
    for i in range(num_forces):
        meshcat.SetObject(f"/forces/{i}/shaft/scaled", Cylinder(FORCE_ARROW_SHAFT_RADIUS, 1.0), FORCE_COLOR)
        meshcat.SetObject(
            f"/forces/{i}/head",
            MeshcatCone(FORCE_ARROW_HEAD_LENGTH, FORCE_ARROW_HEAD_RADIUS, FORCE_ARROW_HEAD_RADIUS),
            FORCE_COLOR,
        )
    y_front = -OBJECT_DEPTH / 2 - 0.002
    for frame in scene.frames:
        k = animation.frame(frame.time)
        for i, force in enumerate(_forces(frame)):
            path = f"/forces/{i}"
            norm = float(np.linalg.norm(force.vector))
            is_drawn = norm > SMALLEST_DRAWN_FORCE
            animation.SetProperty(k, path, "visible", is_drawn)
            if not is_drawn:
                continue
            length = norm * FORCE_ARROW_LENGTH_PER_NEWTON
            shaft_length = max(length - FORCE_ARROW_HEAD_LENGTH, 1e-4)
            direction = np.array([force.vector[0], 0.0, force.vector[1]]) / norm
            animation.SetTransform(
                k,
                path,
                RigidTransform(
                    _rotation_from_z_to(direction), [force.point[0], y_front, force.point[1]]
                ),
            )
            # Drake's Cylinder is centered at its origin and its axis is z.
            animation.SetTransform(k, f"{path}/shaft", RigidTransform([0.0, 0.0, shaft_length / 2]))
            animation.SetProperty(k, f"{path}/shaft/scaled", "scale", [1.0, 1.0, shaft_length])
            # MeshcatCone has its apex at the origin and opens along +z, so it is flipped about x.
            animation.SetTransform(
                k, f"{path}/head", RigidTransform(RollPitchYaw(np.pi, 0.0, 0.0), [0.0, 0.0, length])
            )


def _forces(frame: Frame) -> list[Force]:
    return [*frame.finger_forces, *frame.table_forces, frame.edge_force, *frame.wall_forces]


def _rotation_from_z_to(direction: npt.NDArray[np.float64]) -> RotationMatrix:
    """Returns a rotation that takes the z axis to the unit vector direction."""
    return RotationMatrix.MakeFromOneVector(direction, 2)


def _pose_in_plane(x: float, z: float, theta: float) -> RigidTransform:
    return RigidTransform(RotationMatrix.MakeYRotation(-theta), [x, 0.0, z])


def _frame_at(scene: Scene, time: float) -> Frame:
    index = int(round(time * scene.frames_per_second))
    return scene.frames[min(index, len(scene.frames) - 1)]


def _x_extent(scene: Scene) -> tuple[float, float]:
    """Returns the smallest and largest x of the object's corners and the fingers over all frames."""
    reach = float(np.max(np.linalg.norm(np.array(scene.object_vertices), axis=1)))
    xs = [f.object_pose[0] for f in scene.frames]
    finger_xs = [x for f in scene.frames for x, _ in f.finger_positions]
    return min(min(xs) - reach, min(finger_xs)), max(max(xs) + reach, max(finger_xs))


def _scene_center(scene: Scene) -> npt.NDArray[np.float64]:
    x_min, x_max = _x_extent(scene)
    return np.array([(x_min + x_max) / 2, 0.0, 0.08])


def _planar_limits(scene: Scene) -> tuple[tuple[float, float], tuple[float, float]]:
    x_min, x_max = _x_extent(scene)
    width = x_max - x_min + 0.1
    center = (x_min + x_max) / 2
    return (center - width / 2, center + width / 2), (-0.06, -0.06 + 0.75 * width)
