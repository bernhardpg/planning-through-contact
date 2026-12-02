"""Renders a scene file of vertical_plane_scene or spatial_manipulation_scene with Blender: a
video of the plan and a still.

Run headless, from the repo root:
    /Applications/Blender.app/Contents/MacOS/Blender -b -P \
        scripts/vertical_plane_manipulation/render_scene_in_blender.py -- \
        <scene.json> <output folder> [--still-only] [--frames START END] [--settings JSON]

--settings takes a JSON object of RenderSettings fields that replace the defaults, such as
'{"camera_azimuth_deg": -28}'.

Blender's frame is the world frame W, with z up, as in Drake. Each finger is a sphere, the table a
wooden top on four legs, and the floor a shadow catcher. The render is composited onto white, so
the floor shows only the shadows.

A scene of vertical_plane_scene lies in Blender's x-z plane. The object is its polygon extruded
along y into a slab with rounded edges, and every force an arrow in the plane just in front of the
object's front face, from its contact point along the force.

A scene of spatial_manipulation_scene has a box with rounded edges. A finger force is an arrow
from its contact point on the box, x − r n for the finger center x, radius r and normal n of the
finger's face, along the force. The table forces act at corners and edges under the box. With
show_table_forces they are drawn as arrows from the contact point along the force. Both point
into the box, so they show where the box is translucent.

The video shows each finger's path up to the current time as a thin translucent tube. The still
shows the final frame, the full paths, and translucent copies of the object and fingers at
evenly spaced knot points. The output folder gets still.png, video.mp4 and scene.blend.

Every setting of the look is in RenderSettings.
"""

import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector


@dataclass(frozen=True)
class RenderSettings:
    """The look of the render. Colors are sRGB in [0, 1], lengths in metres."""

    object_color: tuple[float, float, float] = (0.56, 0.69, 0.89)
    finger_colors: tuple[tuple[float, float, float], ...] = (
        (0.91, 0.53, 0.49),
        (0.55, 0.78, 0.62),
        (0.72, 0.63, 0.87),
    )
    table_color: tuple[float, float, float] = (0.82, 0.71, 0.58)
    leg_color: tuple[float, float, float] = (0.93, 0.93, 0.93)
    wall_color: tuple[float, float, float] = (0.88, 0.88, 0.88)
    force_color: tuple[float, float, float] = (0.22, 0.22, 0.24)
    roughness: float = 0.65
    object_depth: float = 0.1
    object_bevel_width: float = 0.004
    table_thickness: float = 0.025
    # Depth in y of the table under a scene in the x-z plane.
    table_depth: float = 0.3
    # Distance in x, and in y for a box, by which the table reaches past the farthest object or
    # finger position.
    table_margin: float = 0.12
    table_height: float = 0.22
    leg_width: float = 0.02
    wall_height: float = 0.35
    wall_thickness: float = 0.04
    path_tube_radius: float = 0.0025
    path_alpha: float = 0.45
    force_arrow_length_per_newton: float = 0.1
    force_arrow_shaft_radius: float = 0.0022
    force_arrow_head_length: float = 0.014
    force_arrow_head_radius: float = 0.0055
    # Forces below this norm in newtons are not drawn.
    smallest_drawn_force: float = 1e-3
    num_ghost_copies: int = 3
    ghost_alpha: float = 0.3
    show_forces_in_still: bool = False
    # Whether a spatial scene draws its table forces. A planar scene always draws them.
    show_table_forces: bool = False
    # Whether a spatial scene draws the outline, on the table, of the box's bottom face in the
    # target pose. The target pose is scene.json's target_pose, or else the target_pose of the
    # single case in the run.json next to scene.json.
    show_goal_footprint: bool = False
    goal_footprint_color: tuple[float, float, float] = (0.42, 0.58, 0.45)
    goal_footprint_line_width: float = 0.003
    # Distance from the box's face to the inside of the outline.
    goal_footprint_gap: float = 0.002
    # Camera position about the scene's center: azimuth from −y towards +x, elevation above the
    # table, and distance as a multiple of the scene's width, its largest extent in x or y.
    camera_azimuth_deg: float = 28.0
    camera_elevation_deg: float = 24.0
    camera_distance_over_scene_width: float = 2.8
    camera_lens_mm: float = 50.0
    # How far below the center of the motion the camera aims, as a multiple of the table's height.
    camera_target_drop_over_table_height: float = 0.3
    # Total change of the camera's azimuth over the video, swept with a cosine ease in and out
    # from camera_azimuth_deg. The still uses the fixed camera at camera_azimuth_deg.
    camera_azimuth_sweep_deg: float = 0.0
    # The video fades the object from opaque to object_fade_alpha, starting at the fraction
    # object_fade_start_fraction of the video and lasting object_fade_duration_s seconds. The
    # still shows the object opaque. An alpha of 1 means no fade. If object_fade_back_start_fraction
    # is set, the object fades back to opaque from that fraction of the video over the same
    # duration.
    object_fade_alpha: float = 1.0
    object_fade_start_fraction: float = 0.5
    object_fade_duration_s: float = 1.0
    object_fade_back_start_fraction: float | None = None
    key_light_energy: float = 45.0
    key_light_size: float = 1.5
    key_light_azimuth_deg: float = -35.0
    key_light_elevation_deg: float = 60.0
    ambient_strength: float = 0.55
    video_resolution: tuple[int, int] = (1280, 720)
    still_resolution: tuple[int, int] = (2400, 1350)
    video_samples: int = 48
    still_samples: int = 256


SETTINGS = RenderSettings()


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    scene_path, output_dir = Path(argv[0]), Path(argv[1])
    still_only = "--still-only" in argv
    frame_range = None
    if "--frames" in argv:
        i = argv.index("--frames")
        frame_range = (int(argv[i + 1]), int(argv[i + 2]))
    settings = SETTINGS
    if "--settings" in argv:
        settings = replace(settings, **json.loads(argv[argv.index("--settings") + 1]))
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = json.loads(scene_path.read_text())

    _clear_blend_file()
    _setup_render(settings)
    center, width = _scene_center_and_width(settings, scene)
    # Aim below the motion, so that the table's legs are in the picture.
    center.z -= settings.camera_target_drop_over_table_height * settings.table_height
    _add_world_and_lights(settings, center)
    camera = _add_camera(settings, center, width)
    _add_floor_table_and_wall(settings, scene)
    object_material = _make_material("object", settings.object_color, settings.roughness)
    finger_materials = [
        _make_material(f"finger_{j}", color, settings.roughness)
        for j, color in enumerate(settings.finger_colors[: _num_fingers(scene)])
    ]
    body = (
        _add_box_object(settings, scene, "object", object_material)
        if _is_spatial(scene)
        else _add_object_slab(settings, scene, "object", object_material)
    )
    fingers = [
        _add_sphere(f"finger_{j}", scene["finger_radius"], material)
        for j, material in enumerate(finger_materials)
    ]
    _keyframe_bodies(scene, body, fingers)
    paths = [
        _add_finger_path(settings, scene, j, settings.finger_colors[j]) for j in range(len(fingers))
    ]
    arrows = _add_force_arrows(settings, scene)
    if settings.show_goal_footprint and _is_spatial(scene):
        _add_goal_footprint(settings, scene, _target_pose(scene, scene_path))
    bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "scene.blend"))

    if not still_only:
        _keyframe_camera_orbit(settings, scene, camera, center, width)
        _keyframe_object_fade(settings, scene, object_material)
        _render_video(settings, scene, output_dir, paths, frame_range)
        camera.animation_data_clear()
        _place_camera(camera, center, width, settings.camera_azimuth_deg, settings)
        object_material.node_tree.animation_data_clear()
        object_material.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 1.0
    _render_still(settings, scene, output_dir, body, fingers, paths, arrows)


def _clear_blend_file() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    preferences = bpy.context.preferences
    # Linear keys, since the scene already has one pose per frame.
    preferences.edit.keyframe_new_interpolation_type = "LINEAR"


def _setup_render(settings: RenderSettings) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cycles_preferences = bpy.context.preferences.addons["cycles"].preferences
    cycles_preferences.compute_device_type = "METAL"
    cycles_preferences.get_devices()
    for device in cycles_preferences.devices:
        device.use = device.type == "METAL"
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = True
    scene.cycles.use_adaptive_sampling = True
    # Keeps the scene on the GPU between the frames of an animation.
    scene.render.use_persistent_data = True
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    _composite_onto_white(scene)


def _composite_onto_white(scene: bpy.types.Scene) -> None:
    """Sets the compositor to put the transparent render over a white background."""
    tree = bpy.data.node_groups.new("composite_onto_white", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    render_layers = tree.nodes.new("CompositorNodeRLayers")
    alpha_over = tree.nodes.new("CompositorNodeAlphaOver")
    alpha_over.inputs["Background"].default_value = (1.0, 1.0, 1.0, 1.0)
    output = tree.nodes.new("NodeGroupOutput")
    tree.links.new(render_layers.outputs["Image"], alpha_over.inputs["Foreground"])
    tree.links.new(alpha_over.outputs["Image"], output.inputs["Image"])
    scene.compositing_node_group = tree


def _add_world_and_lights(settings: RenderSettings, center: Vector) -> None:
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = settings.ambient_strength

    light = bpy.data.lights.new("key_light", type="AREA")
    light.energy = settings.key_light_energy
    light.size = settings.key_light_size
    light_object = bpy.data.objects.new("key_light", light)
    bpy.context.scene.collection.objects.link(light_object)
    light_object.location = center + 2.0 * _direction(
        settings.key_light_azimuth_deg, settings.key_light_elevation_deg
    )
    _point_at(light_object, center)


def _add_camera(settings: RenderSettings, center: Vector, width: float) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = settings.camera_lens_mm
    camera_data.clip_start = 0.01
    camera = bpy.data.objects.new("camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    _place_camera(camera, center, width, settings.camera_azimuth_deg, settings)
    bpy.context.scene.camera = camera
    return camera


def _place_camera(
    camera: bpy.types.Object,
    center: Vector,
    width: float,
    azimuth_deg: float,
    settings: RenderSettings,
) -> None:
    distance = settings.camera_distance_over_scene_width * width
    camera.location = center + distance * _direction(azimuth_deg, settings.camera_elevation_deg)
    _point_at(camera, center)


def _keyframe_camera_orbit(
    settings: RenderSettings, scene: dict, camera: bpy.types.Object, center: Vector, width: float
) -> None:
    """Keys the camera at every frame on a sweep of its azimuth by camera_azimuth_sweep_deg."""
    if settings.camera_azimuth_sweep_deg == 0.0:
        return
    num_frames = len(scene["frames"])
    for k in range(num_frames):
        t = k / (num_frames - 1)
        eased = (1 - math.cos(math.pi * t)) / 2
        azimuth = settings.camera_azimuth_deg + settings.camera_azimuth_sweep_deg * eased
        _place_camera(camera, center, width, azimuth, settings)
        camera.keyframe_insert("location", frame=k)
        camera.keyframe_insert("rotation_euler", frame=k)


def _keyframe_object_fade(
    settings: RenderSettings, scene: dict, material: bpy.types.Material
) -> None:
    """Keys the alpha of the object's material from 1 to object_fade_alpha, and back to 1 if
    object_fade_back_start_fraction is set."""
    if settings.object_fade_alpha == 1.0:
        return
    num_frames = len(scene["frames"])
    duration = max(1, round(settings.object_fade_duration_s * scene["frames_per_second"]))
    start = round(settings.object_fade_start_fraction * (num_frames - 1))
    keys = [(start, 1.0), (start + duration, settings.object_fade_alpha)]
    if settings.object_fade_back_start_fraction is not None:
        back_start = round(settings.object_fade_back_start_fraction * (num_frames - 1))
        keys += [(back_start, settings.object_fade_alpha), (back_start + duration, 1.0)]
    alpha = material.node_tree.nodes["Principled BSDF"].inputs["Alpha"]
    for frame, value in keys:
        alpha.default_value = value
        alpha.keyframe_insert("default_value", frame=frame)


def _direction(azimuth_deg: float, elevation_deg: float) -> Vector:
    """Returns the unit vector at the azimuth from −y towards +x and the elevation above z = 0."""
    azimuth, elevation = math.radians(azimuth_deg), math.radians(elevation_deg)
    return Vector(
        (
            math.sin(azimuth) * math.cos(elevation),
            -math.cos(azimuth) * math.cos(elevation),
            math.sin(elevation),
        )
    )


def _point_at(blender_object: bpy.types.Object, target: Vector) -> None:
    direction = target - blender_object.location
    blender_object.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _add_floor_table_and_wall(settings: RenderSettings, scene: dict) -> None:
    table_x_min, table_x_max, table_y_min, table_y_max = _table_extent(settings, scene)
    t = settings.table_thickness
    table_top = _add_box(
        "table_top",
        ((table_x_min + table_x_max) / 2, (table_y_min + table_y_max) / 2, -t / 2),
        (table_x_max - table_x_min, table_y_max - table_y_min, t),
        _make_material("table", settings.table_color, settings.roughness),
    )
    _add_bevel(table_top, 0.003)
    leg_material = _make_material("legs", settings.leg_color, settings.roughness)
    leg_height = settings.table_height - t
    inset = 2 * settings.leg_width
    for i, x in enumerate((table_x_min + inset, table_x_max - inset)):
        for k, y in enumerate((table_y_min + inset, table_y_max - inset)):
            _add_box(
                f"leg_{i}_{k}",
                (x, y, -t - leg_height / 2),
                (settings.leg_width, settings.leg_width, leg_height),
                leg_material,
            )
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, -settings.table_height))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor.is_shadow_catcher = True
    if scene.get("wall_x") is not None:
        wall = _add_box(
            "wall",
            (scene["wall_x"] + settings.wall_thickness / 2, 0.0, (settings.wall_height - t) / 2),
            (settings.wall_thickness, settings.table_depth, settings.wall_height + t),
            _make_material("wall", settings.wall_color, settings.roughness),
        )
        _add_bevel(wall, 0.003)


def _table_extent(settings: RenderSettings, scene: dict) -> tuple[float, float, float, float]:
    """Returns the table's x and y ranges (x_min, x_max, y_min, y_max).

    The table reaches past the motion by the table margin. A table with an edge ends at the edge,
    and a table under a scene in the x-z plane has the table depth in y.
    """
    x_min, x_max, y_min, y_max = _xy_extent(scene)
    margin = settings.table_margin
    if _is_spatial(scene):
        return x_min - margin, x_max + margin, y_min - margin, y_max + margin
    edge_x = scene["table_edge_x"]
    table_x_max = edge_x if edge_x is not None else x_max + margin
    return x_min - margin, table_x_max, -settings.table_depth / 2, settings.table_depth / 2


def _add_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    material: bpy.types.Material,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    box = bpy.context.active_object
    box.name = name
    box.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    box.data.materials.append(material)
    return box


def _add_bevel(blender_object: bpy.types.Object, width: float) -> None:
    bevel = blender_object.modifiers.new("bevel", "BEVEL")
    bevel.width = width
    bevel.segments = 4
    bevel.harden_normals = True
    for polygon in blender_object.data.polygons:
        polygon.use_smooth = True


def _make_material(
    name: str, srgb: tuple[float, float, float], roughness: float, alpha: float = 1.0
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*_srgb_to_linear(srgb), 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    bsdf.inputs["Alpha"].default_value = alpha
    return material


def _make_front_face_material(
    name: str, srgb: tuple[float, float, float], roughness: float, alpha: float
) -> bpy.types.Material:
    """Returns a translucent material that is fully transparent on back faces, so that a
    translucent copy shows only its outside and not its far faces through it."""
    material = _make_material(name, srgb, roughness, alpha)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    output = nodes["Material Output"]
    bsdf = nodes["Principled BSDF"]
    geometry = nodes.new("ShaderNodeNewGeometry")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(geometry.outputs["Backfacing"], mix.inputs["Fac"])
    links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    links.new(transparent.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])
    return material


def _srgb_to_linear(srgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb)


def _add_object_slab(
    settings: RenderSettings, scene: dict, name: str, material: bpy.types.Material
) -> bpy.types.Object:
    """Returns the object's polygon in the x-z plane extruded to y ∈ [−d/2, d/2], with d the depth."""
    mesh = bpy.data.meshes.new(name)
    vertices = scene["object_vertices"]
    half_depth = settings.object_depth / 2
    b = bmesh.new()
    front = [b.verts.new((x, -half_depth, z)) for x, z in vertices]
    back = [b.verts.new((x, half_depth, z)) for x, z in vertices]
    b.faces.new(list(reversed(front)))
    b.faces.new(back)
    n = len(vertices)
    for i in range(n):
        j = (i + 1) % n
        b.faces.new([front[i], front[j], back[j], back[i]])
    bmesh.ops.recalc_face_normals(b, faces=b.faces)
    b.to_mesh(mesh)
    b.free()
    slab = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(slab)
    mesh.materials.append(material)
    _add_bevel(slab, settings.object_bevel_width)
    return slab


def _add_box_object(
    settings: RenderSettings, scene: dict, name: str, material: bpy.types.Material
) -> bpy.types.Object:
    """Returns the box of a spatial scene, centered at the origin, with rounded edges."""
    box = _add_box(name, (0.0, 0.0, 0.0), tuple(2 * h for h in scene["half_extents"]), material)
    _add_bevel(box, settings.object_bevel_width)
    return box


def _add_sphere(name: str, radius: float, material: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=48, ring_count=24)
    sphere = bpy.context.active_object
    sphere.name = name
    for polygon in sphere.data.polygons:
        polygon.use_smooth = True
    sphere.data.materials.append(material)
    return sphere


def _keyframe_bodies(scene: dict, body: bpy.types.Object, fingers: list[bpy.types.Object]) -> None:
    """Keys the object's pose and the finger centers at every frame."""
    body.rotation_mode = "QUATERNION"
    for k, frame in enumerate(scene["frames"]):
        body.location, body.rotation_quaternion = _object_pose(scene, frame)
        body.keyframe_insert("location", frame=k)
        body.keyframe_insert("rotation_quaternion", frame=k)
        for finger, center in zip(fingers, _finger_centers(scene, frame)):
            finger.location = center
            finger.keyframe_insert("location", frame=k)
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = len(scene["frames"]) - 1
    bpy.context.scene.render.fps = int(scene["frames_per_second"])


def _add_finger_path(
    settings: RenderSettings, scene: dict, j: int, color: tuple[float, float, float]
) -> bpy.types.Object:
    """Returns a tube along finger j's center over all frames, translucent in the finger's color.

    The tube's end is mapped to the points of the curve, so bevel_factor_end = k/(N − 1) shows the
    path up to frame k of N.
    """
    curve = bpy.data.curves.new(f"finger_{j}_path", type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = settings.path_tube_radius
    curve.bevel_resolution = 4
    curve.use_fill_caps = True
    curve.bevel_factor_mapping_end = "RESOLUTION"
    spline = curve.splines.new("POLY")
    points = [_finger_centers(scene, frame)[j] for frame in scene["frames"]]
    spline.points.add(len(points) - 1)
    for point, center in zip(spline.points, points):
        point.co = (*center, 1.0)
    path = bpy.data.objects.new(f"finger_{j}_path", curve)
    bpy.context.scene.collection.objects.link(path)
    curve.materials.append(_make_material(f"finger_{j}_path", color, 0.4, settings.path_alpha))
    return path


def _add_force_arrows(settings: RenderSettings, scene: dict) -> list[bpy.types.Object]:
    """Returns one keyed arrow per force of the scene, scaled to 0 in frames where it is not drawn.

    Each arrow is an empty at the arrow's start, turned so that its z axis is the force's
    direction, with a shaft of unit length scaled in z and a cone head moved to the shaft's end.
    """
    material = _make_material("force", settings.force_color, 0.5)
    arrows = []
    for i in range(len(_force_arrows(settings, scene, scene["frames"][0]))):
        arrow = bpy.data.objects.new(f"force_{i}", None)
        bpy.context.scene.collection.objects.link(arrow)
        shaft = _add_unit_shaft(f"force_{i}_shaft", settings.force_arrow_shaft_radius, material)
        head = _add_head(f"force_{i}_head", settings, material)
        shaft.parent = arrow
        head.parent = arrow
        arrow.rotation_mode = "QUATERNION"
        for k, frame in enumerate(scene["frames"]):
            start, vector = _force_arrows(settings, scene, frame)[i]
            norm = vector.length
            is_drawn = norm > settings.smallest_drawn_force
            length = norm * settings.force_arrow_length_per_newton
            # An arrow shorter than twice the head's length is drawn as the full arrow scaled down.
            head_scale = min(1.0, length / (2 * settings.force_arrow_head_length))
            shaft_length = max(length - head_scale * settings.force_arrow_head_length, 1e-4)
            arrow.location = start
            arrow.rotation_quaternion = vector.to_track_quat("Z", "Y") if is_drawn else Quaternion()
            arrow.scale = (1.0, 1.0, 1.0) if is_drawn else (0.0, 0.0, 0.0)
            shaft.scale = (head_scale, head_scale, shaft_length)
            head.location = (0.0, 0.0, shaft_length)
            head.scale = (head_scale, head_scale, head_scale)
            keyed = [
                (arrow, "location"),
                (arrow, "rotation_quaternion"),
                (arrow, "scale"),
                (shaft, "scale"),
                (head, "location"),
                (head, "scale"),
            ]
            for blender_object, path in keyed:
                blender_object.keyframe_insert(path, frame=k)
        arrows.append(arrow)
    return arrows


def _add_unit_shaft(name: str, radius: float, material: bpy.types.Material) -> bpy.types.Object:
    """Returns a cylinder from z = 0 to z = 1."""
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=1.0, vertices=24, location=(0.0, 0.0, 0.0))
    shaft = bpy.context.active_object
    shaft.name = name
    shaft.data.transform(_translation(0.0, 0.0, 0.5))
    for polygon in shaft.data.polygons:
        polygon.use_smooth = True
    shaft.data.materials.append(material)
    return shaft


def _add_head(name: str, settings: RenderSettings, material: bpy.types.Material) -> bpy.types.Object:
    """Returns a cone with its base at z = 0 and its apex at z = head length."""
    length = settings.force_arrow_head_length
    bpy.ops.mesh.primitive_cone_add(
        radius1=settings.force_arrow_head_radius, radius2=0.0, depth=length, vertices=24
    )
    head = bpy.context.active_object
    head.name = name
    head.data.transform(_translation(0.0, 0.0, length / 2))
    head.data.materials.append(material)
    return head


def _translation(x: float, y: float, z: float) -> Matrix:
    return Matrix.Translation((x, y, z))


def _render_video(
    settings: RenderSettings,
    scene: dict,
    output_dir: Path,
    paths: list[bpy.types.Object],
    frame_range: tuple[int, int] | None,
) -> None:
    """Renders video.mp4 with the paths growing to the current frame, and prints the time per frame."""
    num_frames = len(scene["frames"])
    for path in paths:
        for k in (0, num_frames - 1):
            path.data.bevel_factor_end = k / (num_frames - 1)
            path.data.keyframe_insert("bevel_factor_end", frame=k)
    blender_scene = bpy.context.scene
    blender_scene.render.resolution_x, blender_scene.render.resolution_y = settings.video_resolution
    blender_scene.cycles.samples = settings.video_samples
    if frame_range is not None:
        blender_scene.frame_start, blender_scene.frame_end = frame_range
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    blender_scene.render.filepath = f"{frames_dir}/"
    start = time.time()
    bpy.ops.render.render(animation=True)
    num_rendered = blender_scene.frame_end - blender_scene.frame_start + 1
    print(f"Rendered {num_rendered} frames in {time.time() - start:.1f} s, "
          f"{(time.time() - start) / num_rendered:.2f} s per frame")
    _encode_video(frames_dir, output_dir / "video.mp4", scene["frames_per_second"])


def _encode_video(frames_dir: Path, video_path: Path, frames_per_second: float) -> None:
    """Encodes the PNG frames into an H.264 MP4 with Blender's FFmpeg output."""
    blender_scene = bpy.context.scene
    sequencer = blender_scene.sequence_editor_create()
    files = sorted(frames_dir.glob("*.png"))
    strip = sequencer.strips.new_image("frames", str(files[0]), channel=1, frame_start=1)
    for f in files[1:]:
        strip.elements.append(f.name)
    blender_scene.frame_start, blender_scene.frame_end = 1, len(files)
    blender_scene.render.use_sequencer = True
    blender_scene.render.use_compositing = False
    settings = blender_scene.render.image_settings
    settings.media_type = "VIDEO"
    blender_scene.render.ffmpeg.format = "MPEG4"
    blender_scene.render.ffmpeg.codec = "H264"
    blender_scene.render.ffmpeg.constant_rate_factor = "HIGH"
    blender_scene.render.filepath = str(video_path)
    bpy.ops.render.render(animation=True)
    sequencer.strips.remove(strip)
    blender_scene.render.use_sequencer = False
    blender_scene.render.use_compositing = True
    settings.media_type = "IMAGE"
    settings.file_format = "PNG"


def _render_still(
    settings: RenderSettings,
    scene: dict,
    output_dir: Path,
    body: bpy.types.Object,
    fingers: list[bpy.types.Object],
    paths: list[bpy.types.Object],
    arrows: list[bpy.types.Object],
) -> None:
    """Renders still.png at the last frame with the full paths and ghosted copies at knot points."""
    blender_scene = bpy.context.scene
    last = len(scene["frames"]) - 1
    blender_scene.frame_set(last)
    for path in paths:
        path.data.animation_data_clear()
        path.data.bevel_factor_end = 1.0
    for arrow in arrows:
        arrow.hide_render = not settings.show_forces_in_still
        for child in arrow.children:
            child.hide_render = not settings.show_forces_in_still
    for k in _ghost_frames(settings, scene):
        _add_ghost_copy(settings, scene, k, body, fingers)
    blender_scene.render.resolution_x, blender_scene.render.resolution_y = settings.still_resolution
    blender_scene.cycles.samples = settings.still_samples
    blender_scene.render.filepath = str(output_dir / "still.png")
    start = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"Rendered the still in {time.time() - start:.1f} s")


def _ghost_frames(settings: RenderSettings, scene: dict) -> list[int]:
    """Returns the frames of num_ghost_copies knot points, evenly spaced, from the first knot point
    to the one before the last."""
    knot_times = scene["knot_point_times"]
    num_knots = len(knot_times)
    count = settings.num_ghost_copies
    indices = sorted({round(i * (num_knots - 1) / count) for i in range(count)})
    return [round(knot_times[i] * scene["frames_per_second"]) for i in indices]


def _add_ghost_copy(
    settings: RenderSettings,
    scene: dict,
    k: int,
    body: bpy.types.Object,
    fingers: list[bpy.types.Object],
) -> None:
    """Adds translucent copies of the object and fingers at frame k, without animation."""
    frame = scene["frames"][min(k, len(scene["frames"]) - 1)]
    ghost_body = _static_copy(body, f"object_ghost_{k}", _ghost_material(settings, settings.object_color))
    ghost_body.rotation_mode = "QUATERNION"
    ghost_body.location, ghost_body.rotation_quaternion = _object_pose(scene, frame)
    # Slightly smaller, so that its faces are not in the plane of the table or of the object's
    # faces.
    ghost_body.scale = (0.995, 0.995, 0.995) if _is_spatial(scene) else (0.995, 0.98, 0.995)
    ghost_body.visible_shadow = False
    for j, (finger, center) in enumerate(zip(fingers, _finger_centers(scene, frame))):
        ghost = _static_copy(finger, f"finger_{j}_ghost_{k}", _ghost_material(settings, settings.finger_colors[j]))
        ghost.location = center
        ghost.visible_shadow = False


def _static_copy(
    blender_object: bpy.types.Object, name: str, material: bpy.types.Material
) -> bpy.types.Object:
    copy = blender_object.copy()
    copy.data = blender_object.data.copy()
    copy.animation_data_clear()
    copy.name = name
    copy.data.materials.clear()
    copy.data.materials.append(material)
    bpy.context.scene.collection.objects.link(copy)
    return copy


def _ghost_material(settings: RenderSettings, color: tuple[float, float, float]) -> bpy.types.Material:
    return _make_front_face_material("ghost", color, settings.roughness, settings.ghost_alpha)


def _is_spatial(scene: dict) -> bool:
    """Returns whether the scene is of spatial_manipulation_scene, with a box in 3D."""
    return "half_extents" in scene


def _object_pose(scene: dict, frame: dict) -> tuple[Vector, Quaternion]:
    """Returns the object's position and orientation in Blender at a frame.

    A pose (x, z, θ) in the x-z plane is the position (x, 0, z) and the rotation by −θ about y,
    which turns the x-z plane by θ counterclockwise as seen from −y.
    """
    if _is_spatial(scene):
        R = Matrix([frame["object_rotation"][3 * i : 3 * i + 3] for i in range(3)])
        return Vector(frame["object_position"]), R.to_quaternion()
    x, z, theta = frame["object_pose"]
    return Vector((x, 0.0, z)), Quaternion((0.0, 1.0, 0.0), -theta)


def _target_pose(scene: dict, scene_path: Path) -> list[float]:
    """Returns the box's target pose, its position followed by its rotation matrix by rows."""
    if "target_pose" in scene:
        return scene["target_pose"]
    cases = json.loads((scene_path.parent / "run.json").read_text())["cases"]
    if len(cases) != 1:
        raise ValueError(f"run.json has {len(cases)} cases, so the target pose is ambiguous")
    return cases[0]["target_pose"]


def _add_goal_footprint(settings: RenderSettings, scene: dict, target_pose: list[float]) -> None:
    """Adds a flat outline on the table around the box's bottom face in the target pose."""
    position, rotation = _object_pose(
        scene, {"object_position": target_pose[:3], "object_rotation": target_pose[3:]}
    )
    R = rotation.to_matrix()
    h = scene["half_extents"]
    # The box axis and sign whose direction in the world points most downwards.
    k, sign = min(((k, sign) for k in range(3) for sign in (1, -1)), key=lambda ks: ks[1] * R[2][ks[0]])
    a, b = [i for i in range(3) if i != k]

    def ring(margin: float) -> list[Vector]:
        corners = []
        for s_a, s_b in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            local = Vector((0.0, 0.0, 0.0))
            local[k] = sign * h[k]
            local[a] = s_a * (h[a] + margin)
            local[b] = s_b * (h[b] + margin)
            corner = position + R @ local
            corners.append((corner.x, corner.y, 0.0005))
        return corners

    inner = ring(settings.goal_footprint_gap)
    outer = ring(settings.goal_footprint_gap + settings.goal_footprint_line_width)
    faces = [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)]
    mesh = bpy.data.meshes.new("goal_footprint")
    mesh.from_pydata(outer + inner, [], faces)
    footprint = bpy.data.objects.new("goal_footprint", mesh)
    bpy.context.scene.collection.objects.link(footprint)
    mesh.materials.append(_make_material("goal_footprint", settings.goal_footprint_color, 0.8))
    footprint.visible_shadow = False


def _finger_centers(scene: dict, frame: dict) -> list[Vector]:
    if _is_spatial(scene):
        return [Vector(center) for center in frame["finger_positions"]]
    return [Vector((x, 0.0, z)) for x, z in frame["finger_positions"]]


def _force_arrows(settings: RenderSettings, scene: dict, frame: dict) -> list[tuple[Vector, Vector]]:
    """Returns (start, force) in Blender of every force arrow of a frame, as in the module docstring."""
    if _is_spatial(scene):
        forces = frame["finger_forces"] + (frame["table_forces"] if settings.show_table_forces else [])
        return [(Vector(f["point"]), Vector(f["vector"])) for f in forces]
    y_front = -settings.object_depth / 2 - 0.003
    forces = [*frame["finger_forces"], *frame["table_forces"], frame["edge_force"], *frame["wall_forces"]]
    return [
        (Vector((f["point"][0], y_front, f["point"][1])), Vector((f["vector"][0], 0.0, f["vector"][1])))
        for f in forces
    ]


def _num_fingers(scene: dict) -> int:
    return len(scene["frames"][0]["finger_positions"])


def _xy_extent(scene: dict) -> tuple[float, float, float, float]:
    """Returns the smallest and largest x and y of the object and the fingers over all frames, as
    (x_min, x_max, y_min, y_max).

    The object of a spatial scene is its corners. The object of a scene in the x-z plane is the
    disc about its position with the radius of its farthest vertex, and its y range is 0.
    """
    frames = scene["frames"]
    fingers = [c for frame in frames for c in _finger_centers(scene, frame)]
    if _is_spatial(scene):
        corners = [
            location + rotation @ Vector(c)
            for location, rotation in (_object_pose(scene, frame) for frame in frames)
            for c in scene["corners"]
        ]
        xs, ys = [p.x for p in corners + fingers], [p.y for p in corners + fingers]
        return min(xs), max(xs), min(ys), max(ys)
    reach = max(math.hypot(x, z) for x, z in scene["object_vertices"])
    object_xs = [f["object_pose"][0] for f in frames]
    finger_xs = [c.x for c in fingers]
    return min(min(object_xs) - reach, min(finger_xs)), max(max(object_xs) + reach, max(finger_xs)), 0.0, 0.0


def _scene_center_and_width(settings: RenderSettings, scene: dict) -> tuple[Vector, float]:
    """Returns the center of the bounding box of the motion, the table's edge and the wall, and
    its width, the largest of its extents in x and y."""
    x_min, x_max, y_min, y_max = _xy_extent(scene)
    if not _is_spatial(scene):
        if scene["table_edge_x"] is not None:
            x_max = max(x_max, scene["table_edge_x"] + 0.03)
        if scene["wall_x"] is not None:
            x_max = max(x_max, scene["wall_x"] + settings.wall_thickness)
    zs = [_object_pose(scene, f)[0].z for f in scene["frames"]] + [
        c.z for f in scene["frames"] for c in _finger_centers(scene, f)
    ]
    center = Vector(((x_min + x_max) / 2, (y_min + y_max) / 2, (min(zs) + max(zs)) / 2 - 0.03))
    return center, max(x_max - x_min, y_max - y_min)


if __name__ == "__main__":
    main()
