"""Flat side-view drawings of a Scene of vertical_plane_scene, in the colors of the Blender renders.

The view is the x-z plane, orthographic, with no axes or text. The object and the fingers are
filled shapes with a darker outline over a soft drop shadow, the table is a filled band below
z = 0 that ends at the table's edge, and the wall is a filled band at x ≥ x_w. Each finger's path
is a thin translucent line in the finger's color. A force is an arrow from its contact point along
the force, in the color of the body that applies it: a finger, the table or the wall. Behind the
forces, each active contact's friction cone is a translucent wedge of fixed length at the contact
point, around the contact normal, with half-angle atan(μ).
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle, FancyArrow, Polygon, Rectangle, Wedge

from planning_through_contact.visualize.vertical_plane_scene import Force, Frame, FrictionCone, Scene


@dataclass(frozen=True)
class FlatStyle:
    """Colors (sRGB in [0, 1]), sizes in metres, and the image size of the flat drawings."""

    object_color: tuple[float, float, float] = (0.56, 0.69, 0.89)
    finger_colors: tuple[tuple[float, float, float], ...] = (
        (0.91, 0.53, 0.49),
        (0.55, 0.78, 0.62),
        (0.72, 0.63, 0.87),
    )
    table_color: tuple[float, float, float] = (0.82, 0.71, 0.58)
    wall_color: tuple[float, float, float] = (0.86, 0.86, 0.86)
    # Outlines and force arrows use the fill color times this factor.
    outline_darkening: float = 0.72
    outline_width_pt: float = 1.6
    table_thickness: float = 0.03
    # Distance in x by which the table reaches past the farthest object or finger position.
    table_margin: float = 0.08
    shadow_offset: tuple[float, float] = (0.004, -0.004)
    shadow_alpha: float = 0.12
    path_alpha: float = 0.5
    path_width_pt: float = 1.5
    force_arrow_length_per_newton: float = 0.1
    force_arrow_width: float = 0.0025
    force_arrow_head_length: float = 0.012
    # Forces below this norm in newtons are not drawn.
    smallest_drawn_force: float = 1e-3
    # Friction cones are drawn with the forces when this is True.
    show_friction_cones: bool = True
    friction_cone_color: tuple[float, float, float] = (0.98, 0.84, 0.42)
    friction_cone_alpha: float = 0.45
    friction_cone_length: float = 0.06
    num_ghost_copies: int = 3
    ghost_alpha: float = 0.25
    image_size_px: tuple[int, int] = (1280, 720)
    dpi: int = 100


def save_flat_video(scene: Scene, path: Path, style: FlatStyle, show_forces: bool) -> None:
    """Saves an MP4 at the Scene's frame rate, with each finger's path drawn up to the current time."""
    fig, ax = _make_axes(scene, style)
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

    def draw(k: int) -> None:
        _clear_moving_artists(ax)
        _draw_finger_paths(ax, scene, style, k)
        _draw_bodies(ax, scene, scene.frames[k], style, alpha=1.0)
        if show_forces:
            _draw_forces(ax, scene.frames[k], style)

    animation = FuncAnimation(fig, draw, frames=len(scene.frames))
    animation.save(path, writer=FFMpegWriter(fps=scene.frames_per_second, bitrate=4000), dpi=style.dpi)
    plt.close(fig)


def save_flat_still(scene: Scene, path: Path, style: FlatStyle) -> None:
    """Saves a PNG of the last frame with the full finger paths and faint copies of the object and
    fingers at num_ghost_copies evenly spaced knot points, from the first knot point on."""
    fig, ax = _make_axes(scene, style)
    _draw_finger_paths(ax, scene, style, len(scene.frames) - 1)
    for k in _ghost_frames(scene, style.num_ghost_copies):
        _draw_bodies(ax, scene, scene.frames[k], style, alpha=style.ghost_alpha)
    _draw_bodies(ax, scene, scene.frames[-1], style, alpha=1.0)
    fig.savefig(path, dpi=2 * style.dpi, facecolor="white")
    plt.close(fig)


# Artists with this group id are redrawn at every frame of a video.
_MOVING = "moving"


def _make_axes(scene: Scene, style: FlatStyle) -> tuple[plt.Figure, plt.Axes]:
    """Returns a white figure with the table and the wall drawn and limits that hold the motion."""
    width_px, height_px = style.image_size_px
    fig = plt.figure(figsize=(width_px / style.dpi, height_px / style.dpi), facecolor="white")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_aspect("equal")
    x_min, x_max, z_min, z_max = _motion_extent(scene)
    table_x_min = x_min - style.table_margin
    table_x_max = scene.table_edge_x if scene.table_edge_x is not None else x_max + style.table_margin
    if scene.wall_x is not None:
        x_max = max(x_max, scene.wall_x + 0.03)
    # Limits of the motion, the table band and a margin, widened to the image's aspect ratio.
    left, right = min(x_min, table_x_min) - 0.03, max(x_max, table_x_max) + 0.03
    bottom, top = min(-style.table_thickness, z_min) - 0.03, z_max + 0.04
    aspect = width_px / height_px
    if (right - left) / (top - bottom) < aspect:
        half = aspect * (top - bottom) / 2
        center = (left + right) / 2
        left, right = center - half, center + half
    else:
        half = (right - left) / aspect / 2
        center = (bottom + top) / 2
        bottom, top = center - half, center + half
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.add_patch(
        Rectangle(
            (table_x_min, -style.table_thickness),
            table_x_max - table_x_min,
            style.table_thickness,
            facecolor=style.table_color,
            edgecolor=_darker(style.table_color, style),
            lw=style.outline_width_pt,
        )
    )
    if scene.wall_x is not None:
        ax.add_patch(
            Rectangle(
                (scene.wall_x, -style.table_thickness),
                right - scene.wall_x + 0.1,
                top - bottom + 0.1,
                facecolor=style.wall_color,
                edgecolor=_darker(style.wall_color, style),
                lw=style.outline_width_pt,
            )
        )
    return fig, ax


def _draw_bodies(ax: plt.Axes, scene: Scene, frame: Frame, style: FlatStyle, alpha: float) -> None:
    """Draws the object and the fingers at the frame, each over its drop shadow."""
    outline = _object_outline(scene, frame)
    shadow = np.array(style.shadow_offset)
    _add(ax, Polygon(outline + shadow, facecolor="black", edgecolor="none", alpha=style.shadow_alpha * alpha))
    _add(
        ax,
        Polygon(
            outline,
            facecolor=style.object_color,
            edgecolor=_darker(style.object_color, style),
            lw=style.outline_width_pt,
            alpha=alpha,
            joinstyle="round",
        ),
    )
    for j, center in enumerate(frame.finger_positions):
        color = style.finger_colors[j]
        _add(ax, Circle(np.array(center) + shadow, scene.finger_radius, facecolor="black", edgecolor="none", alpha=style.shadow_alpha * alpha))
        _add(
            ax,
            Circle(
                center,
                scene.finger_radius,
                facecolor=color,
                edgecolor=_darker(color, style),
                lw=style.outline_width_pt,
                alpha=alpha,
            ),
        )


def _draw_finger_paths(ax: plt.Axes, scene: Scene, style: FlatStyle, last_frame: int) -> None:
    for j in range(len(scene.frames[0].finger_positions)):
        path = np.array([frame.finger_positions[j] for frame in scene.frames[: last_frame + 1]])
        (line,) = ax.plot(
            path[:, 0],
            path[:, 1],
            color=style.finger_colors[j],
            alpha=style.path_alpha,
            lw=style.path_width_pt,
            solid_capstyle="round",
        )
        line.set_gid(_MOVING)


def _draw_forces(ax: plt.Axes, frame: Frame, style: FlatStyle) -> None:
    """Draws every force of the frame in the color of the body that applies it, over the friction
    cones of the frame when style.show_friction_cones is True."""
    if style.show_friction_cones:
        _draw_friction_cones(ax, frame.friction_cones, style)
    colored = [
        *zip(frame.finger_forces, style.finger_colors),
        *[(force, style.table_color) for force in (*frame.table_forces, frame.edge_force)],
        *[(force, style.wall_color) for force in frame.wall_forces],
    ]
    for force, color in colored:
        _draw_force(ax, force, _darker(color, style), style)


def _draw_friction_cones(ax: plt.Axes, cones: list[FrictionCone], style: FlatStyle) -> None:
    for cone in cones:
        normal_angle = np.degrees(np.arctan2(cone.normal[1], cone.normal[0]))
        half_angle = np.degrees(np.arctan(cone.friction_coeff))
        _add(
            ax,
            Wedge(
                cone.point,
                style.friction_cone_length,
                normal_angle - half_angle,
                normal_angle + half_angle,
                facecolor=style.friction_cone_color,
                edgecolor=_darker(style.friction_cone_color, style),
                lw=0.8,
                alpha=style.friction_cone_alpha,
                zorder=4,
            ),
        )


def _draw_force(ax: plt.Axes, force: Force, color: tuple[float, float, float], style: FlatStyle) -> None:
    norm = float(np.linalg.norm(force.vector))
    if norm <= style.smallest_drawn_force:
        return
    arrow = np.array(force.vector) * style.force_arrow_length_per_newton
    # An arrow shorter than twice the head's length is drawn with its head scaled down.
    head_scale = min(1.0, float(np.linalg.norm(arrow)) / (2 * style.force_arrow_head_length))
    _add(
        ax,
        FancyArrow(
            force.point[0],
            force.point[1],
            arrow[0],
            arrow[1],
            width=style.force_arrow_width * head_scale,
            head_width=3 * style.force_arrow_width * head_scale,
            head_length=style.force_arrow_head_length * head_scale,
            length_includes_head=True,
            color=color,
            zorder=5,
        ),
    )


def _add(ax: plt.Axes, patch: plt.Artist) -> None:
    patch.set_gid(_MOVING)
    ax.add_artist(patch)


def _clear_moving_artists(ax: plt.Axes) -> None:
    for artist in [*ax.patches, *ax.lines, *ax.artists]:
        if artist.get_gid() == _MOVING:
            artist.remove()


def _object_outline(scene: Scene, frame: Frame) -> npt.NDArray[np.float64]:
    x, z, theta = frame.object_pose
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return np.array([x, z]) + np.array(scene.object_vertices) @ R.T


def _motion_extent(scene: Scene) -> tuple[float, float, float, float]:
    """Returns the smallest and largest x and z of the object and the fingers over all frames."""
    corners = np.vstack([_object_outline(scene, frame) for frame in scene.frames])
    fingers = np.array([x for frame in scene.frames for x in frame.finger_positions])
    r = scene.finger_radius
    return (
        float(min(corners[:, 0].min(), fingers[:, 0].min() - r)),
        float(max(corners[:, 0].max(), fingers[:, 0].max() + r)),
        float(min(corners[:, 1].min(), fingers[:, 1].min() - r)),
        float(max(corners[:, 1].max(), fingers[:, 1].max() + r)),
    )


def _ghost_frames(scene: Scene, count: int) -> list[int]:
    """Returns the frames of count knot points, evenly spaced, from the first knot point to before
    the last one."""
    # TODO: the Blender render picks its ghost frames with the same rule in its own copy of this
    # function, since Blender's Python does not import this package.
    num_knots = len(scene.knot_point_times)
    indices = sorted({round(i * (num_knots - 1) / count) for i in range(count)})
    return [round(scene.knot_point_times[i] * scene.frames_per_second) for i in indices]


def _darker(color: tuple[float, float, float], style: FlatStyle) -> tuple[float, float, float]:
    return tuple(style.outline_darkening * c for c in color)
