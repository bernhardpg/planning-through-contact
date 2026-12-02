"""A video of a plan of plan_cases_with_graph next to its time-expanded graphs, with the plan moving
through the graphs.

The left panel is the flat side view of vertical_plane_flat_animation, with a timeline below it
that has one cell per segment. The right panel has one band per graph, the object's on top and then
each finger's, and one column per segment. Every state of every segment is drawn: as a small picture
when it is among the TOP_STATES_PER_SEGMENT states of largest flow of the segment or is the plan's
state, and as a faint dot otherwise. A picture shows the object on the table, flat, on a corner,
overhanging the table's edge or lifted, with an arrow when it slides, or for a finger, the object's
outline with a filled dot on the touched face, or an open dot beyond the face when free. Every edge
of the graph is a thin grey line. The relaxation's flow is a light band in the body's color of
width that grows with the flow, labeled when the flow is at least LABELED_FLOW.

Each graph has a dot, in the body's color, at the plan's current state. It stays in the node of the
current segment and moves along the plan's edge to the next node within HOP_HALF_WIDTH segments of
each segment boundary. The plan's path behind the dot is a bold line through outlined nodes, and
the other edges that leave a passed node fade. When the plan's state changes, the edge flashes, the
new node pops, a caption names the two states, and the body that changed gets a ring and the same
caption in the side view. The timeline marks with a tick in the body's color each boundary where a
body's state changes. At each boundary the timeline's cell and the playhead flash.

The graph panel scrolls: the playhead stays in the middle and the graph moves from right to left
as time advances, with WINDOW_HALF_WIDTH segments on each side. The column of segment s sits at the
middle of the segment's time interval.
"""

from typing import NamedTuple
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle, FancyArrow, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import blended_transform_factory

from planning_through_contact.planning.planar.multi_finger_pushing import polygon_face
from planning_through_contact.visualize.vertical_plane_flat_animation import (
    FlatStyle,
    draw_flat_frame,
    draw_table_and_wall,
    object_outline,
)
from planning_through_contact.visualize.vertical_plane_scene import Scene

TOP_STATES_PER_SEGMENT = 3
MIN_FLOW = 0.005
LABELED_FLOW = 0.05
WINDOW_HALF_WIDTH = 2.5
HOP_HALF_WIDTH = 0.25
ROW_HEIGHT = 0.4
DOT_GRID_COLUMNS = 8
DOT_GRID_STEP = 0.05
BAND_GAP = 0.4
HEADER_HEIGHT = 0.4
PIXELS_PER_SEGMENT = 170
MOTION_PANEL_WIDTH_PX = 860
TIMELINE_HEIGHT_PX = 46
FOOTER_HEIGHT_PX = 40
DPI = 100
GLYPH_SIZE = 0.3
NODE_HALF_WIDTH = 0.2
PIVOT_TILT = np.radians(25.0)
# Durations in seconds of a caption, of a node's pop and of a boundary's flash.
CAPTION_DURATION = 1.2
POP_DURATION = 0.4
FLASH_DURATION = 0.35
INK = "#3a3a3a"
MUTED = "#8a8a85"
GRAPH_EDGE_COLOR = "#cfcfca"
PLAYHEAD_COLOR = "#f2c14e"


class _Band(NamedTuple):
    """One graph's layout: the position of each (segment, state), the states drawn as pictures, the
    plan's state per segment, and the relaxation's flows."""

    name: str
    color: tuple[float, float, float]
    is_object: bool
    label_y: float
    positions: dict[tuple[int, str], tuple[float, float]]
    pictured: set[tuple[int, str]]
    plan: list[str]
    vertex_flows: dict[tuple[int, str], float]
    edge_flows: dict[tuple[int, str, str], float]


class _FlowLine(NamedTuple):
    """The drawn flow of one edge, with its label if it has one, and their opacities when not faded."""

    next_state: str
    line: plt.Line2D
    alpha: float
    label: plt.Text | None


def save_motion_and_graph_video(
    scene: Scene,
    case: dict,
    video_path: Path,
    still_path: Path,
    show_forces: bool,
    motion_note: str | None = None,
) -> None:
    """Saves the MP4 at the scene's frame rate and a PNG of the frame in the middle of the video.

    case is the run.json entry of plan_cases_with_graph whose flows the graph panel shows, and the
    plan is the sequence of states in case["segments"]. motion_note, if given, is written over the
    side view.
    """
    style = FlatStyle()
    vertices = np.array(case["problem"]["object_vertices"])
    num_segments = len(case["segments"])
    segment_duration = scene.knot_point_times[-1] / num_segments
    bands = _layout_bands(case, style)
    fig, ax_motion, ax_timeline, ax_graph = _make_figure(scene, case, bands, style)
    if motion_note is not None:
        ax_motion.text(0.5, 0.86, motion_note, transform=ax_motion.transAxes, ha="center", fontsize=13, color=INK)
    outgoing = {band.name: _draw_band(ax_graph, vertices, band) for band in bands}
    playhead = _draw_playhead_and_fades(ax_graph)
    cells = _draw_timeline(ax_timeline, bands, num_segments)
    for text in ax_graph.texts:
        text.set_clip_on(True)
    moving: list[plt.Artist] = []
    face_names, corner_names = _face_names(vertices), _corner_names(vertices)

    def draw(k: int) -> None:
        for artist in moving:
            artist.remove()
        moving.clear()
        draw_flat_frame(ax_motion, scene, k, style, show_forces)
        frame = scene.frames[k]
        tau = frame.time / segment_duration
        ax_graph.set_xlim(tau - WINDOW_HALF_WIDTH, tau + WINDOW_HALF_WIDTH)
        segment = min(int(tau), num_segments - 1)
        flash = max((_envelope((tau - b) * segment_duration, FLASH_DURATION) for b in range(1, num_segments)), default=0.0)
        playhead.set_alpha(0.2 + 0.45 * flash)
        for s, cell in enumerate(cells):
            is_flashing = s == segment and segment > 0
            cell.set_facecolor(PLAYHEAD_COLOR if s == segment else "white")
            cell.set_alpha(0.25 + (0.5 * flash if is_flashing else 0.0) if s == segment else 1.0)
        moving.append(ax_timeline.axvline(tau, color=INK, lw=1.5, zorder=5))
        label_color = INK if flash < 0.05 else "#b07d00"
        moving.append(ax_graph.text(0.5, 1.0 - 0.15 / (ax_graph.get_ylim()[1] - ax_graph.get_ylim()[0]), f"segment {segment + 1}", transform=ax_graph.transAxes, ha="center", va="top", fontsize=12, weight="bold", color=label_color, zorder=12))
        moving.append(ax_motion.text(0.02, 0.97, f"segment {segment + 1} of {num_segments}", transform=ax_motion.transAxes, va="top", fontsize=12, weight="bold", color=label_color))
        captions = []
        for j, band in enumerate(bands):
            moving.extend(_draw_plan_progress(ax_graph, band, outgoing[band.name], tau, segment_duration))
            moving.extend(
                _draw_mode_changes(ax_graph, ax_motion, scene, frame, band, j - 1, tau, segment_duration, face_names, corner_names, captions)
            )
        moving.extend(_draw_side_view_captions(ax_motion, captions))

    draw(len(scene.frames) // 2)
    fig.savefig(still_path, dpi=DPI, facecolor="white")
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    animation = FuncAnimation(fig, draw, frames=len(scene.frames))
    animation.save(video_path, writer=FFMpegWriter(fps=scene.frames_per_second, bitrate=6000), dpi=DPI)
    plt.close(fig)


def _layout_bands(case: dict, style: FlatStyle) -> list[_Band]:
    """Returns the bands from top to bottom. A band has one row per state that is pictured in some
    segment, in decreasing total flow, and the other states of each segment on a grid of dots below
    the rows."""
    num_segments = len(case["segments"])
    graph = case["graph"]
    specs = [("object", graph["object_flows"], [s["object_state"] for s in case["segments"]], style.object_color)] + [
        (f"finger {j}", flows, [s["fingers"][j]["state"] for s in case["segments"]], style.finger_colors[j])
        for j, flows in enumerate(graph["finger_flows"])
    ]
    bands = []
    top = -0.5 * ROW_HEIGHT
    for name, flows, plan, color in specs:
        vertex_flows = {(s, state): f for s, state, f in flows["vertex_flows"]}
        edge_flows = {(s, a, b): f for s, a, b, f in flows["edge_flows"]}
        pictured = set()
        for s in range(num_segments):
            ranked = sorted(((f, state) for (seg, state), f in vertex_flows.items() if seg == s and f >= MIN_FLOW), reverse=True)
            pictured |= {(s, state) for _, state in ranked[:TOP_STATES_PER_SEGMENT]} | {(s, plan[s])}
        total = {}
        for s, state in pictured:
            total[state] = total.get(state, 0.0) + vertex_flows.get((s, state), 0.0)
        rows = sorted(total, key=lambda state: -total[state])
        positions = {}
        num_grid_rows = 0
        grid_top = top - (len(rows) - 0.5) * ROW_HEIGHT - 0.06
        for s in range(num_segments):
            others = sorted(state for seg, state in vertex_flows if seg == s and state not in rows)
            for state in rows:
                if (s, state) in vertex_flows:
                    positions[(s, state)] = (s + 0.5, top - rows.index(state) * ROW_HEIGHT)
            for k, state in enumerate(others):
                column = k % DOT_GRID_COLUMNS - (DOT_GRID_COLUMNS - 1) / 2
                positions[(s, state)] = (s + 0.5 + column * DOT_GRID_STEP, grid_top - (k // DOT_GRID_COLUMNS) * DOT_GRID_STEP)
            num_grid_rows = max(num_grid_rows, -(-len(others) // DOT_GRID_COLUMNS))
        bands.append(_Band(name, color, name == "object", top + 0.38 * ROW_HEIGHT, positions, pictured, plan, vertex_flows, edge_flows))
        top -= len(rows) * ROW_HEIGHT + num_grid_rows * DOT_GRID_STEP + BAND_GAP
    return bands


def _make_figure(scene: Scene, case: dict, bands: list[_Band], style: FlatStyle):
    """Returns the figure, the side view's axes with the table and the wall, the timeline's axes and
    the graph panel's axes."""
    lowest = min(y for band in bands for _, y in band.positions.values())
    graph_height = HEADER_HEIGHT + 0.5 * ROW_HEIGHT - lowest + 0.25
    graph_width_px = _even(2 * WINDOW_HALF_WIDTH * PIXELS_PER_SEGMENT)
    graph_height_px = _even(graph_height * PIXELS_PER_SEGMENT)
    width_px = MOTION_PANEL_WIDTH_PX + graph_width_px
    height_px = graph_height_px + FOOTER_HEIGHT_PX
    fig = plt.figure(figsize=(width_px / DPI, height_px / DPI), facecolor="white")
    footer = FOOTER_HEIGHT_PX / height_px
    timeline = TIMELINE_HEIGHT_PX / height_px
    motion_width = MOTION_PANEL_WIDTH_PX / width_px
    ax_motion = fig.add_axes((0.0, footer + timeline, motion_width, 1.0 - footer - timeline))
    draw_table_and_wall(ax_motion, scene, style, MOTION_PANEL_WIDTH_PX / (graph_height_px - TIMELINE_HEIGHT_PX))
    ax_timeline = fig.add_axes((24 / width_px, footer + 0.15 * timeline, motion_width - 48 / width_px, 0.7 * timeline))
    ax_graph = fig.add_axes((motion_width, footer, graph_width_px / width_px, 1.0 - footer))
    ax_graph.set_axis_off()
    ax_graph.set_ylim(lowest - 0.25, HEADER_HEIGHT + 0.5 * ROW_HEIGHT)
    for s in range(len(case["segments"]) + 1):
        ax_graph.axvline(s, color="#ececE8", lw=0.8, ls=(0, (2, 3)), zorder=0)
    success = case["results"]["graph"]["rounding"]["success"]
    L, U = case["graph"]["cost"], case["results"]["graph"]["rounding"]["cost"]
    bounds = f"L = {L:.4g}, U = {U:.4g}" if success else f"L = {L:.4g}, SNOPT failed on every sequence"
    plan_text = "the rounded plan" if success else "the sequence of largest flow"
    fig.text(
        16 / width_px,
        0.45 * footer,
        f"grey: the graph's edges     colored bands: the relaxation's flow     dot, bold line and outlines: {plan_text}     {bounds}",
        fontsize=11, color=MUTED, va="center",
    )
    return fig, ax_motion, ax_timeline, ax_graph


def _draw_band(ax, vertices, band: _Band) -> dict[tuple[int, str], list[_FlowLine]]:
    """Draws the band's states, its edges, its flows with their labels and its name, and returns the
    drawn flows of the edges that leave each (segment, state)."""
    for (s, a, b), f in band.edge_flows.items():
        (xa, ya), (xb, yb) = band.positions[(s, a)], band.positions[(s + 1, b)]
        ax.plot([xa, xb], [ya, yb], color=GRAPH_EDGE_COLOR, lw=0.4, alpha=0.7, zorder=1)
    outgoing: dict[tuple[int, str], list[_FlowLine]] = {}
    labels: list[tuple[float, float]] = []
    for (s, a, b), f in sorted(band.edge_flows.items(), key=lambda item: -item[1]):
        if f < MIN_FLOW:
            continue
        start, end = np.array(band.positions[(s, a)]), np.array(band.positions[(s + 1, b)])
        alpha = 0.15 + 0.3 * f
        (line,) = ax.plot(*np.transpose([start, end]), color=band.color, lw=1.5 + 11 * f, alpha=alpha, solid_capstyle="round", zorder=2)
        label = _label_edge(ax, start, end, f, labels) if f >= LABELED_FLOW else None
        outgoing.setdefault((s, a), []).append(_FlowLine(b, line, alpha, label))
    for (s, state), (x, y) in band.positions.items():
        if (s, state) in band.pictured:
            glyph = _draw_object_glyph if band.is_object else _draw_finger_glyph
            glyph(ax, vertices, x, y, state, band.color, 0.9 if band.vertex_flows[(s, state)] >= MIN_FLOW else 0.45)
        else:
            ax.add_patch(Circle((x, y), 0.012, fc=MUTED, ec="none", alpha=0.45, zorder=3))
    ax.text(
        0.008, band.label_y, band.name, transform=blended_transform_factory(ax.transAxes, ax.transData),
        fontsize=12, weight="bold", color=INK, zorder=12,
    )
    return outgoing


def _draw_plan_progress(ax, band: _Band, outgoing, tau: float, segment_duration: float) -> list[plt.Artist]:
    """Draws the plan's path up to the dot, the outlines of the passed nodes and the dot, fades the
    other flows that leave each passed node, and returns the drawn artists."""
    artists = []
    num_segments = len(band.plan)
    dark = _darker(band.color)
    points = [band.positions[(0, band.plan[0])]]
    for i in range(num_segments - 1):
        start, end = band.positions[(i, band.plan[i])], band.positions[(i + 1, band.plan[i + 1])]
        progress = _hop_progress(tau, i + 1)
        for flow in outgoing.get((i, band.plan[i]), []):
            fade = 1.0 if flow.next_state == band.plan[i + 1] else 1.0 - 0.8 * progress
            flow.line.set_alpha(flow.alpha * fade)
            if flow.label is not None:
                flow.label.set_alpha(fade)
                flow.label.get_bbox_patch().set_alpha(0.85 * fade)
        if progress <= 0.0:
            break
        points.append(tuple(np.add(start, progress * np.subtract(end, start))))
    xs, ys = np.transpose(points)
    artists += ax.plot(xs, ys, color=dark, lw=4, solid_capstyle="round", solid_joinstyle="round", zorder=6)
    for i in range(num_segments):
        if i == 0 or _hop_progress(tau, i) >= 1.0:
            x, y = band.positions[(i, band.plan[i])]
            artists.append(ax.add_patch(_node_outline(x, y, 1.0, dark, 1.8, 1.0)))
    x, y = points[-1]
    artists.append(ax.add_patch(Circle((x, y), 0.1, fc=band.color, ec="none", alpha=0.35, zorder=8)))
    artists.append(ax.add_patch(Circle((x, y), 0.045, fc=band.color, ec="white", lw=1.5, zorder=9)))
    return artists


def _draw_mode_changes(ax_graph, ax_motion, scene, frame, band: _Band, finger: int, tau, segment_duration, face_names, corner_names, captions: list) -> list[plt.Artist]:
    """Draws, for each boundary where the band's plan changes state and whose event is under way, the
    edge's flash, the new node's pop, the caption over the band and the ring around the body in the
    side view, and appends the side view's caption as (anchor, text, color, visibility) to captions.
    finger is the finger's index, or -1 for the object."""
    artists = []
    for i in range(len(band.plan) - 1):
        before, after = band.plan[i], band.plan[i + 1]
        if before == after:
            continue
        age = (tau - (i + 1 - HOP_HALF_WIDTH)) * segment_duration
        hop_duration = 2 * HOP_HALF_WIDTH * segment_duration
        if 0.0 <= age <= hop_duration + 0.3:
            (xa, ya), (xb, yb) = band.positions[(i, before)], band.positions[(i + 1, after)]
            strength = np.sin(np.pi * age / (hop_duration + 0.3))
            artists += ax_graph.plot([xa, xb], [ya, yb], color=band.color, lw=12, alpha=0.6 * strength, solid_capstyle="round", zorder=5)
        pop_age = age - hop_duration
        if 0.0 <= pop_age <= POP_DURATION:
            x, y = band.positions[(i + 1, after)]
            u = pop_age / POP_DURATION
            artists.append(ax_graph.add_patch(_node_outline(x, y, 1.0 + 0.5 * u, _darker(band.color), 3.0, 1.0 - u)))
        visibility = _envelope(age, CAPTION_DURATION)
        if visibility <= 0.0:
            continue
        describe = _object_state_words if band.is_object else _finger_state_words
        caption = f"{band.name}: {describe(before, face_names, corner_names)} → {describe(after, face_names, corner_names)}"
        bbox = dict(boxstyle="round,pad=0.3", fc="white", ec=band.color, lw=1.5, alpha=0.95 * visibility)
        artists.append(ax_graph.text(0.56, band.label_y, caption, transform=blended_transform_factory(ax_graph.transAxes, ax_graph.transData), ha="center", va="center", fontsize=10, color=INK, alpha=visibility, bbox=bbox, zorder=13))
        if band.is_object:
            outline = object_outline(scene, frame)
            artists.append(ax_motion.add_patch(Polygon(outline, closed=True, fc="none", ec=band.color, lw=10, alpha=0.6 * visibility, joinstyle="round", zorder=6)))
            anchor = (outline[:, 0].mean(), outline[:, 1].max() + 0.035)
        else:
            center = frame.finger_positions[finger]
            artists.append(ax_motion.add_patch(Circle(center, 2.0 * scene.finger_radius, fc="none", ec=band.color, lw=4, alpha=0.8 * visibility, zorder=6)))
            anchor = (center[0], center[1] + 3.0 * scene.finger_radius)
        captions.append((anchor, caption, band.color, visibility))
    return artists


def _draw_side_view_captions(ax, captions: list) -> list[plt.Artist]:
    """Writes each caption (anchor, text, color, visibility) centered over its anchor, moved up when
    it would overlap a caption below it and moved sideways to stay in the panel. Returns the texts."""
    to_data = ax.transData.inverted()
    origin = to_data.transform((0.0, 0.0))
    line_height = to_data.transform((0.0, 30.0))[1] - origin[1]
    pixel_width = to_data.transform((1.0, 0.0))[0] - origin[0]
    left, right = ax.get_xlim()
    texts = []
    placed: list[tuple[float, float, float]] = []
    for (x, y), caption, color, visibility in sorted(captions, key=lambda item: item[0][1]):
        half_width = 0.5 * 8.5 * len(caption) * pixel_width
        x = float(np.clip(x, left + half_width + 8 * pixel_width, right - half_width - 8 * pixel_width))
        for u, v, w in placed:
            if abs(x - u) < half_width + w and y < v + line_height:
                y = v + line_height
        placed.append((x, y, half_width))
        bbox = dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1.5, alpha=0.95 * visibility)
        texts.append(ax.text(x, y, caption, ha="center", va="bottom", fontsize=11, color=INK, alpha=visibility, bbox=bbox, zorder=13, clip_on=True))
    return texts


def _draw_timeline(ax, bands: list[_Band], num_segments: int) -> list[Rectangle]:
    """Draws one cell per segment with its number, and a tick in the body's color at the start of
    each cell whose boundary changes the body's state. Returns the cells."""
    ax.set_axis_off()
    ax.set_xlim(-0.02, num_segments + 0.02)
    ax.set_ylim(0.0, 1.0)
    cells = []
    for s in range(num_segments):
        cells.append(ax.add_patch(Rectangle((s, 0.0), 1.0, 1.0, fc="white", ec=MUTED, lw=0.8, zorder=1)))
        ax.text(s + 0.5, 0.5, f"{s + 1}", ha="center", va="center", fontsize=9, color=MUTED, zorder=2)
    for j, band in enumerate(bands):
        for i in range(num_segments - 1):
            if band.plan[i] != band.plan[i + 1]:
                ax.add_patch(Rectangle((i + 1 + 0.03 + 0.05 * j, 0.15), 0.035, 0.7, fc=band.color, ec=_darker(band.color), lw=0.6, zorder=3))
    return cells


def _hop_progress(tau: float, boundary: int) -> float:
    """Returns how far the dot has moved along the edge across the boundary, from 0 to 1, eased."""
    u = np.clip((tau - (boundary - HOP_HALF_WIDTH)) / (2 * HOP_HALF_WIDTH), 0.0, 1.0)
    return float(u * u * (3 - 2 * u))


def _envelope(age: float, duration: float) -> float:
    """Returns 0 outside [0, duration], rising to 1 and falling back to 0 within it."""
    if age < 0.0 or age > duration:
        return 0.0
    return float(min(1.0, age / 0.15, (duration - age) / 0.25))


def _node_outline(x: float, y: float, size: float, color, lw: float, alpha: float) -> FancyBboxPatch:
    half_width, half_height = size * NODE_HALF_WIDTH, size * 0.45 * ROW_HEIGHT
    return FancyBboxPatch((x - half_width, y - half_height), 2 * half_width, 2 * half_height, boxstyle="round,pad=0.01", fc="none", ec=color, lw=lw, alpha=alpha, zorder=7)


def _label_edge(ax, start, end, flow: float, labels: list[tuple[float, float]]) -> plt.Text:
    """Writes the flow on the edge from start to end, at the first point along it, from the middle
    outwards, that keeps clear of the labels already placed, and returns the label."""
    half_width, half_height = 0.12, 0.07
    for t in (0.5, 0.35, 0.65, 0.22, 0.78):
        x, y = start + t * (end - start)
        if all(abs(x - u) > 2 * half_width or abs(y - v) > 2 * half_height for u, v in labels):
            break
    labels.append((x, y))
    return ax.text(
        x, y, f"{flow:.2f}", ha="center", va="center", fontsize=8, color=INK, zorder=4,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )


def _draw_playhead_and_fades(ax) -> Rectangle:
    """Draws the playhead in the middle of the panel, fades the panel out at its left and right
    edges, and returns the playhead's band."""
    playhead_width = NODE_HALF_WIDTH / WINDOW_HALF_WIDTH
    playhead = ax.add_patch(Rectangle((0.5 - playhead_width, 0.0), 2 * playhead_width, 1.0, transform=ax.transAxes, fc=PLAYHEAD_COLOR, alpha=0.2, ec="none", zorder=0))
    ax.plot([0.5, 0.5], [0.0, 1.0], transform=ax.transAxes, color=PLAYHEAD_COLOR, lw=1.5, zorder=0)
    fade = np.zeros((1, 256, 4))
    fade[..., :3] = 1.0
    fade[0, :, 3] = np.linspace(1.0, 0.0, 256) ** 1.5
    for extent, image in (((0.0, 0.2, 0.0, 1.0), fade), ((0.8, 1.0, 0.0, 1.0), fade[:, ::-1])):
        ax.imshow(image, extent=extent, transform=ax.transAxes, aspect="auto", zorder=10, interpolation="bilinear")
    return playhead


def _face_names(vertices: npt.NDArray[np.float64]) -> list[str]:
    """Returns each face's side in the object's frame: right, top, left or bottom, by its normal."""
    names = []
    for i in range(len(vertices)):
        _, _, normal = polygon_face(vertices, i)
        names.append(_direction_name(normal, ["right", "top", "left", "bottom"]))
    return names


def _corner_names(vertices: npt.NDArray[np.float64]) -> list[str]:
    """Returns each corner's direction from the object's center in its frame, such as bottom-right."""
    names = ["right", "top-right", "top", "top-left", "left", "bottom-left", "bottom", "bottom-right"]
    return [_direction_name(v - vertices.mean(axis=0), names) for v in vertices]


def _direction_name(direction: npt.NDArray[np.float64], names: list[str]) -> str:
    """Returns the name of the sector of the direction, with sectors equally spaced counterclockwise
    from +x."""
    angle = np.arctan2(direction[1], direction[0]) % (2 * np.pi)
    return names[int(round(angle / (2 * np.pi / len(names)))) % len(names)]


def _object_state_words(state: str, face_names: list[str], corner_names: list[str]) -> str:
    """Returns the object state in plain words, with faces and corners named in the object's frame."""
    parts = state.split("_")
    if parts[0] == "no":
        return "lifted off the table"
    motion = {"stick": "", "slide+": ", sliding right", "slide-": ", sliding left"}[parts[-1]]
    index = int(parts[1])
    if parts[0] == "flat":
        return f"flat on its {face_names[index]} face{motion}"
    if parts[0] == "pivot":
        return f"tipping on its {corner_names[index]} corner{motion}"
    if parts[0] == "overhang":
        return f"over the edge on its {face_names[index]} face{motion}"
    return state


def _finger_state_words(state: str, face_names: list[str], corner_names: list[str]) -> str:
    """Returns the finger state in plain words, with faces named in the object's frame."""
    parts = state.split("_")
    face = face_names[int(parts[1])]
    words = f"in contact with the {face} face" if parts[0] == "contact" else f"free by the {face} face"
    if state.endswith("beyond_edge"):
        words += ", past the edge"
    return words


def _darker(color) -> tuple[float, float, float]:
    return tuple(0.72 * c for c in color)


def _draw_object_glyph(ax, vertices, x: float, y: float, state: str, color, alpha: float) -> None:
    """Draws the object on a short table line: on face i for flat_i and overhang_i (the table ending
    under the face's middle), on corner i tipped by PIVOT_TILT for pivot_i, and lifted for
    no_table_contact, with an arrow under the table line when sliding."""
    parts = state.split("_")
    table_y = y - 0.4 * ROW_HEIGHT
    lift = 0.0
    if parts[0] in ("flat", "overhang"):
        theta = _orientation_with_face_down(vertices, int(parts[1]))
    elif parts[0] == "pivot":
        theta = _orientation_with_face_down(vertices, int(parts[1]) - 1) - PIVOT_TILT
    else:
        theta = 0.0
        lift = 0.12 * ROW_HEIGHT
    points = (vertices - vertices.mean(axis=0)) @ _rotation(theta).T * _glyph_scale(vertices)
    shift = np.array([x - points[:, 0].mean(), table_y + lift - points[:, 1].min()])
    table_right = x + 0.2
    if parts[0] == "overhang":
        start, end, _ = polygon_face(vertices, int(parts[1]))
        table_right = (((start + end) / 2 - vertices.mean(axis=0)) @ _rotation(theta).T * _glyph_scale(vertices) + shift)[0]
    ax.plot([x - 0.2, table_right], [table_y, table_y], color=color, lw=1.2, alpha=alpha, zorder=2)
    ax.add_patch(Polygon(points + shift, closed=True, fc=color, ec=INK, lw=0.6, alpha=alpha, zorder=2))
    if "slide" in state:
        direction = 1.0 if state.endswith("+") else -1.0
        ax.add_patch(FancyArrow(x - 0.08 * direction, table_y - 0.05, 0.16 * direction, 0.0, width=0.004, head_width=0.03, head_length=0.04, length_includes_head=True, color=INK, alpha=alpha, zorder=2))


def _draw_finger_glyph(ax, vertices, x: float, y: float, state: str, color, alpha: float) -> None:
    """Draws the object's outline with a filled dot on face i for contact_i, or an open dot beyond
    face i for free_i. A state beyond the table's edge also has a table line that ends under the
    outline's middle."""
    parts = state.split("_")
    face = int(parts[1])
    center = vertices.mean(axis=0)
    scale = 0.8 * _glyph_scale(vertices)
    points = (vertices - center) * scale + [x, y]
    ax.add_patch(Polygon(points, closed=True, fc="white", ec=INK, lw=0.6, alpha=alpha, zorder=2))
    start, end, normal = polygon_face(vertices, face)
    face_middle = ((start + end) / 2 - center) * scale + [x, y]
    if parts[0] == "contact":
        ax.add_patch(Circle(face_middle + 0.035 * normal, 0.03, fc=color, ec=INK, lw=0.6, alpha=alpha, zorder=3))
    else:
        ax.add_patch(Circle(face_middle + 0.1 * normal, 0.03, fc="white", ec=color, lw=1.4, alpha=alpha, zorder=3))
    if state.endswith("beyond_edge"):
        table_y = y - 0.42 * ROW_HEIGHT
        ax.plot([x - 0.2, x], [table_y, table_y], color=MUTED, lw=1.2, alpha=alpha, zorder=2)


def _glyph_scale(vertices: npt.NDArray[np.float64]) -> float:
    """Returns the scale that fits the object in a disk of diameter GLYPH_SIZE."""
    return GLYPH_SIZE / (2 * np.linalg.norm(vertices - vertices.mean(axis=0), axis=1).max())


def _orientation_with_face_down(vertices: npt.NDArray[np.float64], face: int) -> float:
    """Returns the angle that turns face's outward normal to point straight down."""
    _, _, normal = polygon_face(vertices, face % len(vertices))
    return -np.pi / 2 - np.arctan2(normal[1], normal[0])


def _rotation(theta: float) -> npt.NDArray[np.float64]:
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def _even(value: float) -> int:
    return 2 * round(value / 2)
