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
