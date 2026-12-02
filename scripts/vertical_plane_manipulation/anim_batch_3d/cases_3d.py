"""The 3D plans to animate, with per-case render settings."""
from pathlib import Path

S = Path("/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad")
R = Path("/Users/bernhardpg/development/planning-through-contact/SCRIPT_OUTPUTS/spatial_manipulation")
FIXED = R / "solve_cases/2026-12-02_06-14-39"
GRAPH = R / "plan_with_graph/2026-12-02_06-56-06"
OUTPUT_ROOT = S / "ex_animation/SCRIPT_OUTPUTS/vertical_plane_animation/all_2d_tasks/3d"

# Camera from +x and −y, so that a pivot about y and a pivot about x both show.
CAMERA = {"camera_azimuth_deg": 30.0, "camera_elevation_deg": 30.0, "camera_distance_over_scene_width": 3.8,
          "camera_target_drop_over_table_height": 0.2, "table_margin": 0.09}

# (title, run folder, case name, output folder name, render settings)
CASES = [
    ("Fixed sequence, two fingers", FIXED, "rotate_about_corner_onto_face_0", "fixed_rotate_about_corner_onto_face_0", CAMERA),
    ("Fixed sequence, two fingers", FIXED, "pivot_onto_x_then_y", "fixed_pivot_onto_x_then_y", CAMERA),
    ("Graph, one finger, best rounded plan", GRAPH, "rotate_about_corner_onto_face_0", "graph_rotate_about_corner_onto_face_0", CAMERA),
]
