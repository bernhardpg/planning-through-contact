"""The 2D plans to animate, grouped by task, with per-case render settings."""
from pathlib import Path

S = Path("/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad")
R = Path("/Users/bernhardpg/development/planning-through-contact/SCRIPT_OUTPUTS")
G = "vertical_plane_manipulation_graph"
MAIN = R / G / "2026-12-02_05-41-08"
FLIP = S / f"ex_flip_edge/SCRIPT_OUTPUTS/{G}"
OUTPUT_ROOT = S / "ex_animation/SCRIPT_OUTPUTS/vertical_plane_animation/all_2d_tasks"

# (group title, run folder, case name, render settings)
CASES = [
    ("Pivot a box", MAIN, "pivot_one_finger_with_pairs", {}),
    ("Pivot a box", MAIN, "pivot_two_fingers_with_pairs", {}),
    ("Pivot a box", S / f"ex_three_fingers/SCRIPT_OUTPUTS/{G}/2026-12-02_07-50-36", "pivot_three_fingers_with_pairs", {}),
    ("Slide a box", MAIN, "slide_box_with_pairs", {}),
    ("Grasp and lift a box", MAIN, "grasp_and_lift_box_with_pairs", {"camera_distance_over_scene_width": 4.2, "camera_target_drop_over_table_height": 0.0}),
    ("Grasp and lift a box", S / f"ex_three_fingers/SCRIPT_OUTPUTS/{G}/2026-12-02_07-50-36", "grasp_and_lift_box_three_fingers_with_pairs", {"camera_distance_over_scene_width": 4.2, "camera_target_drop_over_table_height": 0.0}),
    ("Pick up a card at the table's edge", MAIN, "pick_up_card_with_pairs", {}),
    ("Pick up a card at the table's edge", R / f"{G}_variants/card_5_segments/2026-12-01_23-34-16", "pick_up_card_with_pairs", {}),
    ("Flip a box 180° with two fingers", FLIP / "2026-12-02_07-53-03", "flip_box_two_fingers_4_segments_with_pairs", {}),
    ("Flip a box 180° with two fingers", FLIP / "2026-12-02_07-51-08", "flip_box_two_fingers_10_segments_with_pairs", {}),
    ("Push a box over the table's edge, grasp from below and lift", FLIP / "2026-12-02_07-58-49", "pick_up_box_7_segments_with_pairs", {}),
    ("Convex polygons other than boxes", S / f"ex_polygons/SCRIPT_OUTPUTS/{G}/2026-12-02_07-51-50", "tip_triangle_with_pairs", {}),
    ("Convex polygons other than boxes", S / f"ex_polygons/SCRIPT_OUTPUTS/{G}/2026-12-02_07-51-50", "roll_hexagon_with_pairs", {"camera_distance_over_scene_width": 3.4}),
    ("Convex polygons other than boxes", S / f"ex_polygons/SCRIPT_OUTPUTS/{G}/2026-12-02_07-51-50", "tip_trapezoid_with_pairs", {}),
    ("Pivot against a wall", S / f"ex_wall/SCRIPT_OUTPUTS/{G}/2026-12-02_08-06-10", "pivot_against_wall_two_fingers_with_pairs", {"camera_azimuth_deg": -28.0}),
]


def folder_name(run: Path, case: str) -> str:
    """Two cases share a name (the card), so the folder also carries the run's parent folder."""
    return case if run != R / f"{G}_variants/card_5_segments/2026-12-01_23-34-16" else case + "_5_segments"
