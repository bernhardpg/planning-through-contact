"""Writes the scene file, a Meshcat HTML, a planar video and a flat video and still of the rounded
plan of a case of a run, and renders a video and a still with Blender.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/vertical_plane_manipulation/make_animation.py \
        <run folder> <case name> [--no-blender] [--output-root DIR] [--render-settings JSON]

The case name is the name in run.json, such as pivot_two_fingers_with_pairs. The output goes to
<output root>/<case name>/, with SCRIPT_OUTPUTS/vertical_plane_animation/<timestamp> as the
default output root. --render-settings is passed on to render_scene_in_blender.py as --settings.
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from planning_through_contact.visualize.vertical_plane_drake_visualizers import (
    record_scene_in_meshcat,
    record_scene_with_planar_visualizer,
)
from planning_through_contact.visualize.vertical_plane_flat_animation import (
    FlatStyle,
    save_flat_still,
    save_flat_video,
)
from planning_through_contact.visualize.vertical_plane_scene import make_scene_from_run_case

KNOT_INTERVAL_DURATION = 0.5
FRAMES_PER_SECOND = 30
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_animation")
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
BLENDER_SCRIPT = Path(__file__).parent / "render_scene_in_blender.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("case_name")
    parser.add_argument("--no-blender", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--render-settings", default="{}")
    args = parser.parse_args()

    run = json.loads((args.run_folder / "run.json").read_text())
    cases = [case for case in run["cases"] if case["name"] == args.case_name]
    if not cases:
        names = [case["name"] for case in run["cases"]]
        raise ValueError(f"No case {args.case_name} in {args.run_folder}. Cases: {names}.")
    output_root = args.output_root or OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = output_root / args.case_name
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}")

    scene = make_scene_from_run_case(cases[0], KNOT_INTERVAL_DURATION, FRAMES_PER_SECOND)
    scene_path = output_dir / "scene.json"
    scene.save(scene_path)
    record_scene_in_meshcat(scene, output_dir / "meshcat.html")
    record_scene_with_planar_visualizer(scene, output_dir / "planar.mp4")
    save_flat_video(scene, output_dir / "flat.mp4", FlatStyle(), show_forces=True)
    save_flat_still(scene, output_dir / "flat_still.png", FlatStyle())
    print(f"Wrote {scene_path}, meshcat.html, planar.mp4, flat.mp4 and flat_still.png")
    if not args.no_blender:
        subprocess.run(
            [str(BLENDER), "-b", "-P", str(BLENDER_SCRIPT), "--", str(scene_path), str(output_dir / "blender"),
             "--settings", args.render_settings],
            check=True,
        )


if __name__ == "__main__":
    main()
