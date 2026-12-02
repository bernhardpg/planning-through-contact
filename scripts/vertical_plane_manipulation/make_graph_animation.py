"""Writes a video and a still of one case of a run of plan_cases_with_graph: the flat side view of
the rounded plan next to the relaxation's flows in the time-expanded graphs.

When no sequence rounded, the side view holds the first knot point of SNOPT's output for the whole
video, without forces.

Run from the repo root:
    PYTHONPATH=. .venv/bin/python scripts/vertical_plane_manipulation/make_graph_animation.py \
        <run folder> <case name> <output folder>
"""

import argparse
import copy
import json
from pathlib import Path

from planning_through_contact.visualize.vertical_plane_graph_animation import (
    save_motion_and_graph_video,
)
from planning_through_contact.visualize.vertical_plane_scene import make_scene_from_run_case

KNOT_INTERVAL_DURATION = 0.5
FRAMES_PER_SECOND = 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("case_name")
    parser.add_argument("output_folder", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run_folder / "run.json").read_text())
    (case,) = [case for case in run["cases"] if case["name"] == args.case_name]
    rounding = case["results"]["graph"]["rounding"]
    motion_note = None
    scene_case = case
    if not rounding["success"]:
        scene_case = copy.deepcopy(case)
        held = scene_case["results"]["graph"]["rounding"]
        held["knot_points"] = [held["knot_points"][0]] * len(held["knot_points"])
        held["success"] = True
        motion_note = "no sequence rounded: the start is shown"
    scene = make_scene_from_run_case(scene_case, KNOT_INTERVAL_DURATION, FRAMES_PER_SECOND)
    args.output_folder.mkdir(parents=True, exist_ok=True)
    video_path = args.output_folder / f"{args.case_name}_graph.mp4"
    still_path = args.output_folder / f"{args.case_name}_graph_still.png"
    save_motion_and_graph_video(scene, case, video_path, still_path, rounding["success"], motion_note)
    print(f"Wrote {video_path} and {still_path}")


if __name__ == "__main__":
    main()
