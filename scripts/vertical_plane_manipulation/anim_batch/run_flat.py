"""Rewrites scene.json, meshcat.html, planar.mp4, flat.mp4 and flat_still.png for every case, and
checks that every drawn finger force has its finger on its face."""
import json, sys, time
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_animation")
from cases import CASES, OUTPUT_ROOT, folder_name
from planning_through_contact.planning.planar.multi_finger_pushing import polygon_face
from planning_through_contact.visualize.vertical_plane_drake_visualizers import record_scene_in_meshcat, record_scene_with_planar_visualizer
from planning_through_contact.visualize.vertical_plane_flat_animation import FlatStyle, save_flat_still, save_flat_video
from planning_through_contact.visualize.vertical_plane_scene import make_scene_from_run_case

KNOT_INTERVAL_DURATION, FPS, TOL = 0.5, 30, 1e-3


def check(scene, case, name):
    V = np.array(scene.object_vertices)
    r = scene.finger_radius
    bad = 0
    for k, frame in enumerate(scene.frames):
        x, z, th = frame.object_pose
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        for j, (center, force) in enumerate(zip(frame.finger_positions, frame.finger_forces)):
            if np.linalg.norm(force.vector) <= 1e-3:
                continue
            x_B = R.T @ (np.array(center) - np.array([x, z]))
            # the face is the one whose outward normal gives the largest signed distance
            distances = [polygon_face(V, i)[2] @ (x_B - polygon_face(V, i)[0]) for i in range(len(V))]
            d = max(distances)
            if abs(d - r) > TOL:
                bad += 1
                print(f"  {name}: frame {k} (t = {frame.time:.3f} s) finger {j} force {np.linalg.norm(force.vector):.3f} N at distance {d:.4f} from its nearest face, r = {r}")
    return bad


for _, run, case_name, _ in CASES:
    out = OUTPUT_ROOT / folder_name(run, case_name)
    start = time.time()
    case = next(c for c in json.loads((run / "run.json").read_text())["cases"] if c["name"] == case_name)
    scene = make_scene_from_run_case(case, KNOT_INTERVAL_DURATION, FPS)
    scene.save(out / "scene.json")
    record_scene_in_meshcat(scene, out / "meshcat.html")
    record_scene_with_planar_visualizer(scene, out / "planar.mp4")
    save_flat_video(scene, out / "flat.mp4", FlatStyle(), show_forces=True)
    save_flat_still(scene, out / "flat_still.png", FlatStyle())
    bad = check(scene, case, out.name)
    print(f"{out.name}: {bad} frames with a finger force off its face, done in {time.time() - start:.1f} s", flush=True)
