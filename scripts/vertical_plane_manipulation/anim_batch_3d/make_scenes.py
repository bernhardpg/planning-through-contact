"""Writes scene.json for every 3D case, and checks that sticking corners stay put and that every
drawn finger force has its finger on its face."""
import json, sys
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_animation")
from cases_3d import CASES, OUTPUT_ROOT
from planning_through_contact.visualize.spatial_manipulation_scene import make_scene_from_run_case

for _, run, case_name, folder, _ in CASES:
    data = json.loads((run / "run.json").read_text())
    case = next(c for c in data["cases"] if c["name"] == case_name)
    scene = make_scene_from_run_case(data["problem"], case, 0.5, 30)
    out = OUTPUT_ROOT / folder
    out.mkdir(parents=True, exist_ok=True)
    scene.save(out / "scene.json")
    corners = np.array(scene.corners)
    h = np.array(scene.half_extents)
    worst_below, worst_finger = 0.0, 0.0
    for f in scene.frames:
        p = np.array(f.object_position); R = np.array(f.object_rotation).reshape(3, 3)
        cw = p + corners @ R.T
        worst_below = min(worst_below, cw[:, 2].min())
        for x, force in zip(f.finger_positions, f.finger_forces):
            if np.linalg.norm(force.vector) > 1e-3:
                xb = R.T @ (np.array(x) - p)
                d = np.max(np.abs(xb) - h)  # distance outside along the face's axis
                worst_finger = max(worst_finger, abs(d - scene.finger_radius))
    # corner motion during segments with that corner on the table: max displacement between frames while force nonzero
    drift = 0.0
    for a, b in zip(scene.frames[:-1], scene.frames[1:]):
        for fa, fb in zip(a.table_forces, b.table_forces):
            if np.linalg.norm(fa.vector) > 1e-6 and np.linalg.norm(fb.vector) > 1e-6:
                drift = max(drift, np.linalg.norm(np.array(fa.point) - np.array(fb.point)))
    print(f"{folder}: {len(scene.frames)} frames, lowest corner z {worst_below:.2e}, finger-face error {worst_finger:.2e}, corner step while on table {drift:.2e}, L {case['relaxation']['cost']:.3f} U {case['rounding']['cost']:.3f}")
