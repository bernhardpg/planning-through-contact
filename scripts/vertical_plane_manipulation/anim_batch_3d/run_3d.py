"""Renders the Blender still or video of every 3D case. argv[1] is "stills" or "videos"."""
import json, subprocess, sys, time
from cases_3d import CASES, OUTPUT_ROOT, S

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
SCRIPT = S / "ex_animation/scripts/vertical_plane_manipulation/render_scene_in_blender.py"
stage = sys.argv[1]
for i, (_, _, _, folder, settings) in enumerate(CASES):
    out = OUTPUT_ROOT / folder
    start = time.time()
    args = [BLENDER, "-b", "-P", str(SCRIPT), "--", str(out / "scene.json"), str(out / "blender"), "--settings", json.dumps(settings)]
    if stage == "stills":
        args.append("--still-only")
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0 or "Traceback" in r.stdout + r.stderr:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"{folder} failed")
    print("\n".join(l for l in r.stdout.splitlines() if "Rendered" in l))
    print(f"[{i + 1}/{len(CASES)}] {folder} {stage} done in {time.time() - start:.0f} s", flush=True)
