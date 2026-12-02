"""Writes scene files, Meshcat HTML and planar videos for every case, then renders with Blender.

argv[1] is "drake", "stills" or "videos".
"""
import json, subprocess, sys, time
from cases import CASES, OUTPUT_ROOT, S, folder_name

W = S / "ex_animation"
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
stage = sys.argv[1]
only = sys.argv[2:]
for i, (_, run, case, settings) in enumerate(CASES):
    name = folder_name(run, case)
    if only and name not in only:
        continue
    out = OUTPUT_ROOT / name
    start = time.time()
    if stage == "drake":
        # make_animation adds the case name to the output root, so the card variant gets its own root.
        root = OUTPUT_ROOT if name == case else OUTPUT_ROOT / "_tmp"
        subprocess.run([str(W / ".venv/bin/python"), "scripts/vertical_plane_manipulation/make_animation.py",
                        str(run), case, "--no-blender", "--output-root", str(root)],
                       cwd=W, env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"}, check=True, capture_output=True)
        if name != case:
            (OUTPUT_ROOT / "_tmp" / case).rename(out)
            (OUTPUT_ROOT / "_tmp").rmdir()
    else:
        args = [BLENDER, "-b", "-P", str(W / "scripts/vertical_plane_manipulation/render_scene_in_blender.py"), "--",
                str(out / "scene.json"), str(out / "blender"), "--settings", json.dumps(settings)]
        if stage == "stills":
            args.append("--still-only")
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit(f"{name} failed")
        print("\n".join(l for l in r.stdout.splitlines() if "Rendered" in l))
    print(f"[{i + 1}/{len(CASES)}] {name} {stage} done in {time.time() - start:.0f} s", flush=True)
