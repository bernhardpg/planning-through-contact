"""Writes index.html in the output root: every still and video, grouped by task, with L, U and gap."""
import html
import json
from itertools import groupby

from cases import CASES, OUTPUT_ROOT, S, folder_name


def numbers(run, case_name: str) -> str:
    case = next(c for c in json.loads((run / "run.json").read_text())["cases"] if c["name"] == case_name)
    graph = case["graph"]
    rounding = next(iter(case["results"].values()))["rounding"]
    L, U = graph["cost"], rounding["cost"]
    parts = [f"L {L:.4g}" if L is not None else "L –", f"U {U:.4g}"]
    if L is not None:
        parts.append(f"gap {100 * (U - L) / U:.1f} %")
    if not graph["success"]:
        parts.append("MOSEK not optimal, so L is not a certified bound")
    return ", ".join(parts)


def times(run, case_name: str) -> str:
    """Returns MOSEK's reported time of the graph solve, the build wall time, SNOPT's wall time and
    the rounding wall time, each where run.json has it."""
    case = next(c for c in json.loads((run / "run.json").read_text())["cases"] if c["name"] == case_name)
    graph = case["graph"]
    rounding = next(iter(case["results"].values()))["rounding"]
    parts = []
    if graph.get("mosek_reported_solve_time") is not None:
        parts.append(f"MOSEK {graph['mosek_reported_solve_time']:.1f} s (graph solve)")
    if graph.get("build_wall_time") is not None:
        parts.append(f"build {graph['build_wall_time']:.1f} s")
    if rounding.get("snopt_wall_time") is not None:
        parts.append(f"SNOPT {rounding['snopt_wall_time']:.2f} s")
    if graph.get("rounding_wall_time") is not None:
        parts.append(f"rounding {graph['rounding_wall_time']:.1f} s")
    return ", ".join(parts) or "no solve times in run.json"


import sys
sys.path.insert(0, str(S / "anim_batch_3d"))
from cases_3d import CASES as CASES_3D, OUTPUT_ROOT as OUTPUT_ROOT_3D


# The graph's MOSEK time and build time are not in graph_results.json or the run folder. They are
# from the run's console log, head_3d_bc.log in the scratchpad.
GRAPH_TIMES_FROM_LOG = {"rotate_about_corner_onto_face_0": (246.6, 1693.8)}


def numbers_3d(run, case_name: str) -> str:
    case = next(c for c in json.loads((run / "run.json").read_text())["cases"] if c["name"] == case_name)
    L, U = case["relaxation"]["cost"], case["rounding"]["cost"]
    text = f"L {L:.4g}, U {U:.4g}, gap {100 * (U - L) / U:.1f} %"
    if not case["relaxation"]["success"]:
        text += ", MOSEK not optimal, so L is not a certified bound"
    if "build_wall_time" in case["relaxation"]:
        text += (f"<br>MOSEK {case['relaxation']['mosek_reported_solve_time']:.2f} s (relaxation of the fixed sequence), "
                 f"build {case['relaxation']['build_wall_time']:.1f} s, SNOPT {case['rounding']['snopt_wall_time']:.2f} s")
    else:
        mosek, build = GRAPH_TIMES_FROM_LOG[case_name]
        text += (f"<br>MOSEK {mosek:.1f} s (graph solve) and build {build:.1f} s, from the run's console log. "
                 f"The build is mostly Python building the sets. SNOPT {case['rounding']['snopt_wall_time']:.2f} s")
    return text


SLIDE_RUN = S / "ptc_slide/SCRIPT_OUTPUTS/variants_after/2026-12-02_04-25-58"
SLIDE_CASES = [
    ("pivot_two_fingers_4_with_pairs", "slides, then pivots"),
    ("pivot_two_fingers_5_with_pairs", "pivots, then slides"),
]


def section_slide_and_pivot() -> str:
    cards = []
    for case, what in SLIDE_CASES:
        d = f"slide_and_pivot/{case}"
        cards.append(
            f"<figure><div class=pair><video src='{d}/flat.mp4' poster='{d}/flat_still.png' controls loop muted playsinline preload='none'></video>"
            f"<a href='{d}/flat_still.png'><img src='{d}/flat_still.png' loading='lazy' alt='flat still of {case}'></a></div>"
            f"<figcaption><b>{case}</b> ({what})<br>{html.escape(numbers(SLIDE_RUN, case))}<br>{html.escape(times(SLIDE_RUN, case))}"
            f"<br><a href='{d}/meshcat.html'>Meshcat</a> · <a href='{d}/planar.mp4'>planar video</a></figcaption></figure>"
        )
    return (
        "<section><h2>Slide and pivot</h2><p>The flat side view of two plans of the two-finger pivot whose sequences "
        "include sliding. Left: the video, right: the still. No Blender render.</p>"
        f"<div class=grid>{''.join(cards)}</div></section>"
    )


def section_3d() -> str:
    cards = []
    for title, run, case, folder, _ in CASES_3D:
        d = f"3d/{folder}/blender"
        has_video = (OUTPUT_ROOT_3D / folder / "blender/video.mp4").exists()
        cards.append(
            "<figure><div class=pair>"
            + (f"<video src='{d}/video.mp4' poster='{d}/still.png' controls loop muted playsinline preload='none'></video>"
               if has_video else "<div class=missing>no Blender video</div>")
            + f"<a href='{d}/still.png'><img src='{d}/still.png' loading='lazy' alt='Blender still of {html.escape(folder)}'></a>"
            f"</div><figcaption><b>{html.escape(case)}</b> ({html.escape(title)})<br>{numbers_3d(run, case)}"
            f"<br><a href='3d/{folder}/scene.json'>scene.json</a> · <a href='{d}/scene.blend'>scene.blend</a></figcaption></figure>"
        )
    return (
        "<section><h2>Cube in 3D</h2>"
        "<p>The rounded plan (SNOPT) of three runs of the cube on a table in 3D. Left: the Blender video, right: the still. "
        "The camera looks from +x and −y, so that a pivot about the y axis and a pivot about the x axis both show. "
        "Between knot points the cube turns about one axis per knot interval, and a sticking edge or corner stays fixed. "
        "A finger force is drawn as an arrow along the force that ends on the finger's surface, at 0.1 m per N. "
        "The table forces act under the cube and are not drawn. L is the relaxation's cost "
        "(for the graph run, the graph's bound), U the rounded cost, and gap = (U − L)/U.</p>"
        f"<div class=grid>{''.join(cards)}</div></section>"
    )


sections = []
for title, group in groupby(CASES, key=lambda c: c[0]):
    cards = []
    for _, run, case, _ in group:
        name = folder_name(run, case)
        cards.append(
            f"<figure><div class=pair>"
            + (
                f"<video src='{name}/blender/video.mp4' poster='{name}/blender/still.png' controls loop muted playsinline preload='none'></video>"
                if (OUTPUT_ROOT / name / "blender/video.mp4").exists()
                else "<div class=missing>no Blender video</div>"
            )
            + f"<video src='{name}/flat.mp4' poster='{name}/flat_still.png' controls loop muted playsinline preload='none'></video>"
            + (
                f"<a href='{name}/blender/still.png'><img src='{name}/blender/still.png' loading='lazy' alt='Blender still of {html.escape(name)}'></a>"
                if (OUTPUT_ROOT / name / "blender/still.png").exists()
                else "<div class=missing>no Blender still</div>"
            )
            + f"<a href='{name}/flat_still.png'><img src='{name}/flat_still.png' loading='lazy' alt='flat still of {html.escape(name)}'></a>"
            f"</div>"
            f"<figcaption><b>{html.escape(name.replace('_with_pairs', ''))}</b><br>{html.escape(numbers(run, case))}<br>{html.escape(times(run, case))}"
            f"<br><a href='{name}/meshcat.html'>Meshcat</a> · <a href='{name}/planar.mp4'>planar video</a> · "
            f"<a href='{name}/blender/scene.blend'>scene.blend</a></figcaption></figure>"
        )
    sections.append(f"<section><h2>{html.escape(title)}</h2><div class=grid>{''.join(cards)}</div></section>")

page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>2D plan animations</title>
<style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e3e2dd;--link:#2f5fa8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#181816;--fg:#ecebe6;--muted:#a3a29c;--card:#22221f;--line:#34332f;--link:#8fb0e3}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1700px;padding:16px}}
h1{{font-size:20px;margin:4px 0}} h2{{font-size:16px;margin:28px 0 8px}} p{{color:var(--muted);margin:0 0 8px;max-width:900px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,780px),1fr));gap:12px}}
.missing{{aspect-ratio:16/9;display:flex;align-items:center;justify-content:center;color:var(--muted);border:1px dashed var(--line);border-radius:4px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:6px}}
@media (max-width:600px){{.pair{{grid-template-columns:1fr}}}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:6px}}
video,img{{width:100%;aspect-ratio:16/9;object-fit:cover;background:#fff;border-radius:4px;display:block}}
figcaption{{color:var(--muted)}} b{{color:var(--fg)}} a{{color:var(--link)}}
</style></head><body><h1>2D plan animations</h1>
<p>Each card shows the rounded plan (SNOPT) of the sequence the graph picked. Left column: the Blender render. Right column: the flat side view. Videos are on top and stills below. The still shows the final pose, translucent copies at evenly spaced knot points and each finger's full path. In the videos, the arrows are the contact forces at 0.1 m per N, and each finger's path grows with time. In the Blender video the arrows are drawn just in front of the object and are charcoal. In the flat video each arrow has the color of the body that applies it. Knot points are 0.5 s apart. L is the graph's bound, U the rounded cost, and gap = (U − L)/U.</p>
{''.join(sections)}{section_slide_and_pivot()}{section_3d()}</body></html>"""
(OUTPUT_ROOT / "index.html").write_text(page)
print(OUTPUT_ROOT / "index.html")
