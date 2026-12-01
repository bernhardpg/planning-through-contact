"""Writes eval_page.html, a debug page of one run of solve_cases.py, into the run folder.

The page shows, per case and relaxation setting, the relaxation's cost L, the cost U of its SNOPT
rounding, the gap (U − L)/U and the times, a thumbnail of every case, and a step-through over the
knot points of one case with the object, the fingers, the friction cones and the contact forces.
The page draws its figures from the run's data, which this script puts into
eval_page_template.html. It also lists the GIFs of the run folder, which the page shows next to
the step-through.

The cost terms per knot point use the weights in cases.py. The script checks that they add up to
SNOPT's cost U of every rounding, and raises otherwise.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/make_eval_page.py \
        SCRIPT_OUTPUTS/vertical_plane_manipulation/<timestamp>
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from cases import (
    FINGER_DISPLACEMENT_WEIGHT,
    FORCE_WEIGHT,
    OBJECT_DISPLACEMENT_WEIGHT,
    ROTATION_CHANGE_WEIGHT,
    TABLE_FORCE_WEIGHT,
)

TEMPLATE_PATH = Path(__file__).resolve().parent / "eval_page_template.html"
DATA_MARKER = "/*DATA*/"
COST_TOLERANCE = 1e-6


class KnotPointLayout(NamedTuple):
    """The number of fingers and of object corners, which fix the entries of a knot point."""

    num_fingers: int
    num_corners: int

    @property
    def length(self) -> int:
        return 4 + 4 * self.num_fingers + 2 * self.num_corners + 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, help="A run folder of solve_cases.py.")
    run_dir = parser.parse_args().run_dir
    run = json.loads((run_dir / "run.json").read_text())
    settings = run["settings"]
    cases = [_case_data(case, settings, run_dir) for case in run["cases"]]
    index = {
        "run_name": run_dir.name,
        "num_knot_points_per_segment": run["num_knot_points_per_segment"],
        "num_mosek_threads": run["num_mosek_threads"],
        "settings": settings,
        "cost_weights": {
            "object displacement": OBJECT_DISPLACEMENT_WEIGHT,
            "rotation change": ROTATION_CHANGE_WEIGHT,
            "finger displacement": FINGER_DISPLACEMENT_WEIGHT,
            "finger force": FORCE_WEIGHT,
            "table force": TABLE_FORCE_WEIGHT,
        },
        "summary": [_setting_summary(cases, setting) for setting in settings],
        "cases": cases,
    }
    text = json.dumps(_rounded(index), separators=(",", ":"))
    template = TEMPLATE_PATH.read_text()
    if template.count(DATA_MARKER) != 1:
        raise ValueError(f"{TEMPLATE_PATH} must hold the marker {DATA_MARKER} exactly once.")
    # "</" would end the script element that holds the data.
    page = template.replace(DATA_MARKER, text.replace("</", "<\\/"))
    page_path = run_dir / "eval_page.html"
    page_path.write_text(page)
    print(f"Data {len(text) / 1e3:.0f} kB, page {len(page) / 1e3:.0f} kB")
    print(f"Wrote {page_path}")


def _case_data(case: dict, settings: list[str], run_dir: Path) -> dict:
    """Returns the case with each knot point split into its parts, the cost terms per knot point,
    the gap per setting and the names of the case's GIFs."""
    problem = case["problem"]
    layout = KnotPointLayout(problem["num_fingers"], len(problem["object_vertices"]))
    results = {}
    for setting in settings:
        result = case["results"][setting]
        relaxation = result["relaxation"]
        rounding = result["rounding"]
        relaxed_knot_points = [_split_knot_point(z, layout) for z in relaxation["knot_points"]]
        rounded_knot_points = [_split_knot_point(z, layout) for z in rounding["knot_points"]]
        rounded_cost_terms = _cost_terms(rounding["knot_points"], layout)
        _check_cost_terms(rounded_cost_terms, rounding["cost"], f"{case['name']}, {setting}")
        results[setting] = {
            "relaxation": {
                **{k: v for k, v in relaxation.items() if k != "knot_points"},
                "knot_points": relaxed_knot_points,
                "cost_terms": _cost_terms(relaxation["knot_points"], layout),
            },
            "rounding": {
                **{k: v for k, v in rounding.items() if k != "knot_points"},
                "knot_points": rounded_knot_points,
                "cost_terms": rounded_cost_terms,
            },
            "gap": _gap(relaxation, rounding),
        }
    gifs = {
        setting: f"{case['name']}_{setting.replace(' ', '_')}.gif"
        for setting in settings
        if (run_dir / f"{case['name']}_{setting.replace(' ', '_')}.gif").exists()
    }
    return {
        **{k: v for k, v in case.items() if k not in ("results", "knot_point_layout")},
        "results": results,
        "gifs": gifs,
    }


def _split_knot_point(z: list[float], layout: KnotPointLayout) -> dict:
    """Returns the parts of a knot point (p, cos θ, sin θ, x₀, …, f₀, …, λ₀, …, λ_e)."""
    if len(z) != layout.length:
        raise ValueError(
            f"A knot point has {len(z)} entries, but {layout.num_fingers} fingers and "
            f"{layout.num_corners} corners give {layout.length}."
        )
    num_fingers, num_corners = layout
    z = np.asarray(z)
    finger_end = 4 + 2 * num_fingers
    force_end = finger_end + 2 * num_fingers
    table_end = force_end + 2 * num_corners
    return {
        "pose": z[:4].tolist(),
        "finger_positions": z[4:finger_end].reshape(num_fingers, 2).tolist(),
        "finger_forces": z[finger_end:force_end].reshape(num_fingers, 2).tolist(),
        "table_forces": z[force_end:table_end].reshape(num_corners, 2).tolist(),
        "edge_force": z[table_end:].tolist(),
    }


def _cost_terms(
    knot_points: list[list[float]], layout: KnotPointLayout
) -> dict[str, npt.NDArray[np.float64]]:
    """Returns each weighted term of the cost between knot points i and i + 1, for every i.

    With pᵢ the object's position, rᵢ = (cos θᵢ, sin θᵢ), xᵢⱼ and fᵢⱼ the position and force of
    finger j, and λᵢ the table forces at the corners and at the edge point, the terms are

        w_p ‖pᵢ₊₁ − pᵢ‖²        object displacement
        w_r ‖rᵢ₊₁ − rᵢ‖²        rotation change
        w_x Σⱼ ‖xᵢ₊₁ⱼ − xᵢⱼ‖²   finger displacement
        w_f Σⱼ ‖fᵢⱼ‖²           finger force
        w_λ ‖λᵢ‖²               table force
    """
    num_fingers = layout.num_fingers
    Z = np.asarray(knot_points)
    finger_end = 4 + 2 * num_fingers
    force_end = finger_end + 2 * num_fingers
    return {
        "object displacement": OBJECT_DISPLACEMENT_WEIGHT * _squared_steps(Z[:, :2]),
        "rotation change": ROTATION_CHANGE_WEIGHT * _squared_steps(Z[:, 2:4]),
        "finger displacement": FINGER_DISPLACEMENT_WEIGHT * _squared_steps(Z[:, 4:finger_end]),
        "finger force": FORCE_WEIGHT * np.sum(Z[:-1, finger_end:force_end] ** 2, axis=1),
        "table force": TABLE_FORCE_WEIGHT * np.sum(Z[:-1, force_end:] ** 2, axis=1),
    }


def _squared_steps(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.sum(np.diff(values, axis=0) ** 2, axis=1)


def _check_cost_terms(
    terms: dict[str, npt.NDArray[np.float64]], cost: float | None, label: str
) -> None:
    """Raises if the cost terms of a rounding do not add up to SNOPT's cost U."""
    total = float(sum(np.sum(term) for term in terms.values()))
    if cost is None or abs(total - cost) > COST_TOLERANCE * max(1.0, abs(cost)):
        raise ValueError(
            f"{label}: the cost terms with the weights in cases.py add up to {total}, but SNOPT's "
            f"cost is {cost}. The run was made with other weights. Set the weights in cases.py "
            "to those of the run."
        )


def _gap(relaxation: dict, rounding: dict) -> float | None:
    """Returns (U − L)/U, or None when the relaxation or the rounding failed."""
    if not (relaxation["success"] and rounding["success"]) or relaxation["cost"] is None:
        return None
    return (rounding["cost"] - relaxation["cost"]) / rounding["cost"]


def _setting_summary(cases: list[dict], setting: str) -> dict:
    """Returns the counts of solved relaxations and successful roundings, and the median gap and
    times over the cases, for one setting."""
    results = [case["results"][setting] for case in cases]
    gaps = [r["gap"] for r in results if r["gap"] is not None]
    return {
        "setting": setting,
        "num_cases": len(results),
        "num_relaxations_solved": sum(r["relaxation"]["success"] for r in results),
        "num_roundings_succeeded": sum(r["rounding"]["success"] for r in results),
        "median_gap": statistics.median(gaps) if gaps else None,
        "median_build_wall_time": statistics.median(
            r["relaxation"]["build_wall_time"] for r in results
        ),
        "median_solve_wall_time": statistics.median(
            r["relaxation"]["solve_wall_time"] for r in results
        ),
        "median_mosek_reported_solve_time": statistics.median(
            r["relaxation"]["mosek_reported_solve_time"] for r in results
        ),
        "median_snopt_wall_time": statistics.median(r["rounding"]["snopt_wall_time"] for r in results),
    }


def _rounded(value: object, digits: int = 6) -> object:
    """Returns value with every float, also inside lists, arrays and dicts, rounded to digits
    significant digits."""
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.{digits}g}")
    if isinstance(value, np.ndarray):
        return _rounded(value.tolist(), digits)
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    return value


if __name__ == "__main__":
    main()
