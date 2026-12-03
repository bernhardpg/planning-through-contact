"""Writes eval_page.html, a debug page of one run of solve_cases.py or stack_boxes.py, into the run
folder.

The page shows, per case and relaxation setting, the relaxation's cost L, the cost U of its SNOPT
rounding, the gap (U − L)/U and the times, a thumbnail of every case, and a step-through over the
knot points of one case with the object, the fingers, the friction cones and the contact forces.
The page draws its figures from the run's data, which this script puts into
eval_page_template.html. It also lists the GIFs of the run folder, which the page shows next to
the step-through.

A run of solve_cases.py has one object per case. A run of stack_boxes.py has several objects per
case, and an object can be fixed. The script writes the cases of both with a list of objects, a list
of target poses and per segment a list of object states.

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
    """The numbers of objects, fingers and corners per object, and whether the knot points hold
    support forces, which fix the entries of a knot point.

    A knot point of a run of solve_cases.py is (p, cos θ, sin θ, x₀, …, f₀, …, λ₀, …, λ_e), with xⱼ
    and fⱼ the position and force of finger j, λ_c the table force at corner c and λ_e the force at
    the table's edge point. A knot point of a run of stack_boxes.py is the poses, the finger
    positions, the finger forces, and per object the table forces at its corners, the force at the
    table's edge point and the support forces at its corners from the object it rests on.
    """

    # TODO: Read the sizes from split_knot_point_values of vertical_plane_stacking, which orders the
    # entries the same way.

    num_objects: int
    num_fingers: int
    num_corners: int
    has_support_forces: bool

    @property
    def sizes(self) -> list[int]:
        """Returns the number of entries of the poses, finger positions, finger forces, table forces,
        edge forces and support forces."""
        corner_forces = 2 * self.num_objects * self.num_corners
        return [
            4 * self.num_objects,
            2 * self.num_fingers,
            2 * self.num_fingers,
            corner_forces,
            2 * self.num_objects,
            corner_forces if self.has_support_forces else 0,
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, help="A run folder of solve_cases.py or stack_boxes.py.")
    run_dir = parser.parse_args().run_dir
    run = json.loads((run_dir / "run.json").read_text())
    settings = run["settings"]
    is_from_stack_boxes = any("objects" in case["problem"] for case in run["cases"])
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
            # vertical_plane_stacking weighs the support forces with the table force weight.
            **({"support force": TABLE_FORCE_WEIGHT} if is_from_stack_boxes else {}),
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
    """Returns the case with a list of objects, with each knot point split into its parts, the cost
    terms per knot point, the gap per setting and the names of the case's GIFs."""
    is_from_stack_boxes = "objects" in case["problem"]
    case = case if is_from_stack_boxes else _case_with_one_object(case)
    problem = case["problem"]
    layout = KnotPointLayout(
        len(problem["objects"]),
        problem["num_fingers"],
        len(problem["objects"][0]["object_vertices"]),
        is_from_stack_boxes,
    )
    results = {}
    for setting in settings:
        result = case["results"][setting]
        relaxation = result["relaxation"]
        rounding = result["rounding"]
        relaxed_knot_points = [_split_knot_point(z, layout) for z in relaxation["knot_points"]]
        rounded_knot_points = [_split_knot_point(z, layout) for z in rounding["knot_points"]]
        rounded_cost_terms = _cost_terms(rounded_knot_points)
        _check_cost_terms(rounded_cost_terms, rounding["cost"], f"{case['name']}, {setting}")
        results[setting] = {
            "relaxation": {
                **{k: v for k, v in relaxation.items() if k != "knot_points"},
                "knot_points": relaxed_knot_points,
                "cost_terms": _cost_terms(relaxed_knot_points),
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


def _case_with_one_object(case: dict) -> dict:
    """Returns a case of solve_cases.py in the form of stack_boxes.py: a list of objects in the
    problem, a list of target poses, and per segment a list of object states."""
    problem = case["problem"]
    shared = {k: v for k, v in problem.items() if k not in ("object_vertices", "mass")}
    return {
        **{k: v for k, v in case.items() if k not in ("problem", "target_pose", "segments")},
        "problem": {
            **shared,
            "objects": [{"object_vertices": problem["object_vertices"], "mass": problem["mass"], "fixed_pose": None}],
            "object_friction_coeff": None,
        },
        "target_poses": [case["target_pose"]],
        "segments": [
            {
                "objects": [
                    {
                        "state": segment["object_state"],
                        "support": None,
                        "corners_on_table": segment["corners_on_table"],
                        "corners_on_support": [],
                        "edge_contact": segment["edge_contact"],
                    }
                ],
                "fingers": [{**finger, "object": 0} for finger in segment["fingers"]],
            }
            for segment in case["segments"]
        ],
    }


def _split_knot_point(z: list[float], layout: KnotPointLayout) -> dict:
    """Returns the parts of a knot point, ordered as KnotPointLayout says, with the forces between
    objects 0 when the layout has none."""
    if len(z) != sum(layout.sizes):
        raise ValueError(
            f"A knot point has {len(z)} entries, but the layout {layout} gives {sum(layout.sizes)}. "
            "Check that the knot points of run.json match the objects and fingers of its problem."
        )
    num_objects, num_fingers, num_corners, _ = layout
    parts = np.split(np.asarray(z), np.cumsum(layout.sizes)[:-1])
    corner_forces = (num_objects, num_corners, 2)
    return {
        "poses": parts[0].reshape(num_objects, 4).tolist(),
        "finger_positions": parts[1].reshape(num_fingers, 2).tolist(),
        "finger_forces": parts[2].reshape(num_fingers, 2).tolist(),
        "table_forces": parts[3].reshape(corner_forces).tolist(),
        "edge_forces": parts[4].reshape(num_objects, 2).tolist(),
        "support_forces": (
            parts[5].reshape(corner_forces) if layout.has_support_forces else np.zeros(corner_forces)
        ).tolist(),
    }


def _cost_terms(knot_points: list[dict]) -> dict[str, npt.NDArray[np.float64]]:
    """Returns each weighted term of the cost between knot points i and i + 1, for every i.

    With pᵢₒ the position of object o, rᵢₒ = (cos θᵢₒ, sin θᵢₒ), xᵢⱼ and fᵢⱼ the position and force
    of finger j, λᵢ the table forces at the corners and at the edge point, and λ'ᵢ the support
    forces, the terms are

        w_p Σₒ ‖pᵢ₊₁ₒ − pᵢₒ‖²   object displacement
        w_r Σₒ ‖rᵢ₊₁ₒ − rᵢₒ‖²   rotation change
        w_x Σⱼ ‖xᵢ₊₁ⱼ − xᵢⱼ‖²   finger displacement
        w_f Σⱼ ‖fᵢⱼ‖²           finger force
        w_λ ‖λᵢ‖²               table force
        w_λ ‖λ'ᵢ‖²              support force
    """
    poses = np.array([k["poses"] for k in knot_points])

    def flat(key: str) -> npt.NDArray[np.float64]:
        return np.array([np.ravel(k[key]) for k in knot_points])

    table_forces = np.hstack([flat("table_forces"), flat("edge_forces")])
    return {
        "object displacement": OBJECT_DISPLACEMENT_WEIGHT * _squared_steps(poses[:, :, :2].reshape(len(poses), -1)),
        "rotation change": ROTATION_CHANGE_WEIGHT * _squared_steps(poses[:, :, 2:].reshape(len(poses), -1)),
        "finger displacement": FINGER_DISPLACEMENT_WEIGHT * _squared_steps(flat("finger_positions")),
        "finger force": FORCE_WEIGHT * np.sum(flat("finger_forces")[:-1] ** 2, axis=1),
        "table force": TABLE_FORCE_WEIGHT * np.sum(table_forces[:-1] ** 2, axis=1),
        "support force": TABLE_FORCE_WEIGHT * np.sum(flat("support_forces")[:-1] ** 2, axis=1),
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
        "median_rounding_wall_time": statistics.median(r["rounding"]["rounding_wall_time"] for r in results),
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
