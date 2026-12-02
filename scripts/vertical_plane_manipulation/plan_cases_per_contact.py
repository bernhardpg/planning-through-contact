"""Plans test cases of cases.py with a time-expanded graph per contact.

Each case has as many segments as its hand-picked sequence. The coupling is chosen by name:

- linear: the summed poses and the balance on the sums
- second_moments: linear, with the ties of second moments
- pairs: pairs of table states with the wall's and the fingers' states, balance per table state
- pairs_second_moments: pairs, with the ties of second moments
- pairs_with_table_program: pairs that hold the table state's program and the balance, with the
  summed wrench of the remaining contacts tied across graphs
- pairs_with_table_program_tie_across_segments: pairs_with_table_program, with the pairs' second
  moments of the pose and the finger's position tied across segments
- sets_per_table_and_wall_state: a set per table state and wall state, and per finger a set per
  table state, wall state and finger state, with the tie across segments
- pairs_with_table_program_second_moments: pairs_with_table_program, with the ties of second
  moments of the table's entries and of the remaining contacts' wrench across graphs

The script prints the bound, MOSEK's status and time, the number of sets per segment, every tried
sequence, and writes run.json.

Run from the repo root:
    PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
        scripts/vertical_plane_manipulation/plan_cases_per_contact.py <coupling> case[:segments] ...
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from cases import Case, all_cases
from planning_through_contact.planning.planar import vertical_plane_manipulation_per_contact
from planning_through_contact.planning.planar.vertical_plane_manipulation_per_contact import (
    Coupling,
    plan,
)

COUPLINGS = {
    "linear": Coupling(second_moments=False, pairs_with_table_states=False),
    "second_moments": Coupling(second_moments=True, pairs_with_table_states=False),
    "pairs": Coupling(second_moments=False, pairs_with_table_states=True),
    "pairs_second_moments": Coupling(second_moments=True, pairs_with_table_states=True),
    "pairs_with_table_program": Coupling(
        second_moments=False, pairs_with_table_states=True, pairs_hold_table_program=True
    ),
    "pairs_with_table_program_tie_across_segments": Coupling(
        second_moments=False,
        pairs_with_table_states=True,
        pairs_hold_table_program=True,
        tie_second_moments_across_segments=True,
    ),
    "sets_per_table_and_wall_state": Coupling(
        second_moments=False,
        pairs_with_table_states=True,
        pairs_hold_table_program=True,
        tie_second_moments_across_segments=True,
        sets_per_table_and_wall_state=True,
    ),
    "pairs_with_table_program_second_moments": Coupling(
        second_moments=True, pairs_with_table_states=True, pairs_hold_table_program=True
    ),
}
ALLOW_SLIDING = True
NUM_SAMPLED_PATHS = 100
NUM_KNOT_POINTS_PER_SEGMENT = 3
NUM_MOSEK_THREADS = 2
OUTPUT_ROOT = Path("SCRIPT_OUTPUTS/vertical_plane_manipulation_per_contact")


def main() -> None:
    coupling_name, names = sys.argv[1], sys.argv[2:]
    coupling = COUPLINGS[coupling_name]
    cases = [with_num_segments(name) for name in names]
    output_dir = OUTPUT_ROOT / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{coupling_name}"
    output_dir.mkdir(parents=True)
    print(f"Output folder: {output_dir}", flush=True)
    entries = []
    for case in cases:
        print(f"{case.name}, {coupling_name}:", flush=True)
        vertical_plane_manipulation_per_contact._MISSED_TIES.clear()
        result = plan(
            case.problem,
            len(case.object_states),
            NUM_KNOT_POINTS_PER_SEGMENT,
            case.initial_pose,
            case.initial_finger_positions,
            case.target_pose,
            ALLOW_SLIDING,
            coupling,
            NUM_SAMPLED_PATHS,
            NUM_MOSEK_THREADS,
        )
        print(f"  ties left out: {dict(vertical_plane_manipulation_per_contact._MISSED_TIES)}")
        for c in result.candidates:
            print(
                f"  {'largest flow' if c.is_largest_flow else 'sampled'}: restriction "
                f"success={c.restriction.success} L={c.restriction.cost:.4g} | SNOPT "
                f"success={c.rounded.success} U={c.rounded.cost:.4g} | object "
                f"{[s.name() for s in c.object_states]} | fingers "
                f"{[[f.name() for f in s] for s in c.finger_states]}",
                flush=True,
            )
        best = result.best
        num_rounded = sum(c.rounded.success for c in result.candidates)
        print(
            f"  best: success={best.rounded.success} U={best.rounded.cost:.4g}, "
            f"{num_rounded} of {len(result.candidates)} sequences rounded",
            flush=True,
        )
        entries.append(
            {
                "name": case.name,
                "coupling": coupling_name,
                "L": _finite_or_none(result.relaxed_cost),
                "mosek_success": result.relaxed_success,
                "mosek_time": result.relaxed_mosek_time,
                "build_wall_time": result.graph_build_wall_time,
                "num_sets_per_segment": result.num_sets_per_segment,
                "best_U": _finite_or_none(best.rounded.cost) if best.rounded.success else None,
                "num_rounded": int(num_rounded),
                "num_candidates": len(result.candidates),
                "candidates": [
                    {
                        "largest_flow": c.is_largest_flow,
                        "object_states": [s.name() for s in c.object_states],
                        "finger_states": [[f.name() for f in s] for s in c.finger_states],
                        "restriction_cost": _finite_or_none(c.restriction.cost),
                        "rounded_success": c.rounded.success,
                        "rounded_cost": _finite_or_none(c.rounded.cost),
                    }
                    for c in result.candidates
                ],
            }
        )
    (output_dir / "run.json").write_text(json.dumps(entries, indent=1))
    print(f"Wrote {output_dir / 'run.json'}")


def with_num_segments(name: str) -> Case:
    """Returns the case of name "case" or "case:num_segments", in the second form with its object
    states cut or extended by repeating the last one to num_segments, which sets the number of
    segments of the graph."""
    case_name, _, num_segments = name.partition(":")
    matches = [case for case in all_cases() if case.name == case_name]
    if not matches:
        raise ValueError(f"Unknown case {case_name}.")
    case = matches[0]
    if not num_segments:
        return case
    k = int(num_segments)
    states = (case.object_states + [case.object_states[-1]] * k)[:k]
    fingers = (case.finger_states + [case.finger_states[-1]] * k)[:k]
    return case._replace(name=f"{case.name}_{k}_segments", object_states=states, finger_states=fingers)


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


if __name__ == "__main__":
    main()
