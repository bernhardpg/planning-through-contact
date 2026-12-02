"""Step 2: the chain of relaxations on both sequences.

For each variant it prints L, the gap to U, MOSEK's status and reported time, the largest row
violation of MOSEK's solution, the largest violation of a relaxation row at the rank-one lifts of
SNOPT's feasible solutions of step 1 (0 up to SNOPT's tolerance when the variant is valid), and the
standard deviation of the finger's position along the top face in the first pivot segment.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/step2_chain.py <step 1 folder> [variant ...]
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from relaxation_variants import RelaxationOptions
from study import KNOWN_U, SEQUENCES, build, relaxation_violation_at, solve_relaxation

AFFINE = RelaxationOptions(affine_quadratic_products=True)
ALL = RelaxationOptions(all_inequality_products=True)
BOTH = RelaxationOptions(affine_quadratic_products=True, all_inequality_products=True)
VARIANTS = {
    "pairs": ("pairs", RelaxationOptions()),
    "pairs, all inequality products": ("pairs", ALL),
    "pairs, affine quadratic products": ("pairs", AFFINE),
    "pairs+boundary": ("pairs+boundary", RelaxationOptions()),
    "pairs+boundary, affine quadratic products": ("pairs+boundary", AFFINE),
    "instant pairs": ("instant_pairs", RelaxationOptions()),
    "instant pairs, affine quadratic products": ("instant_pairs", AFFINE),
    "instant triples": ("instant_triples", RelaxationOptions()),
    "instant triples, affine quadratic products": ("instant_triples", AFFINE),
    "segments": ("segments", RelaxationOptions()),
    "segments, affine quadratic products": ("segments", AFFINE),
    "segment pairs": ("segment_pairs", RelaxationOptions()),
    "segment pairs, affine quadratic products": ("segment_pairs", AFFINE),
    "segment pairs, affine and all inequality products": ("segment_pairs", BOTH),
    "last 2 segments": ("last_segments_2", RelaxationOptions()),
    "last 2 segments, affine quadratic products": ("last_segments_2", AFFINE),
    "last 3 segments": ("last_segments_3", RelaxationOptions()),
    "last 3 segments, affine quadratic products": ("last_segments_3", AFFINE),
    "one matrix, affine quadratic products": ("all", AFFINE),
    "target, finger positions and forces": ("target_finger_forces", RelaxationOptions()),
    "target, finger positions and forces, affine quadratic products": ("target_finger_forces", AFFINE),
    "segment triples": ("segment_triples", RelaxationOptions()),
    "segment triples, affine quadratic products": ("segment_triples", AFFINE),
    "segment triples, affine quadratic inequalities only": (
        "segment_triples", RelaxationOptions(affine_quadratic_products=True, affine_quadratic_equalities=False)
    ),
    "segment triples, all inequality products": ("segment_triples", ALL),
}
NUM_VALIDITY_POINTS = 10


def main() -> None:
    step1 = Path(sys.argv[1])
    names = sys.argv[2:] or list(VARIANTS)
    out = Path("SCRIPT_OUTPUTS/gap_study/step2") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    print(f"Output folder: {out}")
    rows = []
    for sequence in SEQUENCES:
        program = build(sequence)
        feasible = np.load(step1 / f"{sequence}_snopt.npz")["xs"][:NUM_VALIDITY_POINTS]
        x0_first_pivot = program.segments[2][1][0, 0][0]
        for name in names:
            scheme, options = VARIANTS[name]
            r = solve_relaxation(program, scheme, options)
            validity = max(relaxation_violation_at(r, x) for x in feasible)
            mean = r.result.GetSolution(x0_first_pivot)
            std = np.sqrt(max(r.moments.second_moment(r.result, x0_first_pivot, x0_first_pivot) - mean**2, 0))
            gap = (KNOWN_U[sequence] - r.cost) / KNOWN_U[sequence]
            row = dict(
                sequence=sequence, variant=name, L=r.cost, gap=gap, status=r.status, mosek_time=r.mosek_time,
                build_time=r.build_time, row_violation=r.primal_violation, validity_violation=validity,
                finger_std=std, num_rows=r.relaxation.num_vars(),
            )
            rows.append(row)
            print(
                f"{sequence:12s} {name:52s} L={r.cost:8.4f} gap={100 * gap:5.1f}% {r.status:28s} "
                f"mosek={r.mosek_time:.3f}s build={r.build_time:.1f}s viol={r.primal_violation:.0e} "
                f"valid={validity:.0e} std(x)={std:.3f} vars={r.relaxation.num_vars()}",
                flush=True,
            )
    (out / "chain.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
