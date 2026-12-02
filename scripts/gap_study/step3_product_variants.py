"""Step 3: which affine quadratic products keep the gain of one moment matrix per two consecutive
segments, on both fixed sequences. Exploratory and unreviewed.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/step3_product_variants.py <step 1 folder>
"""
import sys

import numpy as np

import study
from relaxation_variants import RelaxationOptions
from study import KNOWN_U, SEQUENCES, build, groups, relaxation_violation_at, solve_relaxation

study.NUM_MOSEK_THREADS = 4
R = RelaxationOptions
VARIANTS = {
    "no products": R(),
    "all (study)": R(affine_quadratic_products=True),
    "all, only in two-segment groups": R(affine_quadratic_products=True, affine_product_groups="pair"),
    "no equalities": R(affine_quadratic_products=True, affine_quadratic_equalities=False),
    "only equalities": R(affine_quadratic_products=True, affine_times_affine=False, affine_times_linear="none"),
    "ineq x linear, no aff x aff, no eq": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False
    ),
    "ineq x finger linear, no eq": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False,
        affine_times_linear="finger",
    ),
    "ineq x finger force linear, no eq": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False,
        affine_times_linear="finger_forces",
    ),
    "ineq x finger force linear, no eq, two-segment groups": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False,
        affine_times_linear="finger_forces", affine_product_groups="pair",
    ),
    "ineq x table force linear, no eq": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False,
        affine_times_linear="table_forces",
    ),
    "ineq x finger and table force linear, no eq": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False,
        affine_times_linear="forces",
    ),
    "ineq x pose linear, no eq": R(
        affine_quadratic_products=True, affine_quadratic_equalities=False, affine_times_affine=False,
        affine_times_linear="pose",
    ),
}


def main() -> None:
    step1 = sys.argv[1]
    names = sys.argv[2:] or list(VARIANTS)
    for sequence in SEQUENCES:
        program = build(sequence)
        feasible = np.load(f"{step1}/{sequence}_snopt.npz")["xs"][:10]
        _, pair_groups = groups(program, "segment_pairs")
        for name in names:
            options = VARIANTS[name]
            if options.affine_product_groups == "pair":
                options = options._replace(affine_product_groups=pair_groups)
            r = solve_relaxation(program, "segment_pairs", options)
            validity = max(relaxation_violation_at(r, x) for x in feasible)
            gap = (KNOWN_U[sequence] - r.cost) / KNOWN_U[sequence]
            num_rows = sum(
                b.evaluator().num_constraints()
                for b in list(r.relaxation.linear_constraints()) + list(r.relaxation.linear_equality_constraints())
            )
            print(
                f"{sequence:12s} {name:55s} L={r.cost:8.4f} gap={100 * gap:5.1f}% {r.status:24s} "
                f"mosek={r.mosek_time:.3f}s build={r.build_time:.1f}s rows={num_rows} viol={r.primal_violation:.0e} "
                f"valid={validity:.0e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
