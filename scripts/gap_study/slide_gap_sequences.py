"""The fixed sequences of the slide-plus-pivot variants 4 and 7 of pivot_two_fingers: the best
rounded sequence and the sequence of largest flow of the graph. Exploratory and unreviewed.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/slide_gap_sequences.py <variant index> <labels, comma separated> <scheme> [<scheme> ...]

scheme is a scheme of study.groups, with "+products" for the products of the quadratic
inequalities that are affine on a group's affine set with the linear inequalities on the fingers'
positions and forces, in every group.
"""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import study
from cases import _contact, _flat, _free, _pivot
from planning_through_contact.planning.planar.vertical_plane_manipulation import _build_state_sequence_program
from relaxation_variants import RelaxationOptions
from solve_cases import _pose_values

study.NUM_MOSEK_THREADS = 2
VARIANTS_FILE = Path(__file__).resolve().parents[3] / "job2" / "plan_case_variants.py"

SEQUENCES = {
    4: {
        "best": (
            [_flat(3), _flat(3, 1), _pivot(0), _pivot(0), _pivot(0)],
            [(_free(2), _free(1)), (_contact(2), _free(1)), (_contact(2), _contact(1)), (_contact(2), _free(1)), (_contact(2), _contact(1))],
        ),
        "largest flow": (
            [_flat(3), _pivot(0), _pivot(0), _pivot(0), _pivot(0)],
            [(_free(2), _free(1)), (_contact(2), _contact(1)), (_contact(2), _free(1)), (_contact(2), _free(1)), (_contact(2), _contact(1))],
        ),
    },
    7: {
        "best": (
            [_flat(3), _flat(3, -1), _pivot(3), _pivot(3), _pivot(3)],
            [(_free(0), _free(1)), (_contact(0), _free(1)), (_contact(0), _contact(1)), (_contact(0), _free(1)), (_contact(0), _contact(1))],
        ),
        "largest flow": (
            [_flat(3), _pivot(3), _pivot(3), _pivot(3), _pivot(3)],
            [(_free(0), _free(1)), (_contact(0), _contact(1)), (_contact(0), _free(1)), (_contact(0), _free(1)), (_contact(0), _contact(1))],
        ),
    },
}


def load_variants():
    spec = importlib.util.spec_from_file_location("variants", str(VARIANTS_FILE))
    module = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = ["x", "--list"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(module)
    except SystemExit:
        pass
    sys.argv = argv
    return module.variants


def build(case, object_states, finger_states) -> study.Program:
    prog, segments, entries = _build_state_sequence_program(
        case.problem, object_states, finger_states, study.N,
        _pose_values(case.initial_pose), case.initial_finger_positions, _pose_values(case.target_pose),
    )
    return study.Program(prog, segments, entries)


def main() -> None:
    index = int(sys.argv[1])
    labels = sys.argv[2].split(",")
    schemes = sys.argv[3:]
    case = load_variants()[index]
    for label in labels:
        object_states, finger_states = SEQUENCES[index][label]
        program = build(case, object_states, finger_states)
        for scheme in schemes:
            options = RelaxationOptions()
            base = scheme
            if scheme.endswith("+products"):
                base = scheme[: -len("+products")]
                options = RelaxationOptions(
                    affine_quadratic_products=True, affine_quadratic_equalities=False,
                    affine_times_affine=False, affine_times_linear="fingers",
                )
            try:
                r = study.solve_relaxation(program, base, options)
            except TypeError:
                # make_relaxation returns a program alone when the linear equalities have no solution
                print(f"variant {index} {label:12s} {scheme:26s} infeasible: the linear equalities have no solution", flush=True)
                continue
            print(
                f"variant {index} {label:12s} {scheme:26s} L={r.cost:9.4f} {r.status:26s} "
                f"mosek={r.mosek_time:6.2f}s build={r.build_time:5.1f}s viol={r.primal_violation:.0e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
