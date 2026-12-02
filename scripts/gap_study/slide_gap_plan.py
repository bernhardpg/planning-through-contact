"""Plans pivot_two_fingers variants (indices from plan_case_variants.py) or standard cases (by
name) as plan_cases_with_graph does, with or without corner_moment_ties and cut_paths_without_sliding_or_lifting, and prints L, MOSEK's
status and time, the build time and the rounded candidates. Exploratory and unreviewed.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/slide_gap_plan.py <base|ties|cut|ties+cut> <variant index or case name> ...
"""
import resource
import sys
import time

from cases import all_cases
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import plan
from slide_gap_sequences import load_variants

THREADS = 2


def main() -> None:
    ties, cut = {"base": (False, False), "ties": (True, False), "cut": (False, True), "ties+cut": (True, True)}[sys.argv[1]]
    variants = load_variants()
    standard = {c.name: c for c in all_cases()}
    for name in sys.argv[2:]:
        case = variants[int(name)] if name.isdigit() else standard[name]
        start = time.time()
        result = plan(
            case.problem, len(case.object_states), 3, case.initial_pose,
            case.initial_finger_positions, case.target_pose, allow_sliding=True,
            relaxation_method=RelaxationMethod.EQUALITY_COORDINATES, pairwise_coupling=True,
            contact_face_sets=case.problem.num_fingers >= 2, num_sampled_paths=10,
            num_mosek_threads=THREADS, corner_moment_ties=ties,
            cut_paths_without_sliding_or_lifting=cut,
        )
        rounded = [c for c in result.candidates if c.rounded.success]
        best_u = min((c.rounded.cost for c in rounded), default=float("inf"))
        gap = (best_u - result.relaxed_cost) / best_u
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
        print(
            f"{case.name} {sys.argv[1]}: L={result.relaxed_cost:.4g} success={result.relaxed_success} "
            f"mosek={result.relaxed_mosek_time:.1f}s build={result.graph_build_wall_time:.1f}s "
            f"wall={time.time() - start:.0f}s peak memory={memory:.1f} GB best U={best_u:.4g} "
            f"gap={100 * gap:.1f}% rounded {len(rounded)} of {len(result.candidates)}",
            flush=True,
        )
        for c in result.candidates:
            print(
                f"    restriction L={c.restriction.cost:.4g} U={c.rounded.cost:.4g} "
                f"object {[s.name() for s in c.object_states]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
