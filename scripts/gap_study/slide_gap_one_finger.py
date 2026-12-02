"""Plans pivot_one_finger with the target shifted along x by each of sys.argv[2:] (in metres), with
and without the sets over two consecutive segments. sys.argv[1] is "base", "consecutive" or "both".
Exploratory and unreviewed.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/slide_gap_one_finger.py both 0.012 0.0
"""
import sys
import time

from cases import all_cases
from planning_through_contact.geometry.planar.planar_pose import PlanarPose
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded import plan

THREADS = 2


def main() -> None:
    settings = {"base": [False], "consecutive": [True], "both": [False, True]}[sys.argv[1]]
    base = next(c for c in all_cases() if c.name == "pivot_one_finger")
    for shift in [float(s) for s in sys.argv[2:]]:
        target = PlanarPose(base.target_pose.x + shift, base.target_pose.y, base.target_pose.theta)
        for consecutive in settings:
            start = time.time()
            result = plan(
                base.problem, len(base.object_states), 3, base.initial_pose,
                base.initial_finger_positions, target, allow_sliding=True,
                relaxation_method=RelaxationMethod.EQUALITY_COORDINATES, pairwise_coupling=True,
                contact_face_sets=False, num_sampled_paths=10, num_mosek_threads=THREADS,
                consecutive_segment_sets=consecutive,
            )
            best = result.best
            print(
                f"shift {shift:+.3f} consecutive={consecutive}: L={result.relaxed_cost:.4g} "
                f"success={result.relaxed_success} mosek={result.relaxed_mosek_time:.1f}s "
                f"build={result.graph_build_wall_time:.1f}s wall={time.time() - start:.0f}s "
                f"best U={best.rounded.cost:.4g} ({best.rounded.success}) "
                f"object {[s.name() for s in best.object_states]}",
                flush=True,
            )
            for c in result.candidates:
                print(
                    f"    restriction L={c.restriction.cost:.4g} U={c.rounded.cost:.4g} "
                    f"object {[s.name() for s in c.object_states]} fingers "
                    f"{[[f.name() for f in s] for s in c.finger_states]}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
