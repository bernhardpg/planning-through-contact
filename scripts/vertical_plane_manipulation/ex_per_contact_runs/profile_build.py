"""Builds the per-contact graph program of a case with a given number of segments, without the final
solve, and prints the sets built per segment, the number and time of MOSEK feasibility checks, and
the top functions of a cProfile by cumulative time.

Usage (from ex_per_contact): PYTHONPATH=.:scripts/vertical_plane_manipulation .venv/bin/python \
    ../ex_per_contact_runs/profile_build.py <coupling> <case> <num_segments>
"""
import cProfile
import signal
import pstats
import sys
import time

from cases import all_cases
from plan_cases_per_contact import COUPLINGS
from planning_through_contact.planning.planar import vertical_plane_manipulation_per_contact as m

coupling, name, num_segments = COUPLINGS[sys.argv[1]], sys.argv[2], int(sys.argv[3])
case = [c for c in all_cases() if c.name == name][0]
checks = {"count": 0, "time": 0.0}
real_is_infeasible = m.is_infeasible


def counted_is_infeasible(prog, options):
    start = time.time()
    result = real_is_infeasible(prog, options)
    checks["count"] += 1
    checks["time"] += time.time() - start
    return result


m.is_infeasible = counted_is_infeasible
real_sets = m._add_table_and_wall_sets


def counted_sets(*args, **kwargs):
    counts = real_sets(*args, **kwargs)
    print(f"table-and-wall sets and triples per segment: {counts}", flush=True)
    return counts


m._add_table_and_wall_sets = counted_sets


class StopBeforeSolve(Exception):
    pass


class NoSolve:
    id = staticmethod(m.MosekSolver.id)

    def Solve(self, prog, solver_options=None):
        print(f"program: {prog.num_vars()} variables, {len(prog.GetAllConstraints())} constraint "
              f"bindings, {len(prog.positive_semidefinite_constraints())} PSD", flush=True)
        raise StopBeforeSolve


m.MosekSolver = type("MosekSolverWithoutSolve", (), {"id": staticmethod(NoSolve.id), "__new__": lambda cls: NoSolve()})
case = case._replace(object_states=case.object_states[:num_segments], finger_states=case.finger_states[:num_segments])
def stop(signum, frame):
    raise StopBeforeSolve


signal.signal(signal.SIGALRM, stop)
signal.alarm(int(sys.argv[4]) if len(sys.argv) > 4 else 300)
profile = cProfile.Profile()
start = time.time()
profile.enable()
try:
    m.plan(case.problem, num_segments, 3, case.initial_pose, case.initial_finger_positions,
           case.target_pose, True, coupling, 0, 1)
except StopBeforeSolve:
    print("stopped", flush=True)
profile.disable()
print(f"build {time.time() - start:.1f}s, MOSEK checks {checks['count']} taking {checks['time']:.1f}s")
pstats.Stats(profile).sort_stats("cumulative").print_stats(18)
