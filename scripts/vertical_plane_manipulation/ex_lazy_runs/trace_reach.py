import numpy as np
import cases
import planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded as m
from pydrake.solvers import MosekSolver
np.set_printoptions(precision=6, suppress=True)
case = next(c for c in cases.all_cases() if c.name == "pick_up_card")
p, n, T = case.problem, 3, len(case.object_states)
init, target = m._pose_values(case.initial_pose), m._pose_values(case.target_pose)
states = m._graph_states(p, n, init, case.initial_finger_positions, target, True)
orig_solve = MosekSolver.Solve
log = []
def solve(self, prog, *a, **k):
    r = orig_solve(self, prog, *a, **k)
    log.append((r.get_solution_result(), r.get_optimal_cost() if r.is_success() else None))
    return r
MosekSolver.Solve = solve
orig_box = m._reachable_object_vertices
# trace by wrapping _object_program_with_free_fingers calls is not enough, so patch pose_box via instrumenting next_boxes: rerun with a hook
import inspect
src = inspect.getsource(m._reachable_object_vertices)
src = src.replace("        return lower, upper\n", "        if o.name() == 'overhang_3_slide+':\n            print('seg', segment, 'k', k, 'first', first, 'last', last, '->', lower, upper)\n        return lower, upper\n")
src = src.replace("                        return None\n", "                        if o.name() == 'overhang_3_slide+':\n                            print('seg', segment, 'k', k, 'first', first, 'last', last, '-> infeasible')\n                        return None\n")
ns = dict(vars(m))
exec(src, ns)
ns["_reachable_object_vertices"](p, states, T, n, init, target, True, 2)
