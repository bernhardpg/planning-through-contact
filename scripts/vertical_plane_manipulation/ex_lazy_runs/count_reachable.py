import sys, time
import cases
import planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded as m
for name in sys.argv[1:]:
    case = next(c for c in cases.all_cases() + cases.three_finger_cases() if c.name == name)
    p, n, T = case.problem, 3, len(case.object_states)
    init, target = m._pose_values(case.initial_pose), m._pose_values(case.target_pose)
    states = m._graph_states(p, n, init, case.initial_finger_positions, target, True)
    on_paths = m._object_vertices_on_paths(p, states, T, True, lambda s, o: True)
    t = time.time()
    kept = m._reachable_object_vertices(p, states, T, n, init, target, True, 2)
    print(name, "on paths", [len(v) for v in on_paths], "reachable", [len(set(v) & k) for v, k in zip(on_paths, kept)], f"{time.time()-t:.0f} s", flush=True)
