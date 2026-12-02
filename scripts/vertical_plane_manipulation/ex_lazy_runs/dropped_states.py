import sys
import cases
import planning_through_contact.planning.planar.vertical_plane_manipulation_time_expanded as m
case = next(c for c in cases.all_cases() if c.name == sys.argv[1])
p, n, T = case.problem, 3, len(case.object_states)
init, target = m._pose_values(case.initial_pose), m._pose_values(case.target_pose)
states = m._graph_states(p, n, init, case.initial_finger_positions, target, True)
on_paths = m._object_vertices_on_paths(p, states, T, True, lambda s, o: True)
kept = m._reachable_object_vertices(p, states, T, n, init, target, True, 2)
for s in range(T):
    print(s, [o.name() for o in on_paths[s] if o not in kept[s]][:40])
print("hand-picked", [o.name() for o in case.object_states])
print("hand-picked kept", all(o in k for o, k in zip(case.object_states, kept)))
