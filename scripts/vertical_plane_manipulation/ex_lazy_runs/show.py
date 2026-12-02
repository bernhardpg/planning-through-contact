import json, sys
for line in sys.stdin:
    if line.startswith("SUMMARY "):
        s = json.loads(line[8:])
        print(s["case"], s["options"], "wall %.0f s" % s["wall_time"])
        for i, r in enumerate(s["rounds"]):
            print(f"  round {i}: vertices {r['num_vertices']} sets {r['num_contact_face_sets']} L {r['relaxed_cost']:.4f} ok {r['relaxed_success']} mosek {r['relaxed_mosek_time']:.1f} s build {r['graph_build_wall_time']:.1f} s left-out {r['max_left_out_weight']:.2g} rounded {r['num_rounded']}/{r['num_candidates']} U {r['best_rounded_cost']:.4f} pruned {r["num_pruned_vertices"]} in {r.get("pruning_wall_time", 0):.0f} s mem {r['peak_memory']/1e9:.2f} GB")
    elif "real" in line or "peak memory" in line or "Error" in line or "Traceback" in line or line.startswith("  File"):
        print(line.rstrip())
