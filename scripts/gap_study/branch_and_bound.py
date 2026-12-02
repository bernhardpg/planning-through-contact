"""Branch-and-bound over the box's states in the graph of plan(), with the settings of
slide_gap_plan.py and cut_paths_without_sliding_or_lifting. Exploratory and unreviewed.

A node is a set of restrictions, each saying that a vertex (segment s, state σ) of the box's graph,
or of a finger's graph, is used or not used. The flow into a vertex is the sum of the flows φₑ of
its incoming edges. A used vertex gets flow 1, a vertex not used gets flow 0. The program is built
once, with a linear constraint 0 ≤ Σ φₑ ≤ 1 per vertex, and each node only changes the bounds of
these constraints before MOSEK solves the program again.

Argument that a node's value L_node is below the cost of every plan in its branch. A plan is a path
through each graph, one vertex per segment. Its lift into the relaxation gives every edge on the
paths flow 1 and every other edge flow 0, and meets every constraint of the graph, as plan()'s
docstring argues. So in the lift each vertex has flow 1 if the plan uses it and 0 otherwise. A plan
in the branch uses every vertex marked used and none marked not used, so its lift meets the node's
bounds, and the node's program has a point of the plan's cost. Any flow into a vertex in a lift is
0 or 1, so 0 ≤ Σ φₑ ≤ 1 cuts no plan.

Argument that the branches cover every plan. The children of a node add, for one vertex, used to
one child and not used to the other. Every plan of the node uses the vertex or does not, so it is
in one child. By induction, every plan is in a leaf or in a pruned node.

Pruning. A node whose L_node ≥ U holds no plan cheaper than the best plan found, so it is dropped.
A node whose program MOSEK reports infeasible holds no plan. The global lower bound is the minimum,
over the nodes not yet solved, of their parent's L_node, and over the leaves that cannot be
branched further, of their L_node.

Branching. When the box's vertex flows are all 0 or 1, the flow follows one sequence of the box's
states, since each segment then has one vertex of flow 1. Otherwise the node branches on the box's
vertex whose flow is closest to 0.5. With all box flows 0 or 1, it branches on the fingers'
vertices in the same way, and if those are all 0 or 1 too, the node is a leaf. Its gap is then the
gap of the relaxation of one sequence of states.

Rounding. Each node rounds the sequence of largest pair weight and up to NUM_SAMPLED_PATHS sampled
ones, as plan() does, skipping sequences rounded at earlier nodes. A plan whose SNOPT solve
succeeds updates U.

Nodes are solved in order of their parent's L_node, the lowest first. The loop stops when
(U − global L) / U < GAP_TOLERANCE, no node is left, or a node or time limit is reached.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/branch_and_bound.py <output folder> <max nodes> <max seconds> \
        <variant index or case name>
"""
import heapq
import json
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pydrake.solvers import MathematicalProgram, MosekSolver, SolutionResult, SolverOptions

from cases import all_cases
from planning_through_contact.planning.planar import vertical_plane_manipulation_time_expanded as te
from planning_through_contact.planning.planar.vertical_plane_manipulation import RelaxationMethod
from slide_gap_sequences import load_variants

N = 3
THREADS = 2
NUM_SAMPLED_PATHS = 5
GAP_TOLERANCE = 0.01
# A vertex flow within this distance of 0 or 1 counts as 0 or 1.
INTEGRAL_TOL = 1e-3


class Vertex(NamedTuple):
    """Vertex (segment, state) of graph g, where g = 0 is the box's graph and g = 1 + j finger j's."""

    graph: int
    segment: int
    state: object

    def label(self) -> str:
        owner = "box" if self.graph == 0 else f"finger {self.graph - 1}"
        return f"{owner} segment {self.segment} {self.state.name()}"


class Node(NamedTuple):
    """A node: its restrictions, as a dict from a vertex to 1 (used) or 0 (not used), the L_node of
    its parent, its depth and its id."""

    restrictions: dict
    parent_bound: float
    depth: int
    id: int


def build(case):
    """Builds plan()'s program for the case and adds 0 ≤ Σ φₑ ≤ 1 for every vertex of every graph.
    Returns the program, the object's edges, each finger's edges, the pairs, and the constraint of
    each vertex with the flow's expression."""
    prog = MathematicalProgram()
    num_segments = len(case.object_states)
    initial, target = te._pose_values(case.initial_pose), te._pose_values(case.target_pose)
    object_edges, finger_graphs, pairs = te._add_graphs(
        prog, case.problem, num_segments, N, initial, case.initial_finger_positions, target,
        True, RelaxationMethod.EQUALITY_COORDINATES, True, case.problem.num_fingers >= 2, False,
        THREADS,
    )
    te._add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, N)
    has_cut = te._every_plan_slides_or_lifts(case.problem, num_segments, initial, target)
    if has_cut:
        te._add_cut_on_paths_without_sliding_or_lifting(prog, object_edges)
    incoming: dict[Vertex, list] = {}
    for g, edges in enumerate([object_edges] + finger_graphs):
        for e in edges:
            if e.v is not None:
                incoming.setdefault(Vertex(g, e.v.segment, e.v.state), []).append(e.phi)
    vertex_flows = {}
    for vertex, phis in incoming.items():
        flow = sum(phis)
        vertex_flows[vertex] = (prog.AddLinearConstraint(flow, 0, 1), flow)
    return prog, object_edges, finger_graphs, pairs, vertex_flows, has_cut


def solve_node(prog, vertex_flows, restrictions, options):
    for vertex, (binding, _) in vertex_flows.items():
        value = restrictions.get(vertex)
        lower, upper = (0.0, 1.0) if value is None else (float(value), float(value))
        binding.evaluator().set_bounds(np.array([lower]), np.array([upper]))
    return MosekSolver().Solve(prog, solver_options=options)


def vertex_to_branch(result, vertex_flows, restrictions) -> tuple[Vertex | None, dict]:
    """Returns the vertex of the box's graph whose flow is closest to 0.5, or of a finger's graph if
    every box flow is 0 or 1, or None if every flow is 0 or 1. Also returns every vertex's flow."""
    flows = {v: result.GetSolution(expr).Evaluate() for v, (_, expr) in vertex_flows.items()}
    for graphs in ([0], sorted({v.graph for v in flows} - {0})):
        fractional = {
            v: abs(f - 0.5)
            for v, f in flows.items()
            if v.graph in graphs and v not in restrictions and INTEGRAL_TOL < f < 1 - INTEGRAL_TOL
        }
        if fractional:
            return min(fractional, key=fractional.get), flows
    return None, flows


def run(case, output_dir: Path, max_nodes: int, max_seconds: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    prog, object_edges, finger_graphs, pairs, vertex_flows, has_cut = build(case)
    build_time = time.time() - start
    print(f"{case.name}: build {build_time:.0f}s, cut added: {has_cut}, "
          f"{len(vertex_flows)} vertices", flush=True)
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", THREADS)
    upper_bound, best = np.inf, None
    rounded: set = set()
    open_nodes: list = []
    heapq.heappush(open_nodes, (-np.inf, 0, Node({}, -np.inf, 0, 0)))
    leaves: list[float] = []
    history = []
    next_id, mosek_time = 1, 0.0

    def global_lower_bound() -> float:
        bounds = [b for b, _, _ in open_nodes] + leaves
        return min(bounds) if bounds else upper_bound

    while open_nodes and len(history) < max_nodes and time.time() - start < max_seconds:
        _, _, node = heapq.heappop(open_nodes)
        if node.parent_bound >= upper_bound:
            continue
        node_start = time.time()
        result = solve_node(prog, vertex_flows, node.restrictions, options)
        node_mosek = result.get_solver_details().optimizer_time
        mosek_time += node_mosek
        status = result.get_solution_result()
        record = {
            "node": node.id, "depth": node.depth,
            "restrictions": [f"{v.label()} = {u}" for v, u in node.restrictions.items()],
            "status": str(status), "mosek_time": node_mosek,
        }
        branch_vertex = None
        if status in (SolutionResult.kInfeasibleConstraints, SolutionResult.kInfeasibleOrUnbounded):
            record["outcome"] = "infeasible"
        elif not result.is_success():
            # NOTE: MOSEK's value is not a bound here, so the node keeps its parent's bound and is
            # not branched.
            leaves.append(node.parent_bound)
            record["outcome"] = "not solved, kept with its parent's bound"
        else:
            node_bound = result.get_optimal_cost()
            record["L_node"] = node_bound
            paths = te._paths_from_pair_weights(
                object_edges, finger_graphs, pairs, result, NUM_SAMPLED_PATHS
            )
            for object_path, finger_paths in paths:
                key = te._state_sequences(object_path, finger_paths)
                if key in rounded:
                    continue
                rounded.add(key)
                try:
                    candidate = te._round_path(
                        case.problem, result, object_path, finger_paths, False, N,
                        case.initial_pose, case.initial_finger_positions, case.target_pose,
                        THREADS,
                    )
                except np.linalg.LinAlgError as error:
                    # NOTE: On variant 5, building one restriction stopped with "SVD did not
                    # converge". Such a sequence is skipped. It changes no bound.
                    print(f"    rounding skipped: {error}", flush=True)
                    continue
                if candidate.rounded.success and candidate.rounded.cost < upper_bound:
                    upper_bound, best = candidate.rounded.cost, candidate
            if node_bound >= upper_bound:
                record["outcome"] = "pruned"
            else:
                branch_vertex, flows = vertex_to_branch(result, vertex_flows, node.restrictions)
                if branch_vertex is None:
                    leaves.append(node_bound)
                    record["outcome"] = "leaf: every flow is 0 or 1"
                else:
                    record["outcome"] = f"branch on {branch_vertex.label()} (flow {flows[branch_vertex]:.3f})"
                    for value in (1, 0):
                        child = Node({**node.restrictions, branch_vertex: value}, node_bound,
                                     node.depth + 1, next_id)
                        heapq.heappush(open_nodes, (node_bound, next_id, child))
                        next_id += 1
        open_nodes = [entry for entry in open_nodes if entry[0] < upper_bound]
        heapq.heapify(open_nodes)
        leaves = [b for b in leaves if b < upper_bound]
        lower_bound = global_lower_bound()
        record.update(U=upper_bound, global_L=lower_bound, open=len(open_nodes),
                      node_wall_time=time.time() - node_start, wall_time=time.time() - start)
        history.append(record)
        gap = (upper_bound - lower_bound) / upper_bound if np.isfinite(upper_bound) else np.inf
        print(f"  node {node.id} depth {node.depth}: L_node={record.get('L_node', float('nan')):.4g} "
              f"mosek={node_mosek:.1f}s {record['outcome']} | U={upper_bound:.4g} "
              f"global L={lower_bound:.4g} gap={100 * gap:.1f}% open={len(open_nodes)} "
              f"wall={time.time() - start:.0f}s", flush=True)
        if gap < GAP_TOLERANCE:
            break
    lower_bound = global_lower_bound()
    summary = {
        "case": case.name, "cut": has_cut, "build_time": build_time, "nodes": len(history),
        "mosek_time": mosek_time, "wall_time": time.time() - start, "U": upper_bound,
        "global_L": lower_bound,
        "gap": (upper_bound - lower_bound) / upper_bound if np.isfinite(upper_bound) else None,
        "best_object_states": None if best is None else [s.name() for s in best.object_states],
        "best_finger_states": None if best is None else [
            [f.name() for f in fs] for fs in best.finger_states
        ],
        "history": history,
    }
    (output_dir / f"{case.name}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"{case.name}: nodes {len(history)} U={upper_bound:.4g} global L={lower_bound:.4g} "
          f"gap={summary['gap']} mosek={mosek_time:.0f}s wall={summary['wall_time']:.0f}s "
          f"best {summary['best_object_states']}", flush=True)


def main() -> None:
    output_dir, max_nodes, max_seconds = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    variants = load_variants()
    standard = {c.name: c for c in all_cases()}
    for name in sys.argv[4:]:
        case = variants[int(name)] if name.isdigit() else standard[name]
        run(case, output_dir, max_nodes, max_seconds)


if __name__ == "__main__":
    main()
