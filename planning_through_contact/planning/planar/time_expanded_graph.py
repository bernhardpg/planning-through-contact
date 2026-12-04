"""The GCS relaxation of a time-expanded graph of states, added to a larger convex program.

A time-expanded graph has one vertex per segment s = 0, …, T − 1 and state σ. Each state has a
convex set X_σ, the feasible set of a convex program over that state's variables in one segment.
An edge goes from (s, σ) to (s + 1, σ′) when σ′ is a possible next state of σ. Source edges enter
the given initial states of segment 0, and target edges leave the given final states of segment
T − 1. The graph has a vertex (s, σ) exactly when the vertex is allowed and is on a path from a
source edge to a target edge through allowed vertices.

The relaxation, as in a GCS, has a flow φₑ ∈ [0, 1] per edge and, per edge, a copy zₑ ∈ φₑ X of
the set of each vertex it touches. At each vertex the flow and the copies are conserved: the
incoming copies sum to the outgoing ones. The flow out of the source is 1. An edge requires the
entries a state shares with the next segment (such as a position at the shared instant) to agree
between its two copies, and source and target edges can fix those entries to given values. The
cost of a vertex is its program's cost, in perspective form, summed over its incoming copies.

The relaxation is exact for a vertex set when its flow is 0 or 1. With fractional flows, the
copies on a vertex's incoming edges sum to a point in (Σ φₑ) X_σ.

Several graphs over the same segments, one for an object's states and one per finger, can be
coupled by pairs. A pair of an object state and a finger state in one segment has a convex set P,
a weight y ≥ 0 and a point z ∈ y P. The weights of a segment's pairs sum to the flows of the edges
they are coupled to, and their points sum to the copies on those edges.
"""

from typing import Any, Callable, Hashable, NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt
import scipy.linalg
from pydrake.geometry.optimization import Spectrahedron
from pydrake.solvers import (
    Binding,
    LinearCost,
    MathematicalProgram,
    MathematicalProgramResult,
    MosekSolver,
    QuadraticCost,
    SolutionResult,
    SolverOptions,
)
from pydrake.symbolic import Variable

# is_infeasible counts a linear row with no stored coefficient as infeasible when its bounds
# exclude 0 by more than EMPTY_ROW_BOUND_TOL.
EMPTY_ROW_BOUND_TOL = 1e-9


class StateProgram(NamedTuple):
    """A state's variables in one segment, and a convex program over them.

    variables is any structure that holds entries of convex_program: decision variables, or
    constants. convex_program has only linear and positive semidefinite constraints, and costs
    holds its linear and convex quadratic costs.
    """

    variables: Any
    convex_program: MathematicalProgram
    costs: list[Binding]


class VertexCopy(NamedTuple):
    """The copy zₑ ∈ φₑ X_σ of a vertex's set on one edge, with the edge's flow φₑ."""

    segment: int
    state: Hashable
    state_program: StateProgram
    scaled_variables: npt.NDArray[np.object_]
    flow: object

    @property
    def variables(self) -> Any:
        return self.state_program.variables

    def scaled(self, entry: object) -> object:
        """Returns the scaled variable of entry, a variable of the state program, or 0."""
        if not isinstance(entry, Variable):
            return 0.0
        index = self.state_program.convex_program.FindDecisionVariableIndex(entry)
        return self.scaled_variables[index]

    def unscaled_value(self, result: MathematicalProgramResult, entry: object) -> float:
        """Returns the value of entry in the point zₑ / φₑ of the vertex set, or 0 if φₑ = 0."""
        if not isinstance(entry, Variable):
            return float(entry)
        flow = result.GetSolution(self.flow)
        return result.GetSolution(self.scaled(entry)) / flow if flow > 1e-9 else 0.0


class GraphEdge(NamedTuple):
    """An edge with its flow and the copies of its two vertex sets. u is None for a source edge,
    and v is None for a target edge."""

    phi: object
    u: VertexCopy | None
    v: VertexCopy | None


def add_time_expanded_graph_relaxation(
    prog: MathematicalProgram,
    states: list[Hashable],
    num_segments: int,
    state_programs: dict[Hashable, StateProgram],
    next_states: Callable[[Hashable], list[Hashable]],
    initial_states: list[Hashable],
    final_states: list[Hashable],
    is_vertex: Callable[[int, Hashable], bool],
    shared_entries: Callable[[Any], tuple[npt.NDArray[np.object_], npt.NDArray[np.object_]]],
    initial_values: npt.NDArray[np.float64] | None,
    final_values: npt.NDArray[np.float64] | None,
) -> list[GraphEdge]:
    """Adds the relaxation of the module docstring to prog and returns the edges.

    is_vertex(s, σ) says whether the vertex (s, σ) is allowed. state_programs needs an entry only
    for each state σ with is_vertex(s, σ) true for some segment s.
    shared_entries maps a state's variables to (first, last), the entries at the segment's first
    and last instant that must agree across an edge. If given, initial_values fixes the first
    entries on source edges and final_values the last entries on target edges. Each fixes only as
    many leading entries as it has values.
    """
    vertex_sets: dict[Hashable, Spectrahedron] = {}

    def new_copy(segment: int, state: Hashable, phi: object) -> VertexCopy:
        state_program = state_programs[state]
        scaled_variables = prog.NewContinuousVariables(
            state_program.convex_program.num_vars(), "z"
        )
        if state not in vertex_sets:
            vertex_sets[state] = Spectrahedron(state_program.convex_program)
        vertex_sets[state].AddPointInNonnegativeScalingConstraints(prog, scaled_variables, phi)
        return VertexCopy(segment, state, state_program, scaled_variables, phi)

    def add_scaled_equalities(copy: VertexCopy, entries, values) -> None:
        for entry, value in zip(entries, values):
            prog.AddLinearEqualityConstraint(copy.scaled(entry) - value * copy.flow == 0)

    vertices = vertices_on_paths(
        states, num_segments, next_states, initial_states, final_states, is_vertex
    )
    edges: list[GraphEdge] = []
    for state in initial_states:
        if state not in vertices[0]:
            continue
        phi = prog.NewContinuousVariables(1, "phi")[0]
        v = new_copy(0, state, phi)
        if initial_values is not None:
            add_scaled_equalities(v, shared_entries(v.variables)[0], initial_values)
        edges.append(GraphEdge(phi, None, v))
    for segment in range(num_segments - 1):
        for state in vertices[segment]:
            for next_state in next_states(state):
                if next_state not in vertices[segment + 1]:
                    continue
                phi = prog.NewContinuousVariables(1, "phi")[0]
                u = new_copy(segment, state, phi)
                v = new_copy(segment + 1, next_state, phi)
                for last, first in zip(shared_entries(u.variables)[1], shared_entries(v.variables)[0]):
                    prog.AddLinearEqualityConstraint(u.scaled(last) - v.scaled(first) == 0)
                edges.append(GraphEdge(phi, u, v))
    for state in final_states:
        if state not in vertices[num_segments - 1]:
            continue
        phi = prog.NewContinuousVariables(1, "phi")[0]
        u = new_copy(num_segments - 1, state, phi)
        if final_values is not None:
            add_scaled_equalities(u, shared_entries(u.variables)[1], final_values)
        edges.append(GraphEdge(phi, u, None))

    for edge in edges:
        prog.AddBoundingBoxConstraint(0, 1, edge.phi)
    prog.AddLinearEqualityConstraint(sum(e.phi for e in edges if e.u is None) == 1)
    for segment in range(num_segments):
        for state in vertices[segment]:
            _add_conservation_and_cost(prog, edges, segment, state)
    return edges


# The type of a graph's states.
_State = TypeVar("_State", bound=Hashable)


def vertices_on_paths(
    states: list[_State],
    num_segments: int,
    next_states: Callable[[_State], list[_State]],
    initial_states: list[_State],
    final_states: list[_State],
    is_vertex: Callable[[int, _State], bool],
) -> list[list[_State]]:
    """Returns, per segment s, the states σ with is_vertex(s, σ) that are on a path from
    initial_states in segment 0 to final_states in segment num_segments − 1 through such vertices.

    The states of each segment are in the order of states.
    """
    allowed = [{state for state in states if is_vertex(s, state)} for s in range(num_segments)]
    reachable = [set(initial_states) & allowed[0]]
    for s in range(1, num_segments):
        reachable.append({n for state in reachable[-1] for n in next_states(state)} & allowed[s])
    reaching = [set(final_states) & reachable[-1]]
    for s in reversed(range(num_segments - 1)):
        reaching.insert(
            0,
            {state for state in reachable[s] if any(n in reaching[0] for n in next_states(state))},
        )
    return [[state for state in states if state in vertices] for vertices in reaching]


def holds_values(
    prog: MathematicalProgram, entries: npt.NDArray[np.object_], values: npt.NDArray[np.float64]
) -> bool:
    """Returns whether entries = values satisfies every constraint of prog over only entries that
    are decision variables, such as the constraints at one knot point."""
    value_of = {e.get_id(): v for e, v in zip(entries, values) if isinstance(e, Variable)}
    return all(
        binding.evaluator().CheckSatisfied(
            np.array([value_of[v.get_id()] for v in binding.variables()]), 1e-9
        )
        for binding in prog.GetAllConstraints()
        if all(v.get_id() in value_of for v in binding.variables())
    )


def incoming_copies(edges: list[GraphEdge], segment: int) -> list[VertexCopy]:
    """Returns the copies on the incoming edges of every vertex of the segment."""
    return [e.v for e in edges if e.v is not None and e.v.segment == segment]


def follow_largest_flow(
    edges: list[GraphEdge], result: MathematicalProgramResult
) -> list[VertexCopy]:
    """Returns, per segment, the copy reached by taking the largest flow from the source."""
    return _walk(edges, lambda candidates: max(candidates, key=lambda e: result.GetSolution(e.phi)))


def sample_path(
    edges: list[GraphEdge], result: MathematicalProgramResult, rng: np.random.Generator
) -> list[VertexCopy]:
    """Returns, per segment, the copy reached by a walk from the source that takes each outgoing
    edge with probability proportional to max(φₑ, 0), or uniformly if every φₑ ≤ 0."""

    def pick(candidates: list[GraphEdge]) -> GraphEdge:
        flows = np.array([max(result.GetSolution(e.phi), 0.0) for e in candidates])
        if flows.sum() <= 0:
            return candidates[int(rng.integers(len(candidates)))]
        return candidates[int(rng.choice(len(candidates), p=flows / flows.sum()))]

    return _walk(edges, pick)


def _walk(
    edges: list[GraphEdge], pick: Callable[[list[GraphEdge]], GraphEdge]
) -> list[VertexCopy]:
    """Returns, per segment, the copy reached by a walk from the source that takes the edge
    pick(candidates) among the source edges, and then among each vertex's outgoing edges."""
    current = pick([e for e in edges if e.u is None]).v
    path = [current]
    while True:
        outgoing = [
            e
            for e in edges
            if e.u is not None and (e.u.segment, e.u.state) == (current.segment, current.state)
        ]
        chosen = pick(outgoing)
        if chosen.v is None:
            return path
        current = chosen.v
        path.append(current)


def _add_conservation_and_cost(
    prog: MathematicalProgram, edges: list[GraphEdge], segment: int, state: Hashable
) -> None:
    incoming = [e.v for e in edges if e.v is not None and (e.v.segment, e.v.state) == (segment, state)]
    outgoing = [e.u for e in edges if e.u is not None and (e.u.segment, e.u.state) == (segment, state)]
    copies = incoming + outgoing
    for k in range(len(copies[0].scaled_variables)):
        prog.AddLinearEqualityConstraint(
            sum(c.scaled_variables[k] for c in incoming)
            - sum(c.scaled_variables[k] for c in outgoing)
            == 0
        )
    prog.AddLinearEqualityConstraint(
        sum(c.flow for c in incoming) - sum(c.flow for c in outgoing) == 0
    )
    if incoming:
        for cost in incoming[0].state_program.costs:
            add_scaled_cost(prog, cost, incoming)


def add_scaled_cost(prog: MathematicalProgram, cost: Binding, copies: list[VertexCopy]) -> None:
    """Adds the cost of a vertex set, scaled by the flow, summed over the copies of the vertex.

    A linear cost aᵀw + b becomes aᵀz + b φ. A convex quadratic cost ½ wᵀQw + bᵀw + c becomes
    t + bᵀz + c φ, with t φ ≥ ½ zᵀQz, a rotated second-order cone, which is its perspective.
    """
    evaluator = cost.evaluator()
    convex_program = copies[0].state_program.convex_program
    indices = convex_program.FindDecisionVariableIndices(cost.variables())
    if isinstance(evaluator, LinearCost):
        prog.AddLinearCost(
            sum(evaluator.a() @ c.scaled_variables[indices] + evaluator.b() * c.flow for c in copies)
        )
    elif isinstance(evaluator, QuadraticCost):
        # ½ zᵀQz = ‖Lz‖² / 2 with L = diag(√λ) Vᵀ from Q = V diag(λ) Vᵀ.
        eigenvalues, eigenvectors = np.linalg.eigh(evaluator.Q())
        L = np.diag(np.sqrt(np.clip(eigenvalues, 0, None))) @ eigenvectors.T
        for c in copies:
            z = c.scaled_variables[indices]
            t = prog.NewContinuousVariables(1, "t")[0]
            prog.AddRotatedLorentzConeConstraint(np.concatenate([[t, c.flow], L @ z / np.sqrt(2)]))
            prog.AddLinearCost(t + evaluator.b() @ z + evaluator.c() * c.flow)
    else:
        raise ValueError(
            f"A vertex set has a cost of type {type(evaluator).__name__}. Only linear and "
            "quadratic costs can be scaled by the flow."
        )


def add_pair(
    prog: MathematicalProgram, segment: int, pair: Hashable, pair_program: StateProgram
) -> VertexCopy:
    """Adds a weight y ≥ 0 and a point z ∈ y P of the pair's set P, with the pair's costs in
    perspective form, and returns them as a copy with flow y."""
    weight = prog.NewContinuousVariables(1, "y")[0]
    scaled = prog.NewContinuousVariables(pair_program.convex_program.num_vars(), "z_pair")
    Spectrahedron(pair_program.convex_program).AddPointInNonnegativeScalingConstraints(
        prog, scaled, weight
    )
    pair_copy = VertexCopy(segment, pair, pair_program, scaled, weight)
    for cost in pair_program.costs:
        add_scaled_cost(prog, cost, [pair_copy])
    return pair_copy


def add_sum_equalities(
    prog: MathematicalProgram,
    pairs: list[VertexCopy],
    pair_entries: Callable[[VertexCopy], list[object]],
    copies: list[VertexCopy],
    copy_entries: Callable[[VertexCopy], list[object]],
) -> None:
    """Adds Σᵢ yᵢ = Σₑ φₑ, and Σᵢ zᵢ = Σₑ zₑ for each entry that is a decision variable.

    Here yᵢ and zᵢ are the weight and the scaled entry of pair i, and φₑ and zₑ are the flow and
    the scaled entry of copy e. pair_entries and copy_entries list the entries in the same order.
    """
    prog.AddLinearEqualityConstraint(
        sum(pair.flow for pair in pairs) - sum(copy.flow for copy in copies) == 0
    )
    for i, entry in enumerate(copy_entries(copies[0])):
        if not isinstance(entry, Variable):
            continue
        pair_sum = sum(pair.scaled(pair_entries(pair)[i]) for pair in pairs)
        copy_sum = sum(copy.scaled(copy_entries(copy)[i]) for copy in copies)
        prog.AddLinearEqualityConstraint(pair_sum - copy_sum == 0)


def with_only_bounding_boxes(prog: MathematicalProgram, variables: Any) -> StateProgram:
    """Returns the variables and a program over prog's variables with only its bounding box
    constraints, and no costs."""
    box_program = MathematicalProgram()
    box_program.AddDecisionVariables(prog.decision_variables())
    for binding in prog.bounding_box_constraints():
        box_program.AddBoundingBoxConstraint(
            binding.evaluator().lower_bound(), binding.evaluator().upper_bound(), binding.variables()
        )
    return StateProgram(variables, box_program, [])


def value_fixed_by_linear_equalities(
    prog: MathematicalProgram, entries: npt.NDArray[np.object_]
) -> npt.NDArray[np.float64] | None:
    """Returns the value of entries on the affine set A x = b of prog's linear equalities, or None
    if that set does not fix them."""
    rows, rhs = [], []
    for binding in prog.linear_equality_constraints():
        A = np.zeros((binding.evaluator().num_constraints(), prog.num_vars()))
        A[:, prog.FindDecisionVariableIndices(binding.variables())] = binding.evaluator().GetDenseA()
        rows.append(A)
        rhs.append(binding.evaluator().lower_bound())
    if not rows:
        return None
    A, b = np.vstack(rows), np.concatenate(rhs)
    indices = [prog.FindDecisionVariableIndex(e) for e in entries]
    null_space = scipy.linalg.null_space(A)
    if np.abs(null_space[indices]).max(initial=0.0) > 1e-9:
        return None
    return np.linalg.lstsq(A, b, rcond=None)[0][indices]


def is_infeasible(prog: MathematicalProgram, options: SolverOptions) -> bool:
    """Returns whether prog is infeasible:

    - true, without calling MOSEK, when a constraint of prog.linear_constraints() has a row with no
      stored coefficient and bounds that exclude 0 by more than EMPTY_ROW_BOUND_TOL, since no point
      satisfies that row
    - otherwise, whether MOSEK reports prog infeasible, or infeasible or unbounded
    """
    for binding in prog.linear_constraints():
        evaluator = binding.evaluator()
        A = evaluator.get_sparse_A().tocsr()
        is_zero_row = np.diff(A.indptr) == 0
        lower_bound, upper_bound = np.asarray(evaluator.lower_bound()), np.asarray(evaluator.upper_bound())
        excludes_zero = (lower_bound > EMPTY_ROW_BOUND_TOL) | (upper_bound < -EMPTY_ROW_BOUND_TOL)
        if np.any(is_zero_row & excludes_zero):
            return True
    solution_result = MosekSolver().Solve(prog, solver_options=options).get_solution_result()
    return solution_result in (
        SolutionResult.kInfeasibleConstraints,
        SolutionResult.kInfeasibleOrUnbounded,
    )


def vertices_with_pairs(
    object_vertices_on_paths: Callable[[Callable[[int, Hashable], bool]], list[list]],
    finger_vertices_on_paths: Callable[[int, Callable[[int, Hashable], bool]], list[list]],
    pair_programs: list[list[dict[tuple[Hashable, Hashable], StateProgram]]],
) -> tuple[list[list[Hashable]], list[list[list[Hashable]]]]:
    """Returns the largest sets of vertices of the object's graph and of each finger's graph such
    that each vertex is on a path through vertices of the sets, each object vertex has a pair with
    a vertex of every finger's graph in its segment, and each finger vertex has a pair with an
    object vertex.

    pair_programs[j][s] holds finger j's pair programs of segment s, by pair of object state and
    finger state. A vertex without a pair can only have flow 0.

    NOTE: Leaving such a vertex out of the graph keeps the program strictly feasible.
    """
    object_vertices = object_vertices_on_paths(lambda segment, state: True)
    finger_vertices = [
        finger_vertices_on_paths(j, lambda segment, state: True) for j in range(len(pair_programs))
    ]
    while True:
        next_finger_vertices = [
            finger_vertices_on_paths(
                j,
                lambda s, f, j=j: f in finger_vertices[j][s]
                and any((o, f) in pair_programs[j][s] for o in object_vertices[s]),
            )
            for j in range(len(pair_programs))
        ]
        next_object_vertices = object_vertices_on_paths(
            lambda s, o: o in object_vertices[s]
            and all(
                any((o, f) in pair_programs[j][s] for f in next_finger_vertices[j][s])
                for j in range(len(pair_programs))
            )
        )
        if next_object_vertices == object_vertices and next_finger_vertices == finger_vertices:
            return object_vertices, finger_vertices
        object_vertices, finger_vertices = next_object_vertices, next_finger_vertices


def paths_from_pair_weights(
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    pairs: list[list[dict[tuple, VertexCopy]]],
    result: MathematicalProgramResult,
    num_sampled_paths: int,
    follows_object_state: Callable[[tuple, Hashable | None], bool],
) -> list[tuple[list[VertexCopy], list[list[VertexCopy]]]]:
    """Returns the object's path and each finger's path of the sequences to round, picked jointly
    from the pairs' weights.

    pairs[j][s] holds finger j's pairs of segment s, by a tuple whose last two entries are the
    pair's object state and finger state. follows_object_state(pair, o) says whether the pair can
    follow the object state o of the previous segment, or None in the first segment.

    A walk goes segment by segment. In each segment:

    - It picks a pair of the first finger among those whose object state and finger state follow the
      previous segment's states through an edge of each graph, a source edge in the first segment,
      and a vertex with a target edge in the last, and for which follows_object_state holds.
    - It then picks, for each other finger, such a pair with that object state.

    The first sequence picks the pair of largest weight. Each other walk picks a pair with
    probability proportional to its weight, or uniformly when every weight is at most 0, with the
    random seed 0. Walks that repeat a sequence or reach a segment with no pair to pick are
    skipped. Sampling stops once there are num_sampled_paths + 1 sequences or after
    10 · num_sampled_paths walks.
    """
    rng = np.random.default_rng(0)
    graphs = [object_edges] + finger_graphs
    incoming = [
        {
            (e.v.segment, None if e.u is None else e.u.state, e.v.state): e.v
            for e in edges
            if e.v is not None
        }
        for edges in graphs
    ]
    num_segments = len(pairs[0])
    with_target = [
        {e.u.state for e in edges if e.v is None and e.u.segment == num_segments - 1}
        for edges in graphs
    ]

    def walk(pick: Callable[[list[VertexCopy]], int]) -> list[list[VertexCopy]] | None:
        paths: list[list[VertexCopy]] = [[] for _ in graphs]
        previous: list[Hashable] = [None] * len(graphs)
        for segment in range(num_segments):

            def follows(g: int, state: Hashable) -> bool:
                if (segment, previous[g], state) not in incoming[g]:
                    return False
                return segment < num_segments - 1 or state in with_target[g]

            object_state = None
            for j, finger_pairs in enumerate(pairs):
                candidates = [
                    pair
                    for key, pair in finger_pairs[segment].items()
                    if follows(0, key[-2])
                    and follows(1 + j, key[-1])
                    and (object_state is None or key[-2] == object_state)
                    and follows_object_state(key, previous[0])
                ]
                if not candidates:
                    return None
                object_state, previous[1 + j] = candidates[pick(candidates)].state[-2:]
            previous[0] = object_state
            for g in range(len(graphs)):
                previous_state = paths[g][-1].state if paths[g] else None
                paths[g].append(incoming[g][(segment, previous_state, previous[g])])
        return paths

    def weights(candidates: list[VertexCopy]) -> npt.NDArray[np.float64]:
        return np.array([max(result.GetSolution(pair.flow), 0.0) for pair in candidates])

    def sample(candidates: list[VertexCopy]) -> int:
        w = weights(candidates)
        if w.sum() <= 0:
            return int(rng.integers(len(candidates)))
        return int(rng.choice(len(candidates), p=w / w.sum()))

    def state_sequences(paths: list[list[VertexCopy]]) -> tuple[tuple[Hashable, ...], ...]:
        return tuple(tuple(copy.state for copy in path) for path in paths)

    found = []
    largest = walk(lambda candidates: int(np.argmax(weights(candidates))))
    if largest is not None:
        found.append(largest)
    seen = {state_sequences(paths) for paths in found}
    for _ in range(10 * num_sampled_paths):
        if len(found) > num_sampled_paths:
            break
        paths = walk(sample)
        if paths is None:
            continue
        key = state_sequences(paths)
        if key not in seen:
            seen.add(key)
            found.append(paths)
    return [(paths[0], paths[1:]) for paths in found]


def incoming_copies_by_state(edges: list[GraphEdge], segment: int) -> dict[Any, list[VertexCopy]]:
    """Returns the copies on the incoming edges of each vertex of the segment, by the vertex's state."""
    copies: dict[Any, list[VertexCopy]] = {}
    for copy in incoming_copies(edges, segment):
        copies.setdefault(copy.state, []).append(copy)
    return copies
