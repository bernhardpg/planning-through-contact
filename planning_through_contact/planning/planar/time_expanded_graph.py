"""The GCS relaxation of a time-expanded graph of states, added to a larger convex program.

A time-expanded graph has one vertex per segment s = 0, …, T − 1 and state σ. Each state has a
convex set X_σ, the feasible set of a convex program over that state's variables in one segment.
An edge goes from (s, σ) to (s + 1, σ′) when σ′ is a possible next state of σ. Source edges enter
the given initial states of segment 0, and target edges leave every vertex of segment T − 1.

The relaxation, as in a GCS, has a flow φₑ ∈ [0, 1] per edge and, per edge, a copy zₑ ∈ φₑ X of
the set of each vertex it touches. At each vertex the flow and the copies are conserved: the
incoming copies sum to the outgoing ones. The flow out of the source is 1. An edge requires the
entries a state shares with the next segment (such as a position at the shared instant) to agree
between its two copies, and source and target edges can fix those entries to given values. The
cost of a vertex is its program's cost, in perspective form, summed over its incoming copies.

The relaxation is exact for a vertex set when its flow is 0 or 1. With fractional flows, the
copies on a vertex's incoming edges sum to a point in (Σ φₑ) X_σ.
"""

from typing import Any, Callable, Hashable, NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.geometry.optimization import Spectrahedron
from pydrake.solvers import (
    Binding,
    LinearCost,
    MathematicalProgram,
    MathematicalProgramResult,
    QuadraticCost,
)
from pydrake.symbolic import Variable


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
    shared_entries: Callable[[Any], tuple[npt.NDArray[np.object_], npt.NDArray[np.object_]]],
    initial_values: npt.NDArray[np.float64] | None,
    final_values: npt.NDArray[np.float64] | None,
) -> list[GraphEdge]:
    """Adds the relaxation of the module docstring to prog and returns the edges.

    shared_entries maps a state's variables to (first, last), the entries at the segment's first
    and last instant that must agree across an edge. If given, initial_values fixes the first
    entries on source edges and final_values the last entries on target edges.
    """
    vertex_sets = {state: Spectrahedron(state_programs[state].convex_program) for state in states}

    def new_copy(segment: int, state: Hashable, phi: object) -> VertexCopy:
        state_program = state_programs[state]
        scaled_variables = prog.NewContinuousVariables(
            state_program.convex_program.num_vars(), "z"
        )
        vertex_sets[state].AddPointInNonnegativeScalingConstraints(prog, scaled_variables, phi)
        return VertexCopy(segment, state, state_program, scaled_variables, phi)

    def add_scaled_equalities(copy: VertexCopy, entries, values) -> None:
        for entry, value in zip(entries, values):
            prog.AddLinearEqualityConstraint(copy.scaled(entry) - value * copy.flow == 0)

    edges: list[GraphEdge] = []
    for state in initial_states:
        phi = prog.NewContinuousVariables(1, "phi")[0]
        v = new_copy(0, state, phi)
        if initial_values is not None:
            add_scaled_equalities(v, shared_entries(v.variables)[0], initial_values)
        edges.append(GraphEdge(phi, None, v))
    for segment in range(num_segments - 1):
        for state in states:
            for next_state in next_states(state):
                phi = prog.NewContinuousVariables(1, "phi")[0]
                u = new_copy(segment, state, phi)
                v = new_copy(segment + 1, next_state, phi)
                for last, first in zip(shared_entries(u.variables)[1], shared_entries(v.variables)[0]):
                    prog.AddLinearEqualityConstraint(u.scaled(last) - v.scaled(first) == 0)
                edges.append(GraphEdge(phi, u, v))
    for state in states:
        phi = prog.NewContinuousVariables(1, "phi")[0]
        u = new_copy(num_segments - 1, state, phi)
        if final_values is not None:
            add_scaled_equalities(u, shared_entries(u.variables)[1], final_values)
        edges.append(GraphEdge(phi, u, None))

    for edge in edges:
        prog.AddBoundingBoxConstraint(0, 1, edge.phi)
    prog.AddLinearEqualityConstraint(sum(e.phi for e in edges if e.u is None) == 1)
    for segment in range(num_segments):
        for state in states:
            _add_conservation_and_cost(prog, edges, segment, state)
    return edges


def incoming_copies(edges: list[GraphEdge], segment: int) -> list[VertexCopy]:
    """Returns the copies on the incoming edges of every vertex of the segment."""
    return [e.v for e in edges if e.v is not None and e.v.segment == segment]


def follow_largest_flow(
    edges: list[GraphEdge], result: MathematicalProgramResult
) -> list[VertexCopy]:
    """Returns, per segment, the copy reached by taking the largest flow from the source."""
    current = max((e for e in edges if e.u is None), key=lambda e: result.GetSolution(e.phi)).v
    path = [current]
    while True:
        outgoing = [
            e
            for e in edges
            if e.u is not None and (e.u.segment, e.u.state) == (current.segment, current.state)
        ]
        best = max(outgoing, key=lambda e: result.GetSolution(e.phi))
        if best.v is None:
            return path
        current = best.v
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
            _add_scaled_cost(prog, cost, incoming)


def _add_scaled_cost(prog: MathematicalProgram, cost: Binding, copies: list[VertexCopy]) -> None:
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
