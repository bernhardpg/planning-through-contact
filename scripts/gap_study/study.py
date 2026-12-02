"""Helpers for the study of the gap of the one-finger pivot: the two state sequences, the program,
the moment groups of each variant, the relaxation, SNOPT, and the checks.

Exploratory and unreviewed.
"""

import time
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from pydrake.solvers import MathematicalProgram, MosekSolver, SnoptSolver, SolverOptions
from pydrake.symbolic import Variable, Variables

from cases import _contact, _flat, _free, _pivot, all_cases
from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    _build_state_sequence_program,
    knot_point_values,
)
from relaxation_variants import RelaxationOptions, make_relaxation
from solve_cases import _pose_values

N = 3
NUM_MOSEK_THREADS = 2
CASE = next(c for c in all_cases() if c.name == "pivot_one_finger")
SEQUENCES = {
    "graph": (
        [_flat(3), _flat(3), _pivot(0), _pivot(0), _pivot(0)],
        [(_free(2),), (_free(1),), (_contact(1),), (_contact(1),), (_contact(1),)],
    ),
    "hand_picked": (CASE.object_states, CASE.finger_states),
}
KNOWN_U = {"graph": 65.71, "hand_picked": 80.94}


class Program(NamedTuple):
    prog: MathematicalProgram
    segments: list
    entries: list


def build(sequence: str) -> Program:
    object_states, finger_states = SEQUENCES[sequence]
    prog, segments, entries = _build_state_sequence_program(
        CASE.problem,
        object_states,
        finger_states,
        N,
        _pose_values(CASE.initial_pose),
        CASE.initial_finger_positions,
        _pose_values(CASE.target_pose),
    )
    return Program(prog, segments, entries)


def knot_variables(segment, k: int) -> list[Variable]:
    """The variables of knot point k of a segment, as solve_state_sequence_restriction groups them."""
    obj, xs, fs = segment
    knot_entries = np.concatenate(
        [
            knot_point_values(obj.poses[k], xs[:, k], fs[:, k], obj.table_forces[k], obj.edge_forces[k]),
            obj.finger_forces[k],
            [obj.finger_torques[k]],
        ]
    )
    return [e for e in knot_entries if isinstance(e, Variable)]


def instants(program: Program) -> list[list[Variable]]:
    """The variables of each instant of the trajectory, the shared instant of two segments holding
    both segments' copies."""
    out = []
    for s, segment in enumerate(program.segments):
        for k in range(N):
            vs = knot_variables(segment, k)
            if s > 0 and k == 0:
                out[-1] = out[-1] + vs
            else:
                out.append(vs)
    return out


def groups(program: Program, scheme: str) -> tuple[list[Variables], frozenset]:
    """The variable groups of a scheme and the indices of the groups to keep unpruned.

    - pairs: per segment, each pair of consecutive knot points (the library's choice)
    - pairs+boundary: also the last knot point of each segment with the first of the next, unpruned
    - instant_pairs: each pair of consecutive instants, an instant holding both segments' copies at
      a segment boundary
    - instant_triples: each three consecutive instants
    - segments: one group per segment
    - segment_pairs: one group per two consecutive segments
    - segment_triples: one group per three consecutive segments
    - last_segments_m: pairs, plus one group over the last m segments
    - target_finger_forces: pairs, plus one group over the target pose, the finger positions and the
      finger forces of the contact segments
    - all: one group over every variable
    """
    segs = program.segments
    pairs = [
        Variables(knot_variables(seg, k) + knot_variables(seg, k + 1)) for seg in segs for k in range(N - 1)
    ]
    if scheme == "pairs":
        return pairs, frozenset()
    if scheme == "pairs+boundary":
        boundary = [
            Variables(knot_variables(a, N - 1) + knot_variables(b, 0)) for a, b in zip(segs[:-1], segs[1:])
        ]
        return pairs + boundary, frozenset(range(len(pairs), len(pairs) + len(boundary)))
    inst = instants(program)
    if scheme == "instant_pairs":
        gs = [Variables(a + b) for a, b in zip(inst[:-1], inst[1:])]
        return pairs + gs, frozenset(range(len(pairs), len(pairs) + len(gs)))
    if scheme == "instant_triples":
        gs = [Variables(a + b + c) for a, b, c in zip(inst[:-2], inst[1:-1], inst[2:])]
        return pairs + gs, frozenset(range(len(pairs), len(pairs) + len(gs)))
    if scheme == "segments":
        gs = [Variables(sum((knot_variables(seg, k) for k in range(N)), [])) for seg in segs]
        return gs, frozenset(range(len(gs)))
    if scheme == "segment_pairs":
        seg_vars = [sum((knot_variables(seg, k) for k in range(N)), []) for seg in segs]
        gs = [Variables(a + b) for a, b in zip(seg_vars[:-1], seg_vars[1:])]
        return pairs + gs, frozenset(range(len(pairs), len(pairs) + len(gs)))
    if scheme.startswith("last_segments_"):
        # pairs, plus one group over all knot points of the last m segments
        m = int(scheme.rsplit("_", 1)[1])
        last = sum((knot_variables(seg, k) for seg in segs[-m:] for k in range(N)), [])
        return pairs + [Variables(last)], frozenset([len(pairs)])
    if scheme == "segment_triples":
        seg_vars = [sum((knot_variables(seg, k) for k in range(N)), []) for seg in segs]
        gs = [Variables(a + b + c) for a, b, c in zip(seg_vars[:-2], seg_vars[1:-1], seg_vars[2:])]
        return pairs + gs, frozenset(range(len(pairs), len(pairs) + len(gs)))
    if scheme == "target_finger_forces":
        # pairs, plus one group over the last knot point's pose, the finger position of every contact
        # segment and the finger forces of every contact segment
        obj_last = segs[-1][0]
        members = [v for v in obj_last.poses[-1] if isinstance(v, Variable)]
        members += [v for v in segs[-1][1][0, -1] if isinstance(v, Variable)]
        for obj, xs, fs in segs:
            if isinstance(fs[0, 0][0], Variable):
                members += [v for v in xs[0, 0]]
                members += [v for k in range(N - 1) for v in fs[0, k]]
        return pairs + [Variables(members)], frozenset([len(pairs)])
    if scheme == "all":
        everything = sum((knot_variables(seg, k) for seg in segs for k in range(N)), [])
        return [Variables(everything)], frozenset([0])
    raise ValueError(f"Unknown scheme {scheme}.")


class RelaxedSolution(NamedTuple):
    cost: float
    primal_violation: float
    status: str
    success: bool
    mosek_time: float
    build_time: float
    x: npt.NDArray[np.float64]
    knot_points: list
    result: object
    relaxation: MathematicalProgram
    moments: object


def solve_relaxation(
    program: Program, scheme: str, options: RelaxationOptions = RelaxationOptions(), presolve: bool = False
) -> RelaxedSolution:
    start = time.time()
    variable_groups, unpruned = groups(program, scheme)
    options = options._replace(unpruned_groups=options.unpruned_groups | unpruned)
    relaxation, moments = make_relaxation(program.prog, variable_groups, "pivot", options)
    build_time = time.time() - start
    solver_options = SolverOptions()
    solver_options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", NUM_MOSEK_THREADS)
    # MOSEK's presolve returned a primal with row violations of 9e-3 and a bound 0.52 lower on the
    # graph's sequence, both reported optimal.
    solver_options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_USE", 1 if presolve else 0)
    result = MosekSolver().Solve(relaxation, solver_options=solver_options)
    x = result.GetSolution(program.prog.decision_variables())
    knot_points = [
        np.array([result.GetSolution(e) if isinstance(e, Variable) else float(e) for e in knot])
        for knot in program.entries
    ]
    return RelaxedSolution(
        result.get_optimal_cost(),
        _max_row_violation(relaxation, result),
        str(result.get_solution_result()),
        result.is_success(),
        result.get_solver_details().optimizer_time,
        build_time,
        x,
        knot_points,
        result,
        relaxation,
        moments,
    )


def snopt(program: Program, guess: npt.NDArray[np.float64]) -> tuple[bool, float, npt.NDArray[np.float64]]:
    result = SnoptSolver().Solve(program.prog, guess)
    return result.is_success(), result.get_optimal_cost(), result.GetSolution(program.prog.decision_variables())


def constraint_violations(prog: MathematicalProgram, x_values: npt.NDArray[np.float64]) -> list[tuple[float, str]]:
    """Returns (violation, description) of every constraint row of prog at x_values, largest first."""
    out = []
    for binding in prog.GetAllConstraints():
        e = binding.evaluator()
        idx = [prog.FindDecisionVariableIndex(v) for v in binding.variables()]
        value = e.Eval(x_values[idx])
        lo, hi = e.lower_bound(), e.upper_bound()
        for r in range(len(value)):
            violation = max(lo[r] - value[r], value[r] - hi[r], 0.0)
            out.append((float(violation), f"{type(e).__name__} {e.get_description()} on {[v.get_name() for v in binding.variables()]}"))
    out.sort(key=lambda t: -t[0])
    return out


def relaxation_violation_at(relaxed: RelaxedSolution, x_values: npt.NDArray[np.float64]) -> float:
    """Returns the largest violation of a linear row of the relaxation at the rank-one lift of x_values,
    scaled by the norm of the row. PSD constraints hold at a rank-one lift by construction."""
    z_values = relaxed.moments.lift(x_values)
    prog = relaxed.relaxation
    worst = 0.0
    for binding in list(prog.linear_constraints()) + list(prog.linear_equality_constraints()) + list(prog.bounding_box_constraints()):
        e = binding.evaluator()
        idx = [prog.FindDecisionVariableIndex(v) for v in binding.variables()]
        value = e.Eval(z_values[idx])
        A = np.asarray(e.GetDenseA()) if hasattr(e, "GetDenseA") else np.eye(len(idx))
        norms = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        violation = np.maximum(np.maximum(e.lower_bound() - value, value - e.upper_bound()), 0.0) / norms
        worst = max(worst, float(violation.max(initial=0.0)))
    return worst


def _max_row_violation(relaxation: MathematicalProgram, result) -> float:
    z = result.GetSolution(relaxation.decision_variables())
    worst = 0.0
    for b in list(relaxation.linear_constraints()) + list(relaxation.linear_equality_constraints()):
        e = b.evaluator()
        idx = [relaxation.FindDecisionVariableIndex(v) for v in b.variables()]
        val = e.Eval(z[idx])
        worst = max(worst, float(np.maximum(np.maximum(e.lower_bound() - val, val - e.upper_bound()), 0).max(initial=0)))
    return worst
