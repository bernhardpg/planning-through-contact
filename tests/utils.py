import numpy as np
import numpy.typing as npt
from pydrake.autodiffutils import ExtractGradient, InitializeAutoDiff
from pydrake.solvers import LinearConstraint, MathematicalProgram
from pydrake.symbolic import Formula, Polynomial, Variable

from planning_through_contact.tools.types import NpExpressionArray, NpFormulaArray
from planning_through_contact.tools.utils import convert_formula_to_lhs_expression


def assert_np_expression_array_eq(
    np1: NpExpressionArray, np2: NpExpressionArray
) -> None:
    for e1, e2 in zip(np1.flatten(), np2.flatten()):
        assert e1.EqualTo(e2)


def assert_num_vars_in_expression_array(e_np, num_vars):
    """
    Asserts that each row of f_np has exactly num_vars variables
    """
    for e in e_np.flatten():
        if isinstance(e, Variable):
            assert num_vars == 1  # only one var, assert this is what we want
        else:
            assert len(e.GetVariables()) == num_vars


def assert_num_vars_in_formula_array(f_np, num_vars):
    """
    Asserts that each row of f_np has exactly num_vars variables
    """
    for f in f_np.flatten():
        expr = convert_formula_to_lhs_expression(f)
        assert len(expr.GetVariables()) == num_vars


def assert_formula_degree(f: Formula, deg: int) -> None:
    expr = convert_formula_to_lhs_expression(f)
    poly = Polynomial(expr)
    assert poly.TotalDegree() == deg


def assert_formula_array_degree(f_np: NpFormulaArray, deg: int) -> None:
    for f in f_np.flatten():
        assert_formula_degree(f, deg)


def guess_from_knot_points(
    prog: MathematicalProgram, entries: list[npt.NDArray[np.object_]], knot_points: list[npt.NDArray[np.float64]]
) -> npt.NDArray[np.float64]:
    """Returns the vector of prog's variables with the value of each variable among entries, one
    array per knot point, from knot_points, and 0 elsewhere."""
    guess = np.zeros(prog.num_vars())
    for knot_entries, values in zip(entries, knot_points):
        for entry, value in zip(knot_entries, values):
            if isinstance(entry, Variable):
                guess[prog.FindDecisionVariableIndex(entry)] = value
    return guess


def equality_jacobian(prog: MathematicalProgram, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the gradients at x of the rows of prog's constraints with equal bounds, one per row."""
    rows = []
    for binding in prog.GetAllConstraints():
        evaluator = binding.evaluator()
        equal = np.flatnonzero(evaluator.lower_bound() == evaluator.upper_bound())
        if not len(equal):
            continue
        indices = prog.FindDecisionVariableIndices(binding.variables())
        if isinstance(evaluator, LinearConstraint):
            gradient = evaluator.GetDenseA()
        else:
            # Drake's type stubs reject float arrays where they accept them at run time.
            gradient = ExtractGradient(evaluator.Eval(InitializeAutoDiff(x[indices])))  # pyright: ignore[reportArgumentType]
        for r in equal:
            row = np.zeros(len(x))
            np.add.at(row, indices, gradient[r])
            rows.append(row)
    return np.array(rows)
