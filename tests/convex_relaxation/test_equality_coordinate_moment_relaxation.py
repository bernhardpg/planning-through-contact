import numpy as np
import numpy.typing as npt
import pytest
from pydrake.solvers import MathematicalProgram, MosekSolver, SolutionResult
from pydrake.symbolic import Variables

from planning_through_contact.convex_relaxation import equality_coordinate_moment_relaxation
from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import (
    make_relaxation,
    make_relaxation_and_second_moments,
)


def _bilinear_program() -> tuple[MathematicalProgram, list[Variables]]:
    """Returns the program over x = (a, b, c, d, e) with

        a + b = 2,  c = a d,  a − d ≤ 1.5,
        a, b ∈ [0, 2],  c ∈ [−4, 4],  d ∈ [−1, 1],  e ∈ [−3, 3]

    and the cost of _cost, and the groups {a, c, d}, {a, b, d} and {e}.
    """
    prog = MathematicalProgram()
    a, b, c, d, e = prog.NewContinuousVariables(5, "x")
    prog.AddBoundingBoxConstraint([0, 0, -4, -1, -3], [2, 2, 4, 1, 3], [a, b, c, d, e])
    prog.AddLinearEqualityConstraint(a + b == 2)
    prog.AddLinearConstraint(a - d <= 1.5)
    # a d − c = 0, as ½ (a, c, d)ᵀ Q (a, c, d) + (0, −1, 0)ᵀ (a, c, d).
    Q = np.zeros((3, 3))
    Q[0, 2] = Q[2, 0] = 1.0
    prog.AddQuadraticConstraint(Q, np.array([0.0, -1.0, 0.0]), 0.0, 0.0, [a, c, d])
    prog.AddQuadraticCost(_cost(np.array([a, b, c, d, e])))
    groups = [Variables([a, c, d]), Variables([a, b, d]), Variables([e])]
    return prog, groups


def _cost(x: npt.NDArray) -> object:
    """Returns (a − d)² + c + (e − 1)² for x = (a, b, c, d, e)."""
    a, _, c, d, e = x
    return (a - d) ** 2 + c + (e - 1) ** 2


def _feasible_points(num_points: int) -> list[npt.NDArray[np.float64]]:
    """Returns feasible points of _bilinear_program, sampled with a fixed seed."""
    rng = np.random.default_rng(0)
    points = []
    while len(points) < num_points:
        a, d, e = rng.uniform(0, 2), rng.uniform(-1, 1), rng.uniform(-3, 3)
        if a - d <= 1.5:
            points.append(np.array([a, 2 - a, a * d, d, e]))
    return points


def test_every_feasible_point_is_a_first_moment():
    """Fixing x to a feasible point x̄ leaves the relaxation feasible, with cost at most the
    program's cost at x̄. A row that cut off the moments of x̄ could make the relaxation infeasible
    or raise its cost, so this checks that no row does. The tolerance covers the ridge on convex
    costs."""
    prog, groups = _bilinear_program()
    x = prog.decision_variables()
    for xbar in _feasible_points(5):
        relaxation = make_relaxation(prog, groups, "pivot")
        relaxation.AddBoundingBoxConstraint(xbar, xbar, x)
        result = MosekSolver().Solve(relaxation)
        assert result.is_success()
        assert result.get_optimal_cost() <= _cost(xbar) + 1e-6


def test_bound_is_below_the_optimal_cost():
    """The relaxation's optimal cost is at most the cost of every feasible point."""
    prog, groups = _bilinear_program()
    result = MosekSolver().Solve(make_relaxation(prog, groups, "pivot"))
    assert result.is_success()
    costs = [_cost(xbar) for xbar in _feasible_points(200)]
    assert result.get_optimal_cost() <= min(costs) + 1e-6


def test_capping_D_leaves_the_optimal_cost_unchanged(monkeypatch: pytest.MonkeyPatch):
    """The relaxation's optimal cost is the same with D_i = min(m_i, D_MAX) and with D_i = m_i, where
    m_i is the smallest nonzero magnitude of a bounding box on x_i. The cap changes D_i for a, b, c
    and e, whose bounding boxes have magnitude above 1. D only picks the basis of the affine set, so
    in exact arithmetic the optimal cost does not depend on D."""
    prog, groups = _bilinear_program()
    capped = MosekSolver().Solve(make_relaxation(prog, groups, "pivot"))
    monkeypatch.setattr(equality_coordinate_moment_relaxation, "D_MAX", np.inf)
    uncapped = MosekSolver().Solve(make_relaxation(prog, groups, "pivot"))
    assert capped.is_success() and uncapped.is_success()
    assert capped.get_optimal_cost() == pytest.approx(uncapped.get_optimal_cost(), abs=1e-6)


def _num_inequality_rows(relaxation: MathematicalProgram) -> int:
    """Returns the number of rows of the linear inequality constraints of relaxation."""
    return sum(b.evaluator().num_constraints() for b in relaxation.linear_constraints())


@pytest.mark.parametrize("fix_d", [False, True])
def test_dropped_rows_leave_the_optimal_cost_unchanged(
    monkeypatch: pytest.MonkeyPatch, fix_d: bool
):
    """The relaxation's optimal cost is the same with and without the rows it leaves out. These are
    the bounds on a, c and d that the rows X_ii ≤ (l + u) x_i − l u imply, and, when fix_d adds
    d = 1, inequality rows that are constant on the affine set of the equality rows and hold there
    with equality, such as the product (1 − d)(d + 1) ≥ 0. The rows left out are implied by the
    others, so they cannot change the optimal cost."""
    prog, groups = _bilinear_program()
    if fix_d:
        prog.AddLinearEqualityConstraint(prog.decision_variables()[3] == 1.0)
    with_drops = make_relaxation(prog, groups, "pivot")
    monkeypatch.setattr(
        equality_coordinate_moment_relaxation,
        "_find_bounds_implied_by_second_moments",
        lambda lower, upper, bounded, G: np.zeros(len(G), dtype=bool),
    )
    monkeypatch.setattr(
        equality_coordinate_moment_relaxation._Rows,
        "_find_constant_rows_that_hold",
        lambda self, M, b: np.zeros(len(b), dtype=bool),
    )
    without_drops = make_relaxation(prog, groups, "pivot")
    assert _num_inequality_rows(with_drops) < _num_inequality_rows(without_drops)
    result_with_drops = MosekSolver().Solve(with_drops)
    result_without_drops = MosekSolver().Solve(without_drops)
    assert result_with_drops.is_success() and result_without_drops.is_success()
    assert result_with_drops.get_optimal_cost() == pytest.approx(
        result_without_drops.get_optimal_cost(), abs=1e-6
    )


def test_unsupported_constraint_raises():
    """A constraint that is not linear, a bounding box, quadratic or a rotated Lorentz cone raises."""
    prog, groups = _bilinear_program()
    prog.AddLorentzConeConstraint(prog.decision_variables()[:3])
    with pytest.raises(ValueError, match="constraints"):
        make_relaxation(prog, groups, "pivot")


def test_rotated_lorentz_cone_gives_the_same_bound():
    """Checks that the relaxation, with the cone as a 2 × 2 positive semidefinite matrix, has the
    optimal cost 0.5 of minimizing s subject to [s; e; 1] ∈ RotatedLorentzCone and 0 ≤ e ≤ 2. The
    cone is s ≥ 0, e ≥ 0 and s e ≥ 1, so the minimum is at e = 2."""
    prog = MathematicalProgram()
    s, e = prog.NewContinuousVariables(2, "x")
    prog.AddBoundingBoxConstraint(0.0, 2.0, e)
    # Drake's type stubs list only the overload with three expressions.
    prog.AddRotatedLorentzConeConstraint(np.array([1.0 * s, 1.0 * e, 1.0]))  # pyright: ignore[reportCallIssue]
    prog.AddLinearCost(1.0 * s)
    result = MosekSolver().Solve(make_relaxation(prog, [Variables(prog.decision_variables())], "pivot"))
    assert result.is_success()
    assert result.get_optimal_cost() == pytest.approx(0.5, abs=1e-6)


def test_rotated_lorentz_cone_with_more_rows_raises():
    """A rotated Lorentz cone with four rows raises."""
    prog = MathematicalProgram()
    # Drake's type stubs list only the overload with three expressions.
    prog.AddRotatedLorentzConeConstraint(prog.NewContinuousVariables(4, "x"))  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError, match="three rows"):
        make_relaxation(prog, [Variables(prog.decision_variables())], "pivot")


def test_unsupported_cost_raises():
    """A cost that is not linear or quadratic raises."""
    prog, groups = _bilinear_program()
    prog.AddL2NormCost(np.eye(2), np.zeros(2), prog.decision_variables()[:2])
    with pytest.raises(ValueError, match="costs"):
        make_relaxation(prog, groups, "pivot")


def test_nonconvex_cost_without_second_moments_raises():
    """A nonconvex cost term on variables without second moments raises."""
    prog, groups = _bilinear_program()
    e = prog.decision_variables()[4]
    prog.AddQuadraticCost(-(e**2))
    with pytest.raises(ValueError, match="nonconvex"):
        make_relaxation(prog, groups, "pivot")


def test_quadratic_constraint_across_groups_raises():
    """A quadratic constraint whose quadratic variables are in no single group raises."""
    prog, groups = _bilinear_program()
    a, e = prog.decision_variables()[[0, 4]]
    prog.AddQuadraticConstraint(a * e, 0.0, 1.0)
    with pytest.raises(ValueError, match="No group holds"):
        make_relaxation(prog, groups, "pivot")


def test_cost_term_across_groups_raises():
    """A quadratic cost term whose variables are in no single group raises."""
    prog, groups = _bilinear_program()
    a, e = prog.decision_variables()[[0, 4]]
    prog.AddQuadraticCost((a + e) ** 2)
    with pytest.raises(ValueError, match="No group holds"):
        make_relaxation(prog, groups, "pivot")


def test_inconsistent_linear_equalities_give_an_infeasible_relaxation():
    """Linear equalities with no solution give a relaxation that MOSEK reports infeasible."""
    prog, groups = _bilinear_program()
    a, b = prog.decision_variables()[:2]
    prog.AddLinearEqualityConstraint(a + b == 3)
    relaxation = make_relaxation(prog, groups, "pivot")
    result = MosekSolver().Solve(relaxation)
    assert result.get_solution_result() == SolutionResult.kInfeasibleConstraints


def test_second_moments_of_requested_pairs():
    """Requesting the pairs (a, d), (e, e) and (b, e) makes b and e need second moments. The groups
    are pruned to {a, c, d}, {b} and {e}, so (a, d) and (e, e) are held and (b, e) is not. At the
    relaxation's optimum, the second moment of ad is c, by the constraint c = ad. The lifted cost
    of (e − 1)² is E − 2e + 1, where E is the second moment of e. It is smallest when E equals its
    lower bound e², so at the optimum E = e²."""
    prog, groups = _bilinear_program()
    a, b, c, d, e = prog.decision_variables()
    relaxation, second_moments = make_relaxation_and_second_moments(
        prog, groups, "pivot", [(a, d), (e, e), (b, e)]
    )
    assert list(second_moments.is_held) == [True, True, False]
    result = MosekSolver().Solve(relaxation)
    assert result.is_success()
    ad, ee, _ = second_moments.coefficients @ result.GetSolution(second_moments.variables)
    assert ad == pytest.approx(result.GetSolution(c), abs=1e-6)
    assert ee == pytest.approx(result.GetSolution(e) ** 2, abs=1e-6)


def test_overlapping_groups_share_the_second_moment_of_a_shared_variable():
    """Checks that the overlapping groups {p, q} and {p, r} give the same bound, −5/4, as the
    single group {p, q, r}, for the program over p, q, r ∈ [−1, 1] with

        p² + q² = 1,  r = p²,  minimize q − r

    whose optimal cost is −5/4, at p² = 3/4, q = −1/2 and r = 3/4. Let P be the second moment of
    p. With the groups {p, q} and {p, r}, the moment matrix of {p, q} gives Q = 1 − P, with Q the
    second moment of q, and so q ≥ −√(1 − P). The moment matrix of {p, r} gives r = P. If both use
    one P, the bound is the minimum of −√(1 − P) − P over P ∈ [0, 1], which is −5/4. If each moment
    matrix had its own P, the one of {p, q} could take P = 0 and the one of {p, r} P = 1, for the
    bound −2."""
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(3, "x")
    p, q, r = x
    prog.AddBoundingBoxConstraint(-1, 1, x)
    prog.AddQuadraticConstraint(p**2 + q**2, 1, 1)
    prog.AddQuadraticConstraint(r - p**2, 0, 0)
    prog.AddLinearCost(q - r)
    p_and_q, p_and_r = Variables(x[:2]), Variables(x[[0, 2]])
    for groups in ([p_and_q, p_and_r], [Variables(x)]):
        result = MosekSolver().Solve(make_relaxation(prog, groups, "pivot"))
        assert result.is_success()
        np.testing.assert_allclose(result.get_optimal_cost(), -1.25, atol=1e-6)
