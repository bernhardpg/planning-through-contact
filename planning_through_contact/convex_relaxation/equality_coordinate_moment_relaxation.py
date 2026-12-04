"""A moment relaxation of a quadratically constrained program, with one moment matrix per group of
variables, written in the coordinates of the affine set of the linear equalities.

Let x ∈ Rⁿ be the program's variables. The linear equalities define the affine set

    {x : the linear equalities hold} = {x* + N w}

where N has full column rank. For a bounding box on x_i, let its magnitude be the largest absolute
value of its finite bounds. Let m_i be the smallest nonzero magnitude of a bounding box on x_i, or 1
if there is none, and let

    D_i = min(m_i, D_MAX)

The columns of diag(D)⁻¹ N are orthonormal. D only picks the bases N and N_g below, whose columns
span the same spaces for every D. In exact arithmetic, the set of x and of moment matrices
T_g S_g T_gᵀ below that the relaxation allows is then the same for every D.

Let B be the set of pairs (i, j) such that x_i x_j appears in a quadratic constraint. A cost term is
a set of variables connected by the nonzero entries of the Hessian of one quadratic cost. A variable
needs second moments if it is in a pair of B, or if it shares a cost term with a variable that needs
second moments.

For a group g with variables x_g, write

    x_g = x*_g + N_g u + V_g v

where the columns of [N_g V_g] span the range of the rows of N for x_g, and the rows of V_g for the
variables that need second moments are zero. Let S_g ⪰ 0 be the moment matrix of (1, u), and let

    T_g = [ 1     0   ]
          [ x*_g  N_g ]

Then T_g S_g T_gᵀ is the moment matrix of (1, x_g) on the variables that need second moments. For
every S_g, T_g S_g T_gᵀ satisfies the products of (1, x_g) with each linear equality whose variables
are all in g.

The relaxation's variables are x, the upper triangle of each S_g, and each v. Its constraints are:

- S_g ⪰ 0 and S_g[0, 0] = 1 for every group
- x_g = x*_g S_g[0, 0] + N_g S_g[1:, 0] + V_g v for every group
- the second moment of x_i x_j equal in every group that holds x_i and x_j, for every pair of
  variables that need second moments
- the linear inequalities on x, except the bounds that the rows X_ii ≤ (l + u) x_i − l u below
  imply, and the linear equalities whose variables are not all in one group
- the quadratic constraints, with each monomial x_i x_j read from the first group that holds x_i and
  x_j
- the products of selected pairs of linear inequalities whose variables are all in one group
- X_ii ≤ (l + u) x_i − l u, the product (u − x_i)(x_i − l) ≥ 0 of the bounds l ≤ x_i ≤ u, for
  every variable x_i that needs second moments and has finite bounds l < u, with X_ii the second
  moment of x_i in the group owner[(i, i)]. With S_g ⪰ 0, every X_ij whose x_i and x_j both have
  such bounds is then bounded.
- each rotated Lorentz cone constraint [a; b; c] ∈ RotatedLorentzCone, with a, b and c affine in x,
  as the equivalent [a c; c b] ⪰ 0. The relaxation then has only linear and positive
  semidefinite constraints. The products of the cone with other constraints are not added.

Two kinds of rows are left out, and the set of x that the relaxation allows stays the same:

- A row x_i ≥ l′ with l′ ≤ l, or x_i ≤ u′ with u′ ≥ u, for a variable x_i with a row
  X_ii ≤ (l + u) x_i − l u. S_g ⪰ 0 gives X_ii ≥ x_i², so that row gives (x_i − l)(x_i − u) ≤ 0,
  which is l ≤ x_i ≤ u.
- An inequality row over the relaxation's variables that is constant on the affine set of the
  relaxation's equality rows and holds there, up to RANK_TOL.

NOTE: A row that holds with equality at every point of that affine set, as 1 − z_k ≥ 0 does when
an equality row fixes z_k = 1, leaves no point that satisfies every inequality strictly, and MOSEK
can then stall near the optimum.

The cost terms that hold a variable that needs second moments are written in the moments in the
same way. The other cost terms stay convex quadratic costs on x.
"""

from typing import Iterator, NamedTuple

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
import scipy.sparse.csgraph
from pydrake.solvers import Binding, MathematicalProgram, QuadraticConstraint
from pydrake.symbolic import Variable, Variables

# A singular value, pivot or coefficient below RANK_TOL times the largest one (or 1, if that is
# smaller) counts as zero when computing a rank or a combination of rows.
RANK_TOL = 1e-9
# A coefficient of a row of the relaxation below ZERO_COEFFICIENT is set to zero.
ZERO_COEFFICIENT = 1e-12
# A convex quadratic cost ½ xᵀQx gets Q + RIDGE · max(1, maxᵢⱼ |Qᵢⱼ|) I.
RIDGE = 1e-10
# The cap D_MAX on every D_i of the module docstring.
#
# NOTE: A variable near 0.2 whose bounding box has magnitude 40 has a coordinate near 0.2 / 40 = 5e-3
# when D_i = 40, and a second moment near 3e-5 in S_g, beside S_g[0, 0] = 1. MOSEK can stop with
# status unknown on programs with such entries. With D_i ≤ 1, the coordinate is at least the
# variable's value.
D_MAX = 1.0
# The number of (row, pair of rows) entries computed at once in the search for implied rows.
IMPLIED_ROWS_BLOCK_ENTRIES = 2_000_000
# The relative tolerance on the squared residual of a row on a pair of rows, below which the row
# and pair are tested for an implied row.
CANDIDATE_TOL = 1e-8
# Two rows count as parallel when g_bb g_cc − g_bc² ≤ PARALLEL_TOL g_bb g_cc, with g_xy the inner
# product of rows x and y.
PARALLEL_TOL = 1e-10


class QuadraticCostPart(NamedTuple):
    """One cost term ½ x_colsᵀ Q x_cols + bᵀ x_cols + c of a quadratic cost."""

    cols: npt.NDArray[np.int_]
    Q: npt.NDArray[np.float64]
    b: npt.NDArray[np.float64]
    c: float


class Quadratic(NamedTuple):
    """The function ½ x_colsᵀ Q x_cols + bᵀ x_cols."""

    cols: npt.NDArray[np.int_]
    Q: npt.NDArray[np.float64]
    b: npt.NDArray[np.float64]


class SecondMoments(NamedTuple):
    """The second moments of pairs of variables, as linear functions of a relaxation's variables.

    - The second moment of pair k is coefficients[k] · variables.
    - is_held[k] is true when the relaxation holds the second moment of pair k. Otherwise
      coefficients[k] is zero.
    """

    coefficients: npt.NDArray[np.float64]
    variables: npt.NDArray[np.object_]
    is_held: npt.NDArray[np.bool_]


def make_relaxation(
    prog: MathematicalProgram, variable_groups: list[Variables], model: str
) -> MathematicalProgram:
    """Returns the moment relaxation of prog, with one moment matrix for every group of
    variable_groups, as make_relaxation_and_second_moments with no pairs builds it. model is not
    used."""
    return make_relaxation_and_second_moments(prog, variable_groups, model, [])[0]


def make_relaxation_and_second_moments(
    prog: MathematicalProgram,
    variable_groups: list[Variables],
    model: str,
    pairs: list[tuple[Variable, Variable]],
) -> tuple[MathematicalProgram, SecondMoments | None]:
    """Returns the moment relaxation of prog, with one moment matrix for every group of
    variable_groups, and the second moments of pairs. model is not used.

    - A variable needs second moments if it is in a pair of pairs, in a product of a quadratic
      constraint, or, repeatedly, in a cost term with a variable that needs second moments.
    - The relaxation holds a pair's second moment when the pair's two variables are in one group
      after each variable is kept only in the groups that use it. The second moment is read from
      the first such group.
    - The second moments are None when the linear equalities have no solution.

    prog may hold only linear, linear equality, bounding box and quadratic constraints, rotated
    Lorentz cone constraints with three rows, and linear and quadratic costs. Every quadratic
    constraint and every cost term must have its variables with nonzero quadratic coefficients in
    one group. A cost term whose variables do not need second moments must be convex. If the linear equalities of prog have no solution, the relaxation is a
    program over the variables of prog with one constraint that no point satisfies, so that a solver
    reports it infeasible.
    """
    x = prog.decision_variables()
    n = len(x)
    index = {v.get_id(): i for i, v in enumerate(x)}
    num_handled = (
        len(prog.linear_constraints())
        + len(prog.linear_equality_constraints())
        + len(prog.bounding_box_constraints())
        + len(prog.quadratic_constraints())
        + len(prog.rotated_lorentz_cone_constraints())
    )
    if num_handled != len(prog.GetAllConstraints()):
        raise ValueError(
            "make_relaxation handles only linear, linear equality, bounding box, quadratic and "
            "rotated Lorentz cone constraints."
        )
    if any(len(b.evaluator().b()) != 3 for b in prog.rotated_lorentz_cone_constraints()):
        raise ValueError("make_relaxation handles only rotated Lorentz cones with three rows.")
    if len(prog.linear_costs()) + len(prog.quadratic_costs()) != len(prog.GetAllCosts()):
        raise ValueError("make_relaxation handles only linear and quadratic costs.")

    A, lb, ub = linear_rows(prog, index, n)
    is_equality = lb == ub
    H = np.hstack([-lb[is_equality, None], A[is_equality]])  # rows [−b, a] with aᵀx = b
    G = _inequality_rows_from_bounds(A[~is_equality], lb[~is_equality], ub[~is_equality])

    B = bilinear_pairs(prog, index, n)
    cost_parts = quadratic_cost_parts(prog, index)
    also_needed = np.zeros(n, dtype=bool)
    for pair in pairs:
        for v in pair:
            also_needed[index[v.get_id()]] = True
    needed = needed_variables(B, cost_parts, also_needed)
    group_lists = pruned_groups(
        prog, index, [sorted(index[v.get_id()] for v in g) for g in variable_groups], cost_parts
    )
    if not _equalities_have_a_solution(H):
        return _infeasible_program(x), None
    xstar, N_all, D = affine_set(prog, index, H, n)
    groups = [Group(g, H, xstar, N_all, D, needed) for g in group_lists]

    # z = (x, S_0 upper triangle, v_0, S_1 upper triangle, v_1, ...).
    offset = n
    for group in groups:
        group.offset = offset
        offset += group.num_s + group.num_v
    num_z = offset
    rows = _Rows(num_z)

    for group in groups:
        rows.add(np.eye(1, group.num_s), np.ones(1), group.s_cols(), equality=True)
    for group in groups:
        rows.add(*group.first_moment_rows(), equality=True)

    owner = _first_group_of_each_pair(groups)
    _add_second_moment_equalities(rows, groups, owner)

    is_within_group = np.zeros(len(H), dtype=bool)
    for group in groups:
        is_within_group |= group.inside_eq
    if (~is_within_group).any():
        rows.add(H[~is_within_group, 1:], -H[~is_within_group, 0], np.arange(n), equality=True)
    lower, upper = _intersect_bounding_boxes(prog, index)
    bounded = _find_variables_with_bounds_on_second_moments(lower, upper, owner)
    implied = _find_bounds_implied_by_second_moments(lower, upper, bounded, G)
    rows.add(G[~implied, 1:], -G[~implied, 0], np.arange(n), equality=False)

    _add_products_of_inequalities(rows, prog, index, groups, G, B)
    _add_quadratic_constraints(rows, prog, index, groups, owner)
    _add_bounds_on_second_moments(rows, groups, lower, upper, bounded)

    cost = np.zeros(num_z)
    constant = 0.0
    convex_parts = []
    lifted_parts = []
    for part in cost_parts:
        constant += part.c
        if needed[part.cols].any():
            lifted_parts.append(Quadratic(part.cols, part.Q, part.b))
        else:
            convex_parts.append(part)
    if lifted_parts:
        cost += _lift_quadratics(lifted_parts, groups, owner, num_z).sum(axis=0)
    for binding in prog.linear_costs():
        e = binding.evaluator()
        np.add.at(cost, _columns(binding, index), e.a())
        constant += e.b()

    relaxation = MathematicalProgram()
    relaxation.AddDecisionVariables(x)
    S_vars, v_vars = [], []
    for gi, group in enumerate(groups):
        S_vars.append(relaxation.NewContinuousVariables(group.num_s, f"S{gi}"))
        v_vars.append(relaxation.NewContinuousVariables(group.num_v, f"v{gi}"))
    z = np.concatenate([x] + [block for pair in zip(S_vars, v_vars) for block in pair])
    rows.add_to(relaxation, z)
    for group, S in zip(groups, S_vars):
        k = 1 + group.d
        matrix = np.empty((k, k), dtype=object)
        matrix[group.iu] = S
        matrix[group.iu[1], group.iu[0]] = S
        relaxation.AddPositiveSemidefiniteConstraint(matrix)
    for binding in prog.rotated_lorentz_cone_constraints():
        _add_rotated_lorentz_cone_as_psd(relaxation, binding)
    nonzero = np.flatnonzero(cost)
    relaxation.AddLinearCost(cost[nonzero], constant, z[nonzero])
    for part in convex_parts:
        _add_convex_quadratic_cost(relaxation, part, x)
    coefficients = np.zeros((len(pairs), num_z))
    is_held = np.zeros(len(pairs), dtype=bool)
    for k, (vi, vj) in enumerate(pairs):
        i, j = sorted((index[vi.get_id()], index[vj.get_id()]))
        if (i, j) not in owner:
            continue
        group = groups[owner[(i, j)]]
        C = np.zeros((1 + group.m, 1 + group.m))
        C[1 + group.pos[i], 1 + group.pos[j]] += 0.5
        C[1 + group.pos[j], 1 + group.pos[i]] += 0.5
        coefficients[k, group.s_cols()] = group.reduce(C)
        is_held[k] = True
    used = np.flatnonzero(np.abs(coefficients).max(axis=0, initial=0.0) > 0)
    return relaxation, SecondMoments(coefficients[:, used], z[used], is_held)


class _Rows:
    """Rows r z = rhs and r z ≥ rhs over the relaxation's variables z, added in blocks."""

    def __init__(self, num_z: int):
        self.num_z = num_z
        # For equality and inequality rows: the row, column and value of every nonzero
        # coefficient, in blocks, and the number of rows so far.
        self.nonzeros: dict[bool, tuple[list, list, list]] = {True: ([], [], []), False: ([], [], [])}
        self.num_rows = {True: 0, False: 0}
        self.rhs: dict[bool, list[npt.NDArray[np.float64]]] = {True: [], False: []}

    def add(
        self,
        coefficients: npt.NDArray[np.float64],
        rhs: npt.NDArray[np.float64],
        cols: npt.NDArray[np.int_],
        equality: bool,
    ) -> None:
        """Adds the rows coefficients z[cols] = rhs, or ≥ rhs if equality is false."""
        coefficients = np.atleast_2d(coefficients)
        nonzero_rows, nonzero_columns = np.nonzero(coefficients)
        rows, columns, values = self.nonzeros[equality]
        rows.append(nonzero_rows + self.num_rows[equality])
        columns.append(cols[nonzero_columns])
        values.append(coefficients[nonzero_rows, nonzero_columns])
        self.num_rows[equality] += coefficients.shape[0]
        self.rhs[equality].append(np.atleast_1d(rhs))

    def matrix(self, equality: bool) -> scipy.sparse.csr_matrix:
        """Returns the coefficients of the equality rows, or of the inequality rows, over z."""
        rows, columns, values = (np.concatenate(parts) for parts in self.nonzeros[equality])
        return scipy.sparse.csr_matrix(
            (values, (rows, columns)), shape=(self.num_rows[equality], self.num_z)
        )

    def add_to(self, relaxation: MathematicalProgram, z: npt.NDArray[np.object_]) -> None:
        """Adds the rows to relaxation, after these steps:

        - Coefficients below ZERO_COEFFICIENT are set to zero.
        - Rows that are then zero and hold up to RANK_TOL are dropped.
        - Inequality rows that are constant on the affine set of the equality rows and hold there,
          up to RANK_TOL, are dropped.
        - Each other row is scaled to a largest absolute coefficient of 1.
        """
        for equality in (True, False):
            if not self.rhs[equality]:
                continue
            M = self.matrix(equality)
            b = np.concatenate(self.rhs[equality])
            M.data[np.abs(M.data) < ZERO_COEFFICIENT] = 0.0
            M.eliminate_zeros()
            scale = np.asarray(abs(M).max(axis=1).todense()).ravel()
            # A zero row is 0 = b or 0 ≥ b, which holds when |b| ≤ RANK_TOL or b ≤ RANK_TOL.
            holds_at_zero = (np.abs(b) <= RANK_TOL) if equality else (b <= RANK_TOL)
            kept = (scale > 0) | ~holds_at_zero
            if not equality and self.rhs[True]:
                kept &= ~self._find_constant_rows_that_hold(M, b)
            scale[scale == 0] = 1.0
            M = (scipy.sparse.diags(1.0 / scale[kept]) @ M[kept]).tocsr()
            b = b[kept] / scale[kept]
            if equality:
                relaxation.AddLinearEqualityConstraint(M, b, z)
            else:
                relaxation.AddLinearConstraint(M, b, np.full(len(b), np.inf), z)

    def _find_constant_rows_that_hold(
        self, M: scipy.sparse.csr_matrix, b: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.bool_]:
        """Returns which inequality rows M[r] z ≥ b[r] are constant on the affine set of the
        equality rows and hold there, up to RANK_TOL.

        Let E z = e be the equality rows, and let E = U Σ Vᵀ be the singular value decomposition of
        E truncated to its rank, and let z* = V Σ⁻¹ Uᵀ e, a point of {z : E z = e}. Row r is
        constant on that set when it lies in the row space of E, and its value there is then
        M[r] z*. The row counts as constant when every entry of M[r] − M[r] V Vᵀ is at most
        RANK_TOL · max(1, maxⱼ |M[r, j]|), and as holding when M[r] z* ≥ b[r] − RANK_TOL ·
        max(1, |b[r]|).

        The rank counts the singular values of E greater than RANK_TOL · max(1, σ₀), with σ₀ the
        largest. U, Σ and V are assembled from the singular value decompositions of the blocks of
        E, the connected components of the graph that links row i and column j when E[i, j] ≠ 0.
        """
        E = self.matrix(True)
        e = np.concatenate(self.rhs[True])
        num_columns = self.num_z
        blocks = _svd_by_blocks(E)
        largest = max((block.singular_values[0] for block in blocks if len(block.singular_values)), default=0.0)
        V_parts = []
        z_star = np.zeros(num_columns)
        for block in blocks:
            rank = _rank(block.singular_values, largest)
            V_block = block.Vt[:rank].T
            V_part = np.zeros((num_columns, rank))
            V_part[block.columns] = V_block
            V_parts.append(V_part)
            # z* = V Σ⁻¹ Uᵀ e
            z_star[block.columns] += V_block @ ((block.U[:, :rank].T @ e[block.rows]) / block.singular_values[:rank])
        V = np.hstack(V_parts) if V_parts else np.zeros((num_columns, 0))
        M_dense = M.toarray()
        residual = M_dense - (M_dense @ V) @ V.T
        largest_coefficient = np.maximum(np.abs(M_dense).max(axis=1), 1.0)
        is_constant = np.abs(residual).max(axis=1) <= RANK_TOL * largest_coefficient
        values = np.full(len(b), -np.inf)
        values[is_constant] = M_dense[is_constant] @ z_star
        return is_constant & (values >= b - RANK_TOL * np.maximum(1.0, np.abs(b)))


class _BlockSvd(NamedTuple):
    """The singular value decomposition E[rows][:, columns] = U diag(singular_values) Vt of one
    block of a matrix E."""

    rows: npt.NDArray[np.int_]
    columns: npt.NDArray[np.int_]
    U: npt.NDArray[np.float64]
    singular_values: npt.NDArray[np.float64]
    Vt: npt.NDArray[np.float64]


def _svd_by_blocks(E: scipy.sparse.csr_matrix) -> list[_BlockSvd]:
    """Returns the singular value decompositions of the blocks of E.

    Let the graph of E have the rows and the columns of E as nodes, and an edge between row i and
    column j when E[i, j] ≠ 0. Each connected component of this graph with at least one row and
    one column gives one block, E restricted to the component's rows and columns. E is block
    diagonal after permuting its rows and columns, so:

    - the singular values of E are those of the blocks, plus zeros
    - the right singular vectors of E with nonzero singular values are those of the blocks, with
      each block's vectors placed in the block's columns and zero elsewhere

    Each block is decomposed with the divide-and-conquer SVD (gesdd), or with the QR-iteration SVD
    (gesvd) when gesdd fails to converge.
    """
    num_rows, _ = E.get_shape()
    graph = scipy.sparse.bmat([[None, E], [E.T, None]], format="csr")
    num_components, component = scipy.sparse.csgraph.connected_components(graph, directed=False)

    def nodes_by_component(components: npt.NDArray[np.int_]) -> list[npt.NDArray[np.int_]]:
        order = np.argsort(components, kind="stable")
        return np.split(order, np.cumsum(np.bincount(components, minlength=num_components))[:-1])

    blocks = []
    for rows, columns in zip(nodes_by_component(component[:num_rows]), nodes_by_component(component[num_rows:])):
        if len(rows) == 0 or len(columns) == 0:
            continue
        E_block = E[rows][:, columns].toarray()
        try:
            U, singular_values, Vt = scipy.linalg.svd(E_block, full_matrices=False, lapack_driver="gesdd")
        except np.linalg.LinAlgError:
            U, singular_values, Vt = scipy.linalg.svd(E_block, full_matrices=False, lapack_driver="gesvd")
        blocks.append(_BlockSvd(rows, columns, U, singular_values, Vt))
    return blocks


class Group:
    """The coordinates of one group's variables x_g = x*_g + N_g u + V_g v, where S_g is the moment
    matrix of (1, u) and v has no moments.

    Here {x* + N w} is the affine set of the linear equalities, and x*_g holds the rows of x* for g.
    The columns of [N_g V_g] span the range of the rows of N for g, and u ∈ R^d.

    The attribute V is V_g, and the attribute T is

        T = [ 1     0   ]
            [ x*_g  N_g ]

    The rows of V for the variables that need second moments are zero, so the moment matrix of
    (1, x_g) on those variables is T S_g Tᵀ.
    """

    def __init__(
        self,
        g: list[int],
        H: npt.NDArray[np.float64],
        xstar: npt.NDArray[np.float64],
        N_all: npt.NDArray[np.float64],
        D: npt.NDArray[np.float64],
        needed: npt.NDArray[np.bool_],
    ):
        """g holds the indices of the group's variables in x. H has rows [−b, a] with aᵀx = b.
        The affine set of the linear equalities is {xstar + N_all w}, with diag(D)⁻¹ N_all
        orthonormal. needed[i] says whether x_i needs second moments."""
        self.g = np.array(g, dtype=int)
        self.m = len(g)
        self.pos = {int(i): a for a, i in enumerate(g)}
        self.needed = needed
        outside = np.ones(H.shape[1] - 1, dtype=bool)
        outside[self.g] = False
        # inside_eq[r] is true when the linear equality H[r] has all its variables in g.
        self.inside_eq = ~np.any(H[:, 1:][:, outside] != 0, axis=1)
        # N is the range of the rows of N_all for g, with diag(D_g)⁻¹ N orthonormal.
        D = D[self.g]
        left, s, _ = np.linalg.svd(N_all[self.g] / D[:, None], full_matrices=False)
        N = D[:, None] * left[:, : _rank(s)]
        # N_g = N vt[:r]ᵀ, where r is the rank of the rows of N for the variables that need second
        # moments. V = N vt[r:]ᵀ, whose rows for those variables are zero.
        self.V = np.zeros((self.m, 0))
        if N.shape[1] > 0:
            needed_rows = N[needed[self.g]]
            if len(needed_rows):
                _, s, vt = np.linalg.svd(needed_rows, full_matrices=True)
                r = _rank(s)
            else:
                vt, r = np.eye(N.shape[1]), 0
            self.V = N @ vt[r:].T
            self.V[needed[self.g]] = 0.0
            self.V[np.abs(self.V) < ZERO_COEFFICIENT] = 0.0
            N = N @ vt[:r].T
        self.num_v = self.V.shape[1]
        self.d = N.shape[1]
        T = np.zeros((1 + self.m, 1 + self.d))
        T[0, 0] = 1.0
        T[1:, 0] = xstar[self.g]
        T[1:, 1:] = N
        T[np.abs(T) < ZERO_COEFFICIENT] = 0.0
        self.T = T
        self.iu = np.triu_indices(1 + self.d)
        self.num_s = len(self.iu[0])
        # The index of the group's first variable in the relaxation's variables z, set by
        # make_relaxation.
        self.offset: int | None = None

    def s_cols(self) -> npt.NDArray[np.int_]:
        """Returns the columns of z that hold the upper triangle of S_g."""
        return np.arange(self.offset, self.offset + self.num_s)

    def v_cols(self) -> npt.NDArray[np.int_]:
        """Returns the columns of z that hold v."""
        return np.arange(self.offset + self.num_s, self.offset + self.num_s + self.num_v)

    def first_moment_rows(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int_]]:
        """Returns (coefficients, rhs, cols) of the rows x_g − T[1:] S_g[:, 0] − V v = 0."""
        first = np.zeros((self.m, self.num_s))
        column = {(i, j): t for t, (i, j) in enumerate(zip(*self.iu))}
        for j in range(1 + self.d):
            first[:, column[(0, j)]] = self.T[1:, j]
        coefficients = np.hstack([np.eye(self.m), -first, -self.V])
        cols = np.concatenate([self.g, self.s_cols(), self.v_cols()])
        return coefficients, np.zeros(self.m), cols

    def needed_pairs(self) -> Iterator[tuple[int, int]]:
        """Yields the pairs (a, b), a ≤ b, of positions in g whose variables both need second
        moments."""
        for a in range(self.m):
            for b in range(a, self.m):
                if self.needed[self.g[a]] and self.needed[self.g[b]]:
                    yield a, b

    def reduce(self, C: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Returns the coefficients c over the upper triangle of S_g with c · S_g = ⟨C, T S_g Tᵀ⟩,
        for a symmetric C over the basis (1, x_g) that is zero on the variables that do not need
        second moments."""
        return self.reduce_many(C[None])[0]

    def reduce_many(self, C: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Returns reduce(C[k]) for every matrix C[k] of the stack C, one row per k."""
        return _upper_triangle_coefficients(self.T.T @ C @ self.T, self.iu)


def linear_rows(
    prog: MathematicalProgram, index: dict[int, int], n: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns (A, lb, ub) with lb ≤ A x ≤ ub the linear constraints of prog, with each bounding
    box as rows. index maps a variable's id to its index in x, and n is the length of x."""
    As, lbs, ubs = [], [], []
    for binding in list(prog.linear_constraints()) + list(prog.linear_equality_constraints()):
        e = binding.evaluator()
        dense = np.asarray(e.GetDenseA())
        full = np.zeros((dense.shape[0], n))
        np.add.at(full.T, _columns(binding, index), dense.T)
        As.append(full)
        lbs.append(e.lower_bound())
        ubs.append(e.upper_bound())
    for binding in prog.bounding_box_constraints():
        e = binding.evaluator()
        cols = _columns(binding, index)
        full = np.zeros((len(cols), n))
        full[np.arange(len(cols)), cols] = 1.0
        As.append(full)
        lbs.append(e.lower_bound())
        ubs.append(e.upper_bound())
    return np.vstack(As), np.concatenate(lbs), np.concatenate(ubs)


def bilinear_pairs(
    prog: MathematicalProgram, index: dict[int, int], n: int
) -> npt.NDArray[np.bool_]:
    """Returns B with B[i, j] true when x_i x_j appears in a quadratic constraint of prog. index
    maps a variable's id to its index in x, and n is the length of x."""
    B = np.zeros((n, n), dtype=bool)
    for binding in prog.quadratic_constraints():
        cols = _columns(binding, index)
        nonzero = np.argwhere(np.asarray(binding.evaluator().Q()) != 0)
        B[cols[nonzero[:, 0]], cols[nonzero[:, 1]]] = True
    return B


def quadratic_cost_parts(
    prog: MathematicalProgram, index: dict[int, int]
) -> list[QuadraticCostPart]:
    """Returns the quadratic costs of prog split into cost terms, the sets of variables connected by
    the nonzero entries of one cost's Hessian Q. Each cost's constant goes on its last term. index
    maps a variable's id to its index in x."""
    parts = []
    for binding in prog.quadratic_costs():
        e = binding.evaluator()
        cols = _columns(binding, index)
        Q = np.asarray(e.Q())
        count, label = scipy.sparse.csgraph.connected_components(
            scipy.sparse.csr_matrix(Q != 0), directed=False
        )
        for part in range(count):
            selected = label == part
            c = e.c() if part == count - 1 else 0.0
            parts.append(
                QuadraticCostPart(cols[selected], Q[np.ix_(selected, selected)], e.b()[selected], c)
            )
    return parts


def needed_variables(
    B: npt.NDArray[np.bool_],
    cost_parts: list[QuadraticCostPart],
    also_needed: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """Returns which variables need second moments: those in a pair of B or with also_needed true,
    and, repeatedly, those that share a cost term of cost_parts with a variable that needs second
    moments."""
    needed = B.any(axis=0) | B.any(axis=1) | also_needed
    changed = True
    while changed:
        changed = False
        for part in cost_parts:
            if np.any(part.Q != 0) and needed[part.cols].any() and not needed[part.cols].all():
                needed[part.cols] = True
                changed = True
    return needed


def pruned_groups(
    prog: MathematicalProgram,
    index: dict[int, int],
    group_lists: list[list[int]],
    cost_parts: list[QuadraticCostPart],
) -> list[list[int]]:
    """Returns group_lists with each variable kept only in the groups that use it.

    A group uses a variable if the group owns a quadratic constraint in which the variable has a
    nonzero quadratic coefficient, or a cost term of cost_parts that holds the variable. A variable
    that no group uses stays in the first group that holds it. The owner is:

    - for a quadratic constraint, the first group that holds all its variables, or if none does, the
      first group that holds its variables with nonzero quadratic coefficients
    - for a cost term, of the groups that hold it, the one that already uses most of its variables,
      the first one on a tie

    index maps a variable's id to its index in x, and group_lists holds the indices in x of each
    group's variables.
    """
    sets = [set(g) for g in group_lists]
    used: list[set[int]] = [set() for _ in group_lists]
    for binding in prog.quadratic_constraints():
        cols = _columns(binding, index)
        quadratic = set(cols[np.any(np.asarray(binding.evaluator().Q()) != 0, axis=1)].tolist())
        holding = [gi for gi, gs in enumerate(sets) if gs >= set(cols.tolist())]
        if not holding:
            holding = [gi for gi, gs in enumerate(sets) if gs >= quadratic]
        if not holding:
            raise ValueError(
                f"No group holds the variables with nonzero quadratic coefficients of {binding}. "
                "Put them in one group."
            )
        used[holding[0]] |= quadratic
    for part in cost_parts:
        if not np.any(part.Q != 0):
            continue
        variables = set(part.cols.tolist())
        holding = [gi for gi, gs in enumerate(sets) if gs >= variables]
        if not holding:
            raise ValueError(
                f"No group holds the variables {sorted(variables)} of a quadratic cost term. "
                "Put them in one group."
            )
        owner = max(holding, key=lambda gi: (len(used[gi] & variables), -gi))
        used[owner] |= variables
    anywhere = set().union(*used)
    first = {}
    for gi, g in enumerate(group_lists):
        for i in g:
            first.setdefault(i, gi)
    return [
        sorted(i for i in g if i in used[gi] or (i not in anywhere and first[i] == gi))
        for gi, g in enumerate(group_lists)
    ]


def _equalities_have_a_solution(H: npt.NDArray[np.float64]) -> bool:
    """Returns whether aᵀx = b for every row [−b, a] of H has a solution, to within RANK_TOL."""
    A_eq, b_eq = H[:, 1:], -H[:, 0]
    xstar = np.linalg.lstsq(A_eq, b_eq, rcond=None)[0]
    residual = np.abs(A_eq @ xstar - b_eq).max(initial=0.0)
    return bool(residual <= RANK_TOL * max(1.0, np.abs(b_eq).max(initial=0.0)))


def _infeasible_program(x: npt.NDArray[np.object_]) -> MathematicalProgram:
    """Returns a program over x with the constraint 0 ≥ 1."""
    relaxation = MathematicalProgram()
    relaxation.AddDecisionVariables(x)
    relaxation.AddLinearConstraint(np.zeros((1, 1)), np.ones(1), np.full(1, np.inf), x[:1])
    return relaxation


def affine_set(
    prog: MathematicalProgram, index: dict[int, int], H: npt.NDArray[np.float64], n: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns (x*, N, D) with {x : aᵀx = b for every row [−b, a] of H} = {x* + N w}.

    For a bounding box of prog on x_i, let its magnitude be the largest absolute value of its finite
    bounds. Let m_i be the smallest nonzero magnitude of a bounding box on x_i, or 1 if there is
    none. Then D_i = min(m_i, D_MAX), and the columns of diag(D)⁻¹ N are orthonormal. The argument
    index maps a variable's id to its index in x, and n is the length of x.
    """
    A_eq, b_eq = H[:, 1:], -H[:, 0]
    xstar = np.linalg.lstsq(A_eq, b_eq, rcond=None)[0]
    residual = np.abs(A_eq @ xstar - b_eq).max(initial=0.0)
    if residual > RANK_TOL * max(1.0, np.abs(b_eq).max(initial=0.0)):
        raise ValueError(
            f"The linear equalities of the program have no solution (residual {residual:.2e})."
        )
    D = np.ones(n)
    has_bound = np.zeros(n, dtype=bool)
    for binding in prog.bounding_box_constraints():
        e = binding.evaluator()
        for v, lo, hi in zip(binding.variables(), e.lower_bound(), e.upper_bound()):
            magnitude = max(
                abs(lo) if np.isfinite(lo) else 0.0, abs(hi) if np.isfinite(hi) else 0.0
            )
            i = index[v.get_id()]
            if magnitude > 0:
                D[i] = min(D[i], magnitude) if has_bound[i] else magnitude
                has_bound[i] = True
    D = np.minimum(D, D_MAX)
    return xstar, D[:, None] * scipy.linalg.null_space(A_eq * D[None, :], rcond=RANK_TOL), D


def _add_rotated_lorentz_cone_as_psd(relaxation: MathematicalProgram, binding: Binding) -> None:
    """Adds [a; b; c] ∈ RotatedLorentzCone, with (a, b, c) = A y + d over the binding's variables y,
    as a matrix M = [a c; c b] of new variables with M ⪰ 0. Both constraints are a ≥ 0, b ≥ 0 and
    a b ≥ c²."""
    evaluator = binding.evaluator()
    a, b, c = evaluator.A().toarray() @ binding.variables() + evaluator.b()
    M = relaxation.NewSymmetricContinuousVariables(2, "M")
    relaxation.AddPositiveSemidefiniteConstraint(M)
    for entry, value in ((M[0, 0], a), (M[1, 1], b), (M[0, 1], c)):
        relaxation.AddLinearEqualityConstraint(entry - value == 0)


def _columns(binding: Binding, index: dict[int, int]) -> npt.NDArray[np.int_]:
    """Returns the indices in x of the variables of binding."""
    return np.array([index[v.get_id()] for v in binding.variables()], dtype=int)


def _rank(s: npt.NDArray[np.float64], largest: float | None = None) -> int:
    """Returns the number of singular values or pivots in s that are greater than
    RANK_TOL · max(1, |largest|). If largest is None, it is s₀, for s sorted by decreasing
    magnitude."""
    if len(s) == 0:
        return 0
    top = s[0] if largest is None else largest
    return int(np.sum(np.abs(s) > RANK_TOL * max(1.0, abs(top))))


def _upper_triangle_coefficients(
    R: npt.NDArray[np.float64], iu: tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]
) -> npt.NDArray[np.float64]:
    """Returns, for every matrix R[k] of the stack R, the coefficients c over the upper triangle iu
    of a symmetric S with c · S = ⟨R[k], S⟩."""
    R = R + R.transpose(0, 2, 1)
    k = R.shape[1]
    R[:, np.arange(k), np.arange(k)] *= 0.5
    return R[:, iu[0], iu[1]]


def _inequality_rows_from_bounds(
    A: npt.NDArray[np.float64], lb: npt.NDArray[np.float64], ub: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Returns the rows [c, a] with c + aᵀx ≥ 0, one for each finite side of lb ≤ A x ≤ ub."""
    out = []
    for r in range(len(A)):
        if np.isfinite(lb[r]):
            out.append(np.concatenate([[-lb[r]], A[r]]))
        if np.isfinite(ub[r]):
            out.append(np.concatenate([[ub[r]], -A[r]]))
    return np.array(out).reshape(len(out), 1 + A.shape[1])


def _first_group_of_each_pair(groups: list[Group]) -> dict[tuple[int, int], int]:
    """Returns, for every pair (i, j), i ≤ j, of variables that need second moments and are in one
    group, the index of the first such group."""
    owner: dict[tuple[int, int], int] = {}
    for gi, group in enumerate(groups):
        for a, b in group.needed_pairs():
            owner.setdefault((int(group.g[a]), int(group.g[b])), gi)
    return owner


def _add_second_moment_equalities(
    rows: _Rows, groups: list[Group], owner: dict[tuple[int, int], int]
) -> None:
    """Adds, for every pair of variables x_i, x_j that need second moments, the row that sets the
    moment of x_i x_j in each group that holds them equal to that in the group owner[(i, j)]."""
    for gi, group in enumerate(groups):
        shared: dict[int, list[tuple[int, int]]] = {}
        for a, b in group.needed_pairs():
            o = owner[(int(group.g[a]), int(group.g[b]))]
            if o != gi:
                shared.setdefault(o, []).append((a, b))
        for o, pairs in shared.items():
            other = groups[o]
            C1 = np.zeros((len(pairs), 1 + group.m, 1 + group.m))
            C2 = np.zeros((len(pairs), 1 + other.m, 1 + other.m))
            for t, (a, b) in enumerate(pairs):
                C1[t, 1 + a, 1 + b] += 0.5
                C1[t, 1 + b, 1 + a] += 0.5
                oa, ob = other.pos[int(group.g[a])], other.pos[int(group.g[b])]
                C2[t, 1 + oa, 1 + ob] += 0.5
                C2[t, 1 + ob, 1 + oa] += 0.5
            R = np.hstack([group.reduce_many(C1), -other.reduce_many(C2)])
            R[np.abs(R) < ZERO_COEFFICIENT] = 0.0
            R = _select_independent_rows(R)
            cols = np.concatenate([group.s_cols(), other.s_cols()])
            rows.add(R, np.zeros(len(R)), cols, equality=True)


def _add_bounds_on_second_moments(
    rows: _Rows,
    groups: list[Group],
    lower: npt.NDArray[np.float64],
    upper: npt.NDArray[np.float64],
    bounded: list[tuple[int, int]],
) -> None:
    """Adds (l + u) x_i − X_ii ≥ l u, with l = lower[i] and u = upper[i], for every pair (i, o) of
    bounded, with X_ii read from the group o."""
    per_group: dict[int, list[int]] = {}
    for i, o in bounded:
        per_group.setdefault(o, []).append(i)
    for o, variables in per_group.items():
        group = groups[o]
        C = np.zeros((len(variables), 1 + group.m, 1 + group.m))
        for t, i in enumerate(variables):
            C[t, 1 + group.pos[i], 1 + group.pos[i]] = 1.0
        second_moments = group.reduce_many(C)
        lo, hi = lower[variables], upper[variables]
        coefficients = np.hstack([np.diag(lo + hi), -second_moments])
        cols = np.concatenate([np.array(variables, dtype=int), group.s_cols()])
        rows.add(coefficients, lo * hi, cols, equality=False)


def _intersect_bounding_boxes(
    prog: MathematicalProgram, index: dict[int, int]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the lower and upper bound of each variable, the intersection of the bounding box
    constraints of prog. The argument index maps a variable's id to its index in x."""
    n = len(index)
    lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
    for binding in prog.bounding_box_constraints():
        cols = _columns(binding, index)
        evaluator = binding.evaluator()
        lower[cols] = np.maximum(lower[cols], evaluator.lower_bound())
        upper[cols] = np.minimum(upper[cols], evaluator.upper_bound())
    return lower, upper


def _find_variables_with_bounds_on_second_moments(
    lower: npt.NDArray[np.float64],
    upper: npt.NDArray[np.float64],
    owner: dict[tuple[int, int], int],
) -> list[tuple[int, int]]:
    """Returns (i, owner[(i, i)]) for every variable x_i that needs second moments, that is, every i
    with (i, i) in owner, and has finite bounds lower[i] < upper[i]."""
    return [
        (i, o)
        for (i, j), o in owner.items()
        if i == j and np.isfinite(lower[i]) and np.isfinite(upper[i]) and lower[i] < upper[i]
    ]


def _find_bounds_implied_by_second_moments(
    lower: npt.NDArray[np.float64],
    upper: npt.NDArray[np.float64],
    bounded: list[tuple[int, int]],
    G: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_]:
    """Returns which rows [c, a] of G, c + aᵀx ≥ 0, are bounds x_i ≥ l′ with l′ ≤ l or x_i ≤ u′
    with u′ ≥ u, up to RANK_TOL, on a variable x_i of a pair (i, o) of bounded, with l = lower[i]
    and u = upper[i].

    The relaxation holds X_ii ≤ (l + u) x_i − l u for each such x_i, and its moment matrix ⪰ 0
    implies X_ii ≥ x_i². So (x_i − l)(x_i − u) ≤ 0, which is l ≤ x_i ≤ u, and it implies these
    rows.
    """
    has_bound_row = np.zeros(len(lower), dtype=bool)
    has_bound_row[[i for i, _ in bounded]] = True
    A = G[:, 1:]
    is_nonzero = A != 0
    implied = np.zeros(len(G), dtype=bool)
    rows = np.flatnonzero(is_nonzero.sum(axis=1) == 1)
    variables = is_nonzero[rows].argmax(axis=1)
    rows, variables = rows[has_bound_row[variables]], variables[has_bound_row[variables]]
    # With a = A[r, i] and c = G[r, 0], the row is a x_i ≥ −c, so x_i ≥ −c / a if a > 0 and
    # x_i ≤ −c / a if a < 0.
    a = A[rows, variables]
    bound = -G[rows, 0] / a
    tolerance = RANK_TOL * np.maximum(1.0, np.abs(bound))
    implied[rows] = np.where(a > 0, bound <= lower[variables] + tolerance, bound >= upper[variables] - tolerance)
    return implied


def _lift_quadratics(
    quadratics: list[Quadratic],
    groups: list[Group],
    owner: dict[tuple[int, int], int],
    num_z: int,
) -> npt.NDArray[np.float64]:
    """Returns, for each quadratic of quadratics, its row over z, with each monomial x_i x_j read
    from the moment matrix of the group owner[(i, j)], i ≤ j. The rows are stacked in the order of
    quadratics."""
    out = np.zeros((len(quadratics), num_z))
    per_group: dict[int, tuple[list[int], list[npt.NDArray[np.float64]]]] = {}
    for k, (cols, Q, b) in enumerate(quadratics):
        np.add.at(out[k], cols, b)
        local: dict[int, npt.NDArray[np.float64]] = {}
        for a, c in zip(*np.nonzero(Q)):
            i, j = int(cols[a]), int(cols[c])
            o = owner[(i, j) if i <= j else (j, i)]
            group = groups[o]
            C = local.get(o)
            if C is None:
                C = local[o] = np.zeros((1 + group.m, 1 + group.m))
            C[1 + group.pos[i], 1 + group.pos[j]] += 0.5 * Q[a, c]
        for o, C in local.items():
            rows, matrices = per_group.setdefault(o, ([], []))
            rows.append(k)
            matrices.append(0.5 * (C + C.T))
    for o, (rows, matrices) in per_group.items():
        out[np.array(rows)[:, None], groups[o].s_cols()[None, :]] += groups[o].reduce_many(np.stack(matrices))
    return out


def _add_quadratic_constraints(
    rows: _Rows,
    prog: MathematicalProgram,
    index: dict[int, int],
    groups: list[Group],
    owner: dict[tuple[int, int], int],
) -> None:
    """Adds every quadratic constraint lb ≤ ½ xᵀQx + bᵀx ≤ ub of prog as rows over z."""
    bindings = prog.quadratic_constraints()
    if not bindings:
        return
    evaluators: list[QuadraticConstraint] = [binding.evaluator() for binding in bindings]
    lifted = _lift_quadratics(
        [
            Quadratic(_columns(binding, index), np.asarray(e.Q()), np.asarray(e.b()))
            for binding, e in zip(bindings, evaluators)
        ],
        groups,
        owner,
        rows.num_z,
    )
    lo = np.array([e.lower_bound()[0] for e in evaluators])
    hi = np.array([e.upper_bound()[0] for e in evaluators])
    all_z = np.arange(rows.num_z)
    is_equality = lo == hi
    if is_equality.any():
        rows.add(lifted[is_equality], lo[is_equality], all_z, equality=True)
    # The rows (row, rhs) of row ≥ rhs, in the order of the constraints, with the row of a finite
    # lower bound before the row of a finite upper bound.
    inequalities = [
        (sign * lifted[k], sign * bound)
        for k in np.flatnonzero(~is_equality)
        for sign, bound in ((1.0, lo[k]), (-1.0, hi[k]))
        if np.isfinite(bound)
    ]
    if inequalities:
        rows.add(
            np.array([row for row, _ in inequalities]),
            np.array([rhs for _, rhs in inequalities]),
            all_z,
            equality=False,
        )


def _add_convex_quadratic_cost(
    relaxation: MathematicalProgram, part: QuadraticCostPart, x: npt.NDArray[np.object_]
) -> None:
    """Adds the cost ½ x_colsᵀ Q′ x_cols + bᵀ x_cols to relaxation, where Q′ = sym(Q) + ρ I and
    ρ = RIDGE · max(1, maxᵢⱼ |Qᵢⱼ|), so the cost exceeds that of Q by a relative amount of order ρ.

    NOTE: MOSEK rejects a Q with an eigenvalue of −1e-14 as nonconvex. The ridge ρ I makes such a Q
    positive definite.
    """
    Q = 0.5 * (part.Q + part.Q.T)
    ridge = RIDGE * max(1.0, np.abs(Q).max())
    if np.linalg.eigvalsh(Q).min(initial=0.0) < -ridge:
        raise ValueError(
            f"The quadratic cost term on x{part.cols.tolist()} is nonconvex, and its variables "
            "have no second moments. Put them in a quadratic constraint or a cost term with a "
            "variable that has second moments."
        )
    Q_ridge = Q + ridge * np.eye(len(part.cols))
    relaxation.AddQuadraticCost(Q_ridge, part.b, x[part.cols], is_convex=True)


def _select_independent_rows(R: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns a subset of the rows of R that spans the row space of R."""
    if len(R) == 0:
        return R
    _, r, piv = scipy.linalg.qr(R.T, mode="economic", pivoting=True)
    return R[np.sort(piv[: _rank(np.diag(r))])]


def _find_implied_rows(R: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Returns which rows of R are implied by two other rows, for rows that are linear forms in
    (1, u) constrained to be ≥ 0.

    Row a is implied when R[a] = λ₁ R[b] + λ₂ R[c] + λ₀ 𝐞₀ with λ ≥ 0, up to RANK_TOL, for rows
    b, c ≠ a. Then R[a] (1, u) ≥ 0 holds whenever R[b] (1, u) ≥ 0 and R[c] (1, u) ≥ 0, since
    𝐞₀ (1, u) = 1. Rows are checked in order, and a row found implied does not imply later rows, so
    of two equal rows one stays.

    The test of a row a and a pair (b, c) takes the least squares λ of R[a] on [R[b] R[c] 𝐞₀] and
    checks λ > −RANK_TOL and |λ₁ R[b] + λ₂ R[c] + λ₀ 𝐞₀ − R[a]| < RANK_TOL entrywise. The test runs
    only on the rows and pairs that _find_implied_row_candidates returns.
    """
    m, _ = R.shape
    if m < 3:
        return np.zeros(m, dtype=bool)
    pairs = _row_pairs(R)
    a, p = _find_implied_row_candidates(pairs)
    is_combination = _is_nonnegative_combination(R, pairs, a, p)
    a, p = a[is_combination], p[is_combination]
    order = np.argsort(a, kind="stable")
    a, p = a[order], p[order]
    starts = np.searchsorted(a, np.arange(m + 1))
    implied = np.zeros(m, dtype=bool)
    for row in range(m):
        pairs_of_row = p[starts[row] : starts[row + 1]]
        implied[row] = bool(np.any(~implied[pairs.b[pairs_of_row]] & ~implied[pairs.c[pairs_of_row]]))
    return implied


class _RowPairs(NamedTuple):
    """The pairs (b, c), b < c, of the rows of a matrix R, and the Gram matrix of R without its first
    column.

    Let U be R without its first column and g_xy = U[x]·U[y]. Per pair:

    - g_bb, g_cc and g_bc are the inner products of U[b] and U[c]
    - det = g_bb g_cc − g_bc²
    - is_parallel is true when det ≤ PARALLEL_TOL g_bb g_cc
    """

    b: npt.NDArray[np.int_]
    c: npt.NDArray[np.int_]
    gram: npt.NDArray[np.float64]

    @property
    def g_bb(self) -> npt.NDArray[np.float64]:
        return self.gram[self.b, self.b]

    @property
    def g_cc(self) -> npt.NDArray[np.float64]:
        return self.gram[self.c, self.c]

    @property
    def g_bc(self) -> npt.NDArray[np.float64]:
        return self.gram[self.b, self.c]

    @property
    def det(self) -> npt.NDArray[np.float64]:
        return self.g_bb * self.g_cc - self.g_bc**2

    @property
    def is_parallel(self) -> npt.NDArray[np.bool_]:
        return self.det <= PARALLEL_TOL * self.g_bb * self.g_cc


def _row_pairs(R: npt.NDArray[np.float64]) -> _RowPairs:
    """Returns the pairs of the rows of R, with the Gram matrix of R without its first column."""
    b, c = np.triu_indices(len(R), k=1)
    U = R[:, 1:]
    return _RowPairs(b, c, U @ U.T)


def _find_implied_row_candidates(
    pairs: _RowPairs,
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]:
    """Returns the rows a and indices p into pairs, with a not in the pair p = (b, c), for which
    U[a] is close to the span of U[b] and U[c].

    Let U be R without its first column and g_xy = U[x]·U[y]. Let λ₁, λ₂, λ₀ be the least squares
    coefficients of R[a] on R[b], R[c], 𝐞₀. λ₀ matches the first column exactly, so λ₁, λ₂ are
    those of U[a] on U[b], U[c]. The rows and pairs returned are:

    - for a pair whose U[b], U[c] are not parallel, each row a whose squared residual on U[b],
      U[c], (g_aa det − g_cc g_ba² + 2 g_bc g_ba g_ca − g_bb g_ca²) / det, is below
      CANDIDATE_TOL · max(1, g_aa)
    - for a pair whose U[b], U[c] are parallel, each row a with g_ba² ≥ (1 − CANDIDATE_TOL) g_bb g_aa,
      that is with U[a] parallel to U[b] up to CANDIDATE_TOL, or with g_aa < CANDIDATE_TOL

    A row a and pair with |λ₁ R[b] + λ₂ R[c] + λ₀ 𝐞₀ − R[a]| < RANK_TOL entrywise have a squared
    residual of at most k RANK_TOL², with k the number of columns, far below CANDIDATE_TOL. They
    are returned unless rounding errors in the residual above exceed this gap.
    """
    gram_diagonal = np.diag(pairs.gram)
    rows, indices = [], []
    independent = np.flatnonzero(~pairs.is_parallel)
    b, c = pairs.b[independent], pairs.c[independent]
    g_bb, g_cc = pairs.g_bb[independent, None], pairs.g_cc[independent, None]
    g_bc, det = pairs.g_bc[independent, None], pairs.det[independent, None]
    num_rows = len(gram_diagonal)
    rows_per_block = max(1, IMPLIED_ROWS_BLOCK_ENTRIES // max(1, len(independent)))
    for start in range(0, num_rows, rows_per_block):
        block = slice(start, min(num_rows, start + rows_per_block))
        g_ba, g_ca = pairs.gram[b, block], pairs.gram[c, block]
        explained = g_cc * g_ba**2 - 2 * g_bc * g_ba * g_ca + g_bb * g_ca**2
        g_aa = gram_diagonal[None, block]
        p, a = np.nonzero(g_aa * det - explained < CANDIDATE_TOL * np.maximum(1.0, g_aa) * det)
        rows.append(start + a)
        indices.append(independent[p])
    parallel = np.flatnonzero(pairs.is_parallel)
    g_ba = pairs.gram[pairs.b[parallel]]
    p, a = np.nonzero(
        (g_ba**2 >= (1 - CANDIDATE_TOL) * pairs.g_bb[parallel, None] * gram_diagonal[None, :])
        | (gram_diagonal[None, :] < CANDIDATE_TOL)
    )
    rows.append(a)
    indices.append(parallel[p])
    a, p = np.concatenate(rows), np.concatenate(indices)
    not_in_pair = (pairs.b[p] != a) & (pairs.c[p] != a)
    return a[not_in_pair], p[not_in_pair]


def _is_nonnegative_combination(
    R: npt.NDArray[np.float64], pairs: _RowPairs, a: npt.NDArray[np.int_], p: npt.NDArray[np.int_]
) -> npt.NDArray[np.bool_]:
    """Returns, for each row a[i] and the pair (b, c) = p[i], whether the least squares λ of R[a[i]]
    on [R[b] R[c] 𝐞₀] has λ > −RANK_TOL and |λ₁ R[b] + λ₂ R[c] + λ₀ 𝐞₀ − R[a[i]]| < RANK_TOL
    entrywise.

    - For a pair whose U[b], U[c] are not parallel, λ₁, λ₂ (lam_b, lam_c) are the least squares
      solution in closed form from the Gram matrix, and λ₀ = R[a, 0] − λ₁ R[b, 0] − λ₂ R[c, 0].
    - For a pair whose U[b], U[c] are parallel, λ comes from the pseudo-inverse of [R[b] R[c] 𝐞₀].
    """
    k = R.shape[1]
    is_combination = np.zeros(len(a), dtype=bool)
    b, c = pairs.b[p], pairs.c[p]
    parallel = pairs.is_parallel[p]
    if (~parallel).any():
        ai, bi, ci, pi = a[~parallel], b[~parallel], c[~parallel], p[~parallel]
        det = pairs.det[pi]
        lam_b = (pairs.g_cc[pi] * pairs.gram[bi, ai] - pairs.g_bc[pi] * pairs.gram[ci, ai]) / det
        lam_c = (pairs.g_bb[pi] * pairs.gram[ci, ai] - pairs.g_bc[pi] * pairs.gram[bi, ai]) / det
        combination = lam_b[:, None] * R[bi] + lam_c[:, None] * R[ci]
        lam_0 = R[ai, 0] - combination[:, 0]
        combination[:, 0] += lam_0
        residual = np.abs(combination - R[ai]).max(axis=1)
        is_combination[~parallel] = (
            (lam_b > -RANK_TOL) & (lam_c > -RANK_TOL) & (lam_0 > -RANK_TOL) & (residual < RANK_TOL)
        )
    if parallel.any():
        ai, bi, ci = a[parallel], b[parallel], c[parallel]
        e0 = np.zeros((len(ai), k))
        e0[:, 0] = 1.0
        basis = np.stack([R[bi], R[ci], e0], axis=2)  # candidates × k × 3
        lam = (np.linalg.pinv(basis) @ R[ai][:, :, None])[:, :, 0]
        residual = np.abs((basis @ lam[:, :, None])[:, :, 0] - R[ai]).max(axis=1)
        is_combination[parallel] = np.all(lam > -RANK_TOL, axis=1) & (residual < RANK_TOL)
    return is_combination


def _pairs_in_one_constraint(
    prog: MathematicalProgram, index: dict[int, int], B: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """Returns P with P[i, j] true, for i ≠ j, when x_i and x_j are variables of one quadratic
    constraint, and each of them is in a pair of B with another variable of that constraint.
    Variables that are squared in a quadratic constraint are left out."""
    squared = np.diag(B).copy()
    unsquared_pairs = B & ~squared[:, None] & ~squared[None, :]
    np.fill_diagonal(unsquared_pairs, False)
    P = np.zeros_like(B)
    for binding in prog.quadratic_constraints():
        cols = _columns(binding, index)
        members = cols[unsquared_pairs[np.ix_(cols, cols)].any(axis=1)]
        P[np.ix_(members, members)] = True
    np.fill_diagonal(P, False)
    return P


def _add_products_of_inequalities(
    rows: _Rows,
    prog: MathematicalProgram,
    index: dict[int, int],
    groups: list[Group],
    G: npt.NDArray[np.float64],
    B: npt.NDArray[np.bool_],
) -> None:
    """Adds the products of selected pairs of linear inequalities whose variables are all in one
    group.

    G has rows [c, a] with c + aᵀx ≥ 0. Let P be the pairs of _pairs_in_one_constraint. In each
    group, the rows that are constant on the affine set, duplicates, and the rows implied by two
    others (see _find_implied_rows) are dropped. Then the product of rows r and r′ is added when:

    - every variable of r and r′ needs second moments and is in a pair of P with a variable of the
      group
    - r and r′ have the same variables, or a variable of r and a variable of r′ form a pair of P
    - no earlier group added the product of r and r′
    """
    n = len(prog.decision_variables())
    P = _pairs_in_one_constraint(prog, index, B)
    added = set()
    for group in groups:
        outside = np.ones(n, dtype=bool)
        outside[group.g] = False
        inside = ~np.any(G[:, 1:][:, outside] != 0, axis=1)
        if inside.sum() < 2 or group.d == 0:
            continue
        # forms[r] (1, u) = G[r] (1, x), with x_g = T[1:] (1, u) on the variables that need second
        # moments.
        forms = G[inside][:, np.concatenate([[0], 1 + group.g])] @ group.T
        support = G[inside][:, 1 + group.g] != 0
        origin = np.flatnonzero(inside)
        keep = np.flatnonzero(np.abs(forms[:, 1:]).max(axis=1) > RANK_TOL)
        forms, support, origin = forms[keep], support[keep], origin[keep]
        forms = forms / np.abs(forms).max(axis=1)[:, None]
        # Rows equal to 9 decimals are duplicates.
        _, unique = np.unique(np.round(forms, 9), axis=0, return_index=True)
        unique = np.sort(unique)
        forms, support, origin = forms[unique], support[unique], origin[unique]
        implied = _find_implied_rows(forms)
        forms, support, origin = forms[~implied], support[~implied], origin[~implied]
        p, q = np.triu_indices(len(forms), k=1)
        is_new = np.array([(origin[a], origin[b]) not in added for a, b in zip(p, q)], dtype=bool)
        P_group = P[np.ix_(group.g, group.g)]
        allowed = (P_group.any(axis=0) | P_group.any(axis=1)) & group.needed[group.g]
        is_allowed_row = ~np.any(support & ~allowed[None, :], axis=1)
        selected = is_new & is_allowed_row[p] & is_allowed_row[q]
        p, q = p[selected], q[selected]
        s = support.astype(int)
        share_pair = (s @ P_group.astype(int) @ s.T) > 0
        same_variables = np.all(support[:, None, :] == support[None, :, :], axis=2)
        selected = (share_pair | same_variables)[p, q]
        p, q = p[selected], q[selected]
        if len(p) == 0:
            continue
        added.update(zip(origin[p].tolist(), origin[q].tolist()))
        products = np.einsum("ka,kb->kab", forms[p], forms[q])
        coefficients = _upper_triangle_coefficients(0.5 * products, group.iu)
        rows.add(coefficients, np.zeros(len(p)), group.s_cols(), equality=False)
