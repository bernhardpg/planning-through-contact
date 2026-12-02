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
- the linear inequalities on x, and the linear equalities whose variables are not all in one group
- the quadratic constraints, with each monomial x_i x_j read from the first group that holds x_i and
  x_j
- the products of selected pairs of linear inequalities whose variables are all in one group
- X_ii ≤ (l + u) x_i − l u, the product (u − x_i)(x_i − l) ≥ 0 of the bounds l ≤ x_i ≤ u, for
  every variable x_i that needs second moments and has finite bounds l < u, with X_ii the second
  moment of x_i in the group owner[(i, i)]. With S_g ⪰ 0, every X_ij whose x_i and x_j both have
  such bounds is then bounded.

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


class QuadraticCostPart(NamedTuple):
    """One cost term ½ x_colsᵀ Q x_cols + bᵀ x_cols + c of a quadratic cost."""

    cols: npt.NDArray[np.int_]
    Q: npt.NDArray[np.float64]
    b: npt.NDArray[np.float64]
    c: float


class RelaxationOptions(NamedTuple):
    """Families added on top of the relaxation of make_relaxation, for the gap study.

    unpruned_groups: indices of groups that keep every variable, instead
    of only the variables they use.
    all_inequality_products: the product of every pair of linear inequalities of a group whose
    variables all need second moments, instead of the selected pairs.
    affine_quadratic_products: in each group, the quadratic inequalities whose variables are all in
    the group and that are affine on the group's affine set, multiplied with each other and with the
    group's linear inequalities, and, when affine_quadratic_equalities, such quadratic equalities
    multiplied with 1 and each coordinate of the group.
    """

    unpruned_groups: frozenset = frozenset()
    all_inequality_products: bool = False
    affine_quadratic_products: bool = False
    affine_quadratic_equalities: bool = True
    # Products of two affine quadratic inequalities.
    affine_times_affine: bool = True
    # Which linear inequalities multiply the affine quadratic inequalities: "all", "finger" (only
    # rows on the finger's x, f, τ), "finger_forces" (only rows on the finger's f) or "none".
    affine_times_linear: str = "all"
    # The groups that get the affine quadratic products, or None for every group.
    affine_product_groups: frozenset | None = None


def make_relaxation(
    prog: MathematicalProgram,
    variable_groups: list[Variables],
    model: str,
    options: RelaxationOptions = RelaxationOptions(),
):
    """Returns the moment relaxation of prog, with one moment matrix for every group of
    variable_groups. model is not used.

    prog may hold only linear, linear equality, bounding box and quadratic constraints, and linear
    and quadratic costs. Every quadratic constraint and every cost term must have its variables with
    nonzero quadratic coefficients in one group. A cost term whose variables do not need second
    moments must be convex. If the linear equalities of prog have no solution, the relaxation is a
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
    )
    if num_handled != len(prog.GetAllConstraints()):
        raise ValueError(
            "make_relaxation handles only linear, linear equality, bounding box and quadratic "
            "constraints."
        )
    if len(prog.linear_costs()) + len(prog.quadratic_costs()) != len(prog.GetAllCosts()):
        raise ValueError("make_relaxation handles only linear and quadratic costs.")

    A, lb, ub = linear_rows(prog, index, n)
    is_equality = lb == ub
    H = np.hstack([-lb[is_equality, None], A[is_equality]])  # rows [−b, a] with aᵀx = b
    G = _inequality_rows_from_bounds(A[~is_equality], lb[~is_equality], ub[~is_equality])

    B = bilinear_pairs(prog, index, n)
    cost_parts = quadratic_cost_parts(prog, index)
    needed = needed_variables(B, cost_parts)
    full_lists = [sorted(index[v.get_id()] for v in g) for g in variable_groups]
    group_lists = pruned_groups(prog, index, full_lists, cost_parts)
    for gi in options.unpruned_groups:
        group_lists[gi] = list(full_lists[gi])
    if not _equalities_have_a_solution(H):
        return _infeasible_program(x)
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
    rows.add(G[:, 1:], -G[:, 0], np.arange(n), equality=False)

    _add_products_of_inequalities(rows, prog, index, groups, G, B, options.all_inequality_products)
    if options.affine_quadratic_products:
        _add_affine_quadratic_products(rows, prog, index, groups, G, options)
    _add_quadratic_constraints(rows, prog, index, groups, owner)
    _add_bounds_on_second_moments(rows, prog, index, groups, owner)

    cost = np.zeros(num_z)
    constant = 0.0
    convex_parts = []
    for part in cost_parts:
        constant += part.c
        if needed[part.cols].any():
            cost += _lift_quadratic(part.cols, part.Q, part.b, groups, owner, num_z)
        else:
            convex_parts.append(part)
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
    nonzero = np.flatnonzero(cost)
    relaxation.AddLinearCost(cost[nonzero], constant, z[nonzero])
    for part in convex_parts:
        _add_convex_quadratic_cost(relaxation, part, x)
    return relaxation, Moments(groups, owner, z, index)


class Moments:
    """Reads moments of prog's variables from a solved relaxation."""

    def __init__(self, groups, owner, z, index):
        self.groups, self.owner, self.z, self.index = groups, owner, z, index

    def second_moment(self, result, vi: Variable, vj: Variable) -> float:
        i, j = self.index[vi.get_id()], self.index[vj.get_id()]
        if i > j:
            i, j = j, i
        o = self.owner[(i, j)]
        group = self.groups[o]
        C = np.zeros((1 + group.m, 1 + group.m))
        C[1 + group.pos[i], 1 + group.pos[j]] += 0.5
        C[1 + group.pos[j], 1 + group.pos[i]] += 0.5
        s = result.GetSolution(self.z[group.s_cols()])
        return float(group.reduce(C) @ s)

    def lift(self, x_values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Returns the values of z for the rank-one moments of the point x_values of prog."""
        n = len(x_values)
        z_values = np.zeros(len(self.z))
        z_values[:n] = x_values
        for group in self.groups:
            x_g = x_values[group.g]
            # x_g = T[1:, 0] + T[1:, 1:] u + V v
            A = np.hstack([group.T[1:, 1:], group.V])
            w = np.linalg.lstsq(A, x_g - group.T[1:, 0], rcond=None)[0]
            u, v = w[: group.d], w[group.d :]
            one_u = np.concatenate([[1.0], u])
            S = np.outer(one_u, one_u)
            z_values[group.s_cols()] = S[group.iu]
            z_values[group.v_cols()] = v
        return z_values

    def has(self, vi: Variable, vj: Variable) -> bool:
        i, j = self.index[vi.get_id()], self.index[vj.get_id()]
        return (min(i, j), max(i, j)) in self.owner


class _Rows:
    """Rows r z = rhs and r z ≥ rhs over the relaxation's variables z, added in blocks."""

    def __init__(self, num_z: int):
        self.num_z = num_z
        self.blocks: dict[bool, list[scipy.sparse.csr_matrix]] = {True: [], False: []}
        self.rhs: dict[bool, list[npt.NDArray[np.float64]]] = {True: [], False: []}

    def add(
        self,
        coefficients: npt.NDArray[np.float64],
        rhs: npt.NDArray[np.float64],
        cols: npt.NDArray[np.int_],
        equality: bool,
    ) -> None:
        """Adds the rows coefficients z[cols] = rhs, or ≥ rhs if equality is false."""
        mat = scipy.sparse.csr_matrix(np.atleast_2d(coefficients))
        mat = scipy.sparse.csr_matrix(
            (mat.data, cols[mat.indices], mat.indptr), shape=(mat.shape[0], self.num_z)
        )
        self.blocks[equality].append(mat)
        self.rhs[equality].append(np.atleast_1d(rhs))

    def add_to(self, relaxation: MathematicalProgram, z: npt.NDArray[np.object_]) -> None:
        """Adds the rows to relaxation. Coefficients below ZERO_COEFFICIENT are set to zero, rows
        that are then zero and hold up to RANK_TOL are dropped, and each other row is scaled to a largest absolute
        coefficient of 1."""
        for equality in (True, False):
            if not self.blocks[equality]:
                continue
            M = scipy.sparse.vstack(self.blocks[equality]).tocsr()
            b = np.concatenate(self.rhs[equality])
            M.data[np.abs(M.data) < ZERO_COEFFICIENT] = 0.0
            M.eliminate_zeros()
            scale = np.asarray(abs(M).max(axis=1).todense()).ravel()
            # A zero row is 0 = b or 0 ≥ b, which holds when |b| ≤ RANK_TOL or b ≤ RANK_TOL.
            holds_at_zero = (np.abs(b) <= RANK_TOL) if equality else (b <= RANK_TOL)
            kept = (scale > 0) | ~holds_at_zero
            scale[scale == 0] = 1.0
            M = (scipy.sparse.diags(1.0 / scale[kept]) @ M[kept]).tocsr()
            b = b[kept] / scale[kept]
            if equality:
                relaxation.AddLinearEqualityConstraint(M, b, z)
            else:
                relaxation.AddLinearConstraint(M, b, np.full(len(b), np.inf), z)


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
        return _upper_triangle_coefficients(np.einsum("ai,kab,bj->kij", self.T, C, self.T), self.iu)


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
    B: npt.NDArray[np.bool_], cost_parts: list[QuadraticCostPart]
) -> npt.NDArray[np.bool_]:
    """Returns which variables need second moments: those in a pair of B, and, repeatedly, those
    that share a cost term of cost_parts with a variable that needs second moments."""
    needed = B.any(axis=0) | B.any(axis=1)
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


def _columns(binding: Binding, index: dict[int, int]) -> npt.NDArray[np.int_]:
    """Returns the indices in x of the variables of binding."""
    return np.array([index[v.get_id()] for v in binding.variables()], dtype=int)


def _rank(s: npt.NDArray[np.float64]) -> int:
    """Returns the number of singular values or pivots in s, sorted by decreasing magnitude, that
    are greater than RANK_TOL · max(1, |s₀|)."""
    if len(s) == 0:
        return 0
    return int(np.sum(np.abs(s) > RANK_TOL * max(1.0, abs(s[0]))))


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
    prog: MathematicalProgram,
    index: dict[int, int],
    groups: list[Group],
    owner: dict[tuple[int, int], int],
) -> None:
    """Adds (l + u) x_i − X_ii ≥ l u for every variable x_i that needs second moments and has
    finite bounding box bounds l < u, with X_ii read from the group owner[(i, i)]."""
    n = len(index)
    lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
    for binding in prog.bounding_box_constraints():
        cols = _columns(binding, index)
        e = binding.evaluator()
        lower[cols] = np.maximum(lower[cols], e.lower_bound())
        upper[cols] = np.minimum(upper[cols], e.upper_bound())
    per_group: dict[int, list[int]] = {}
    for (i, j), o in owner.items():
        if i == j and np.isfinite(lower[i]) and np.isfinite(upper[i]) and lower[i] < upper[i]:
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


def _lift_quadratic(
    cols: npt.NDArray[np.int_],
    Q: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    groups: list[Group],
    owner: dict[tuple[int, int], int],
    num_z: int,
) -> npt.NDArray[np.float64]:
    """Returns the row over z of ½ x_colsᵀ Q x_cols + bᵀ x_cols, with each monomial x_i x_j read
    from the moment matrix of the group owner[(i, j)], i ≤ j."""
    row = np.zeros(num_z)
    np.add.at(row, cols, b)
    per_group: dict[int, npt.NDArray[np.float64]] = {}
    for a, i in enumerate(cols):
        for c, j in enumerate(cols):
            if Q[a, c] == 0:
                continue
            o = owner[(i, j) if i <= j else (j, i)]
            group = groups[o]
            C = per_group.setdefault(o, np.zeros((1 + group.m, 1 + group.m)))
            C[1 + group.pos[i], 1 + group.pos[j]] += 0.5 * Q[a, c]
    for o, C in per_group.items():
        row[groups[o].s_cols()] += groups[o].reduce(0.5 * (C + C.T))
    return row


def _add_quadratic_constraints(
    rows: _Rows,
    prog: MathematicalProgram,
    index: dict[int, int],
    groups: list[Group],
    owner: dict[tuple[int, int], int],
) -> None:
    """Adds every quadratic constraint lb ≤ ½ xᵀQx + bᵀx ≤ ub of prog as rows over z."""
    all_z = np.arange(rows.num_z)
    for binding in prog.quadratic_constraints():
        e: QuadraticConstraint = binding.evaluator()
        cols = _columns(binding, index)
        row = _lift_quadratic(cols, np.asarray(e.Q()), e.b(), groups, owner, rows.num_z)
        lo, hi = e.lower_bound()[0], e.upper_bound()[0]
        if lo == hi:
            rows.add(row, np.array([lo]), all_z, equality=True)
            continue
        if np.isfinite(lo):
            rows.add(row, np.array([lo]), all_z, equality=False)
        if np.isfinite(hi):
            rows.add(-row, np.array([-hi]), all_z, equality=False)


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
    """
    m, k = R.shape
    if m < 3:
        return np.zeros(m, dtype=bool)
    b_idx, c_idx = np.triu_indices(m, k=1)
    e0 = np.zeros((len(b_idx), k))
    e0[:, 0] = 1.0
    basis = np.stack([R[b_idx], R[c_idx], e0], axis=2)  # pairs × k × 3
    lam = np.einsum("pik,ak->api", np.linalg.pinv(basis), R)  # rows × pairs × 3
    residual = np.abs(np.einsum("pki,api->apk", basis, lam) - R[:, None, :]).max(axis=2)
    is_combination = np.all(lam > -RANK_TOL, axis=2) & (residual < RANK_TOL)
    implied = np.zeros(m, dtype=bool)
    for a in range(m):
        usable = ~implied[b_idx] & ~implied[c_idx] & (b_idx != a) & (c_idx != a)
        implied[a] = bool(np.any(is_combination[a] & usable))
    return implied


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
    all_pairs: bool = False,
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
        implied = np.zeros(len(forms), dtype=bool) if all_pairs else _find_implied_rows(forms)
        forms, support, origin = forms[~implied], support[~implied], origin[~implied]
        p, q = np.triu_indices(len(forms), k=1)
        is_new = np.array([(origin[a], origin[b]) not in added for a, b in zip(p, q)], dtype=bool)
        P_group = P[np.ix_(group.g, group.g)]
        allowed = (P_group.any(axis=0) | P_group.any(axis=1)) & group.needed[group.g]
        if all_pairs:
            allowed = group.needed[group.g].copy()
        is_allowed_row = ~np.any(support & ~allowed[None, :], axis=1)
        selected = is_new & is_allowed_row[p] & is_allowed_row[q]
        p, q = p[selected], q[selected]
        s = support.astype(int)
        share_pair = (s @ P_group.astype(int) @ s.T) > 0
        same_variables = np.all(support[:, None, :] == support[None, :, :], axis=2)
        selected = (share_pair | same_variables | all_pairs)[p, q]
        p, q = p[selected], q[selected]
        if len(p) == 0:
            continue
        added.update(zip(origin[p].tolist(), origin[q].tolist()))
        products = np.einsum("ka,kb->kab", forms[p], forms[q])
        coefficients = _upper_triangle_coefficients(0.5 * products, group.iu)
        rows.add(coefficients, np.zeros(len(p)), group.s_cols(), equality=False)


def _add_affine_quadratic_products(
    rows: _Rows,
    prog: MathematicalProgram,
    index: dict[int, int],
    groups: list[Group],
    G: npt.NDArray[np.float64],
    options: "RelaxationOptions",
) -> None:
    """Adds, in each group, the products of the quadratic constraints that are affine on the group's
    affine set with each other and with the group's linear inequalities whose variables all need
    second moments."""
    n = len(prog.decision_variables())
    with_equalities = options.affine_quadratic_equalities
    names = [v.get_name() for v in prog.decision_variables()]
    prefixes = {
        "all": None,
        "finger": ("x0", "f0"),
        "fingers": ("x0", "f0", "x1", "f1"),
        "finger_forces": ("f0",),
        "table_forces": ("lambda",),
        "forces": ("f0", "lambda"),
        "pose": ("pose",),
        "none": (),
    }[
        options.affine_times_linear
    ]
    for gi, group in enumerate(groups):
        if options.affine_product_groups is not None and gi not in options.affine_product_groups:
            continue
        g_set = set(group.g.tolist())
        affine_forms = []
        equality_forms = []
        for binding in prog.quadratic_constraints():
            cols = _columns(binding, index)
            if not set(cols.tolist()) <= g_set:
                continue
            positions = [group.pos[int(i)] for i in cols]
            if group.num_v and np.abs(group.V[positions]).max() > RANK_TOL:
                continue
            e = binding.evaluator()
            C = np.zeros((1 + group.m, 1 + group.m))
            pos = np.array([1 + group.pos[int(i)] for i in cols])
            np.add.at(C, (pos[:, None], pos[None, :]), 0.5 * np.asarray(e.Q()))
            np.add.at(C[0], pos, 0.5 * e.b())
            np.add.at(C[:, 0], pos, 0.5 * e.b())
            M = group.T.T @ C @ group.T
            if np.abs(M[1:, 1:]).max(initial=0.0) > 1e-9:
                continue
            form = 2 * M[0]
            form[0] = M[0, 0]
            lo, hi = e.lower_bound()[0], e.upper_bound()[0]
            if lo == hi:
                f = form.copy()
                f[0] -= lo
                if np.abs(f[1:]).max() > RANK_TOL:
                    equality_forms.append(f)
                continue
            if np.isfinite(lo):
                f = form.copy()
                f[0] -= lo
                affine_forms.append(f)
            if np.isfinite(hi):
                f = -form
                f[0] += hi
                affine_forms.append(f)
        if group.d == 0:
            continue
        # S_g f = 0 for every quadratic equality f (1, u) = 0 that is affine on the group's affine
        # set: the products of the equality with 1 and with each coordinate of u.
        for f in equality_forms if with_equalities else []:
            E = np.einsum("a,kb->kab", f, np.eye(1 + group.d))
            E = 0.5 * (E + E.transpose(0, 2, 1))
            rows.add(_upper_triangle_coefficients(0.5 * E, group.iu), np.zeros(1 + group.d), group.s_cols(), equality=True)
        if not affine_forms:
            continue
        outside = np.ones(n, dtype=bool)
        outside[group.g] = False
        inside = ~np.any(G[:, 1:][:, outside] != 0, axis=1)
        support = G[inside][:, 1 + group.g] != 0
        determined = np.abs(group.V).max(axis=1, initial=0.0) <= RANK_TOL
        ok = ~np.any(support & ~determined[None, :], axis=1)
        if prefixes is not None:
            is_selected = np.array([names[i].startswith(prefixes) for i in group.g], dtype=bool)
            ok &= ~np.any(support & ~is_selected[None, :], axis=1)
        lin_forms = G[inside][ok][:, np.concatenate([[0], 1 + group.g])] @ group.T
        lin_forms = lin_forms[np.abs(lin_forms[:, 1:]).max(axis=1) > RANK_TOL]
        A = np.array(affine_forms)
        A = A[np.abs(A[:, 1:]).max(axis=1) > RANK_TOL]
        if len(A) == 0:
            continue
        others = np.vstack([A, lin_forms])
        products = []
        for a in range(len(A)):
            for b in range(len(others)):
                if b < len(A) and (b < a or not options.affine_times_affine):
                    continue
                products.append(np.outer(A[a], others[b]))
        if not products:
            continue
        products = np.array(products)
        products = 0.5 * (products + products.transpose(0, 2, 1))
        coefficients = _upper_triangle_coefficients(0.5 * products, group.iu)
        rows.add(coefficients, np.zeros(len(products)), group.s_cols(), equality=False)
