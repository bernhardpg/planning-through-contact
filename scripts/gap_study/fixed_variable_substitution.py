"""Linear constraints implied by quadratic constraints once the variables fixed by linear equalities
are substituted.

The linear equalities of a program give x = c + N w over all its variables x. Variable i is fixed
when row i of N is 0, and variables i and j are equal when rows i and j of N and entries i and j of
c are. A quadratic constraint whose quadratic terms all hold a fixed variable is linear in the
other variables once the fixed ones take their values. In a moment relaxation, such a constraint
holds only for the moments of the moment matrix that owns it, so adding it as a linear constraint
on every variable equal to its variables carries it to the other moment matrices.
"""

import numpy as np
from pydrake.solvers import MathematicalProgram
from pydrake.symbolic import Variables

from planning_through_contact.convex_relaxation.equality_coordinate_moment_relaxation import linear_rows


def add_linear_constraints_from_fixed_variables(prog: MathematicalProgram, groups: list[Variables]) -> None:
    """Adds to prog every quadratic constraint that is linear once the variables fixed by the linear
    equalities are substituted, once per group that holds a variable equal to each of its
    remaining variables.

    With x = c + N w the solutions of the linear equalities, variable i is fixed when row i of N is
    0, and variables i and j are equal when rows i and j of N and entries i and j of c are.
    """
    x = prog.decision_variables()
    index = {v.get_id(): i for i, v in enumerate(x)}
    A, lb, ub = linear_rows(prog, index, len(x))
    is_eq = np.isclose(lb, ub)
    c = np.linalg.lstsq(A[is_eq], lb[is_eq], rcond=None)[0]
    _, singular_values, vt = np.linalg.svd(A[is_eq])
    rank = int(np.sum(singular_values > 1e-9 * singular_values[0]))
    N = vt[rank:].T
    affine_maps = np.round(np.hstack([c[:, None], N]), 9)
    is_fixed = np.abs(affine_maps[:, 1:]).max(axis=1) == 0
    group_indices = [{index[v.get_id()] for v in g} for g in groups]
    for binding in prog.quadratic_constraints():
        cols = np.array([index[v.get_id()] for v in binding.variables()])
        e = binding.evaluator()
        Q, b = np.asarray(e.Q()), e.b()
        free = ~is_fixed[cols]
        if not free.any() or np.abs(Q[np.ix_(free, free)]).max() > 0:
            continue
        fixed_values = c[cols[~free]]
        # ½ yᵀQy + bᵀy with y = (free, fixed) is linear in the free part once the fixed part is set.
        coefficients = b[free] + Q[np.ix_(free, ~free)] @ fixed_values
        constant = 0.5 * fixed_values @ Q[np.ix_(~free, ~free)] @ fixed_values + b[~free] @ fixed_values
        added = set()
        for members in group_indices:
            replacements = tuple(
                next((j for j in members if np.array_equal(affine_maps[j], affine_maps[i])), None)
                for i in cols[free]
            )
            if None in replacements or replacements in added:
                continue
            added.add(replacements)
            prog.AddLinearConstraint(
                coefficients[None, :],
                [e.lower_bound()[0] - constant],
                [e.upper_bound()[0] - constant],
                x[list(replacements)],
            )
