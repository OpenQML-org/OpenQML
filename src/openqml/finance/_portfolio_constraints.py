"""Linear exposure constraints and mixed discrete/continuous portfolio allocation."""

from itertools import combinations
from math import comb

import numpy as np
from scipy import sparse
from scipy.linalg import qr
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize

from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError, ValidationError


def _vector(value, size, label, *, finite=True):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValidationError(f"{label} must contain real numeric values.")
    try:
        result = np.broadcast_to(raw.astype(np.float64), (size,)).copy()
    except ValueError as exc:
        raise ValidationError(f"{label} must be scalar or length {size}.") from exc
    if np.isnan(result).any() or (finite and not np.isfinite(result).all()):
        raise ValidationError(f"{label} has invalid bounds.")
    return result


def normalize_net_exposure(value):
    """Normalize an equality, a closed interval or absence of a budget row."""
    if value is None:
        return None
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape not in ((), (2,)):
        raise ValidationError("net_exposure must be a real scalar, (lower, upper), or None.")
    if raw.ndim == 0 and not np.isfinite(raw):
        raise ValidationError("A scalar net_exposure must be finite.")
    lo, hi = np.broadcast_to(raw.astype(float), (2,))
    if np.isnan([lo, hi]).any() or lo > hi or np.isposinf(lo) or np.isneginf(hi):
        raise ValidationError("net_exposure bounds must be ordered and valid.")
    return (float(lo), float(hi))


def _exposures(constraints, n, net_exposure=(1.0, 1.0)):
    if net_exposure is None:
        rows, lows, highs = [], [], []
    else:
        rows = [np.ones((1, n))]
        lows, highs = [np.array([net_exposure[0]])], [np.array([net_exposure[1]])]
    if constraints is None:
        constraints = ()
    if isinstance(constraints, LinearConstraint):
        constraints = (constraints,)
    try:
        constraints = tuple(constraints)
    except TypeError as exc:
        raise ValidationError("Use scipy.optimize.LinearConstraint objects.") from exc
    for c in constraints:
        if not isinstance(c, LinearConstraint):
            raise ValidationError("Use scipy.optimize.LinearConstraint objects.")
        matrix = c.A
        if len(matrix.shape) != 2 or matrix.shape[1] != n:
            raise ValidationError("Exposure matrix must have one column per asset.")
        get_compute_kernel().admit(matrix.shape[0] * n, itemsize=8)
        matrix = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        if matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all():
            raise ValidationError("Exposure coefficients must be finite real numbers.")
        lo = _vector(c.lb, matrix.shape[0], "exposure lower bound", finite=False)
        hi = _vector(c.ub, matrix.shape[0], "exposure upper bound", finite=False)
        if np.any(lo > hi) or np.isposinf(lo).any() or np.isneginf(hi).any():
            raise ValidationError("Exposure lower bounds must not exceed upper bounds.")
        rows.append(matrix.astype(np.float64, copy=False))
        lows.append(lo)
        highs.append(hi)
    if not rows:
        return np.empty((0, n)), np.empty(0), np.empty(0)
    get_compute_kernel().admit(sum(row.size for row in rows), itemsize=16)
    return np.concatenate(rows), np.concatenate(lows), np.concatenate(highs)


def _split_constraints(a, lo, hi):
    equal = lo == hi
    upper = ~equal & np.isfinite(hi)
    lower = ~equal & np.isfinite(lo)
    return (
        a[equal],
        lo[equal],
        np.concatenate((a[upper], -a[lower])),
        np.concatenate((hi[upper], -lo[lower])),
    )


def _solve_subspace(mu, cov, previous, risk, turnover, lo, hi, a, al, au):
    n = len(mu)
    eq, rhs, ub, ceiling = _split_constraints(a, al, au)
    feasible = linprog(
        np.zeros(n),
        A_eq=eq if len(eq) else None,
        b_eq=rhs if len(eq) else None,
        A_ub=ub if len(ub) else None,
        b_ub=ceiling if len(ub) else None,
        bounds=list(zip(lo, hi, strict=True)),
        method="highs",
    )
    if feasible.status == 2:
        return None
    if not feasible.success:
        raise NumericalError(f"Portfolio feasibility solver failed: {feasible.message}")

    # Redundant equalities are legal. HiGHS has already established consistency;
    # retain independent rows for the continuous QP to avoid a singular KKT system.
    _, r, pivots = qr(eq.T, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    tolerance = np.finfo(float).eps * max(eq.shape) * (diagonal[0] if len(diagonal) else 0.0)
    rank = int(np.count_nonzero(diagonal > tolerance))
    if rank == n:
        return feasible.x
    chosen = pivots[:rank]
    eq, rhs = eq[chosen], rhs[chosen]
    get_compute_kernel().admit(4 * n * n + 4 * (len(eq) + len(ub)) * n, itemsize=8)

    def objective(v):
        w = v[:n]
        return 0.5 * risk * float(w @ cov @ w) - float(mu @ w) + turnover * float(v[n:].sum())

    def gradient(v):
        grad = risk * (cov @ v[:n]) - mu
        return np.concatenate((grad, np.full(n, turnover))) if turnover else grad

    if turnover:
        zero = np.zeros((eq.shape[0], n))
        eq = np.concatenate((eq, zero), axis=1)
        ub = np.concatenate((ub, np.zeros((ub.shape[0], n))), axis=1)
        identity = np.eye(n)
        ub = np.concatenate(
            (
                ub,
                np.concatenate((identity, -identity), axis=1),
                np.concatenate((-identity, -identity), axis=1),
            )
        )
        ceiling = np.concatenate((ceiling, previous, -previous))
        start = np.concatenate((feasible.x, np.abs(feasible.x - previous)))
        bounds = Bounds(np.concatenate((lo, np.zeros(n))), np.concatenate((hi, np.full(n, np.inf))))
    else:
        start = feasible.x
        bounds = Bounds(lo, hi)
    constraints = [LinearConstraint(eq, rhs, rhs)] if len(eq) else []
    if len(ub):
        constraints.append(LinearConstraint(ub, -np.inf, ceiling))
    result = minimize(
        objective,
        start,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-11},
    )
    w = result.x[:n]
    exposure = a @ w
    if (
        not result.success
        or not np.isfinite(w).all()
        or (
            np.any(w < lo - 1e-7)
            or np.any(w > hi + 1e-7)
            or np.any(exposure < al - 1e-7)
            or np.any(exposure > au + 1e-7)
        )
    ):
        raise NumericalError(f"Constrained portfolio optimizer failed: {result.message}")
    return w


def _feasible_support(mu, k, lo, hi, a, al, au):
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValidationError("Mixed cardinality allocation requires finite per-asset bounds.")
    n = len(mu)
    identity = sparse.eye(n, format="csr")
    exposure = sparse.hstack((sparse.csr_matrix(a), sparse.csr_matrix((len(a), n))))
    cardinality = sparse.csr_matrix(np.concatenate((np.zeros(n), np.ones(n)))[None, :])
    matrix = sparse.vstack(
        (
            exposure,
            cardinality,
            sparse.hstack((identity, -sparse.diags(hi))),
            sparse.hstack((identity, -sparse.diags(lo))),
        ),
        format="csr",
    )
    result = milp(
        np.concatenate((-mu, np.zeros(n))),
        integrality=np.concatenate((np.zeros(n), np.ones(n))),
        bounds=Bounds(
            np.concatenate((np.minimum(lo, 0), np.zeros(n))),
            np.concatenate((np.maximum(hi, 0), np.ones(n))),
        ),
        constraints=LinearConstraint(
            matrix,
            np.concatenate((al, [k], np.full(n, -np.inf), np.zeros(n))),
            np.concatenate((au, [k], np.zeros(n), np.full(n, np.inf))),
        ),
    )
    if result.status == 2:
        return None
    if not result.success:
        raise NumericalError(f"Mixed portfolio feasibility solver failed: {result.message}")
    support = tuple(np.flatnonzero(result.x[n:] > 0.5))
    if len(support) != k:
        raise NumericalError("Mixed portfolio feasibility solver returned invalid support.")
    return support


def constrained_allocation(
    mu,
    cov,
    previous,
    *,
    risk,
    turnover,
    cardinality,
    exact_budget,
    default_bounds,
    asset_bounds,
    constraints,
    net_exposure=(1.0, 1.0),
    candidate_mu=None,
):
    """Use the actual exposure matrix and re-optimize continuous weights on feasible supports."""
    n = len(mu)
    try:
        low, high = default_bounds if asset_bounds is None else asset_bounds
    except (TypeError, ValueError) as exc:
        raise ValidationError("asset_bounds must be a (lower, upper) pair.") from exc
    lo = _vector(low, n, "asset lower bound", finite=False)
    hi = _vector(high, n, "asset upper bound", finite=False)
    if np.any(lo > hi) or np.isposinf(lo).any() or np.isneginf(hi).any():
        raise ValidationError("Asset lower bounds must not exceed upper bounds.")
    a, al, au = _exposures(constraints, n, net_exposure)
    k = n if cardinality is None else cardinality
    if k > n:
        raise ValidationError("Cardinality cannot exceed the number of assets.")

    def solve_support(support, signal):
        ix = np.asarray(support, dtype=np.intp)
        w = _solve_subspace(
            signal[ix],
            cov[np.ix_(ix, ix)],
            previous[ix],
            risk,
            turnover,
            lo[ix],
            hi[ix],
            a[:, ix],
            al,
            au,
        )
        if w is None:
            return None
        full = np.zeros(n)
        full[ix] = w
        return full

    def objective(w):
        return (
            0.5 * risk * float(w @ cov @ w)
            - float(mu @ w)
            + turnover * float(np.abs(w - previous).sum())
        )

    if k == n:
        supports = (tuple(range(n)),)
        mode = "constrained_continuous"
    elif exact_budget is None or comb(n, k) <= exact_budget:
        supports = combinations(range(n), k)
        mode = "constrained_cardinality_exact"
    else:
        support = _feasible_support(mu, k, lo, hi, a, al, au)
        supports = () if support is None else (support,)
        mode = "constrained_cardinality_feasible"
    best, best_score = None, np.inf
    for support in supports:
        w = solve_support(support, mu)
        if w is not None:
            score = objective(w)
            if score < best_score:
                best, best_score = w, score
    if best is None:
        raise ValidationError("No portfolio satisfies the requested asset/exposure constraints.")
    quantum_selected = False
    # An optional quantum-derived proposal is evaluated against the same original
    # constrained objective; it cannot replace a better classical allocation.
    if candidate_mu is not None and mode == "constrained_cardinality_feasible":
        support = _feasible_support(candidate_mu, k, lo, hi, a, al, au)
        alternative = None if support is None else solve_support(support, mu)
        if alternative is not None and objective(alternative) < best_score - 1e-12:
            best, quantum_selected = alternative, True
            mode = "constrained_cardinality_quantum_proposal"
    return best, mode, quantum_selected
