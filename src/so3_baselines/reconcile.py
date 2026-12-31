"""Correction of three free forecasts to the identity u = 100 (1 - e / p).

Forecast reconciliation with non-linear constraints (Girolimetto, Panagiotelis, Di Fonzo and Li, 2025, arXiv 2510.21249):
minimize (z - y)' W^-1 (z - y) subject to g(z) = 0 (Eqs. 1 and 2), with sequential quadratic programming (Algorithm 1).
Every array has the rates in the order of panel.RATES: unemployment, employment, participation."""
import numpy as np
from scipy.optimize import minimize


def gap(z):
    """g(z): 0 when the three rates meet the identity."""
    return z[0] - 100 * (1 - z[1] / z[2])


def gap_gradient(z):
    return np.array([1., 100 / z[2], -100 * z[1] / z[2] ** 2])


def covariance(kind, errors=None):
    """W of Section 3: `ols` (identity, the default of nlcReco), `wls` (variances) or `shr` (shrunk towards the variances).

    `errors` holds forecast errors by row, and moments are not centered, as in the package."""
    if kind == "ols":
        return np.eye(3)
    e = np.asarray(errors, float)
    n, w = len(e), e.T @ e / len(e)
    diagonal = np.diag(np.diag(w))
    if kind == "wls":
        return diagonal
    if kind != "shr":
        raise ValueError("the covariance is ols, wls or shr")
    x = e / np.sqrt(np.diag(w))
    noise = ((x ** 2).T @ (x ** 2) - (x.T @ x) ** 2 / n) / (n * (n - 1))
    r = x.T @ x / n
    off = ~np.eye(3, dtype=bool)
    lam = float(np.clip(noise[off].sum() / (r[off] ** 2).sum(), 0, 1)) if n > 3 else 1.
    return lam * diagonal + (1 - lam) * w


def reconcile(base, w=None):
    """Coherent rates closest to `base` (..., 3) in the metric of `w`. NaN rows stay NaN; a failure of the solver raises."""
    base = np.asarray(base, float)
    root = np.linalg.cholesky(np.eye(3) if w is None else w)
    root = root / np.sqrt((root ** 2).sum() / 3)  # same minimum, and the tolerance does not depend on the units of W
    flat, out = base.reshape(-1, 3), np.full((base.size // 3, 3), np.nan)
    for i, y in enumerate(flat):
        if np.isnan(y).any():
            continue
        # With z = y + root d the objective is d'd / 2, so a small variance does not slow the solver down.
        s = minimize(lambda d: .5 * d @ d, np.zeros(3), jac=lambda d: d, method="SLSQP",
                     constraints={"type": "eq", "fun": lambda d: gap(y + root @ d), "jac": lambda d: root.T @ gap_gradient(y + root @ d)},  # noqa: B023
                     options={"ftol": 1e-10, "maxiter": 200})
        z = y + root @ s.x
        # Near a coherent forecast the solver can reach the minimum and still stop at its iteration limit, so the two conditions of a
        # minimum are checked instead of its flag: the constraint, and a step that is parallel to the gradient of the constraint.
        g = root.T @ gap_gradient(z)
        if abs(gap(z)) > 1e-7 or np.abs(root @ (s.x - g * (g @ s.x) / (g @ g))).max() > 1e-5:
            raise RuntimeError(f"no coherent solution for {y}: {s.message}")
        out[i] = z
    return out.reshape(base.shape)
