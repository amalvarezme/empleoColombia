"""Test shared by E1, E2 and E3: signs of whole years are exchanged in every way. It declares no equation of the proposal."""
from itertools import product

import numpy as np


def yearly(values, quarters, mask=None):
    """Values [quarter, city] averaged over cities, then over the quarters of each year. NaN cells do not count."""
    v = np.asarray(values, float)
    has = ~np.isnan(v)
    if mask is not None:
        has &= np.asarray(mask, bool)[:, None]
    rows = has.any(1)
    quarter = np.where(has, v, 0)[rows].sum(1) / has[rows].sum(1)
    year = np.asarray(quarters)[rows] // 4
    return np.array([quarter[year == y].mean() for y in np.unique(year)])


def pairs(years):
    """Blocks of two years in a row, for the check with longer blocks."""
    return np.array([years[i:i + 2].mean() for i in range(0, len(years), 2)])


def subset_means(d):
    """Mean of every set of years that is not empty. Changing the signs of a set S keeps the statistic as high when mean(d[S]) <= limit."""
    s = np.array(list(product((0, 1), repeat=len(d))))[1:]
    return s @ d / s.sum(1)


def p_value(d, limit=0., side="greater"):
    """One-sided probability that the mean is not above (`greater`) or not below (`less`) the limit."""
    d = np.asarray(d, float) if side == "greater" else -np.asarray(d, float)
    limit = limit if side == "greater" else -limit
    return float((1 + (subset_means(d) <= limit + 1e-12).sum()) / 2 ** len(d))


def bound(d, side="greater", level=.05):
    """Value at which the test stops rejecting: lower bound for `greater`, upper bound for `less`. Infinite with too few years."""
    d = np.asarray(d, float) if side == "greater" else -np.asarray(d, float)
    k = int(np.floor(level * 2 ** len(d) + 1e-9))
    out = np.sort(subset_means(d))[k - 1] if k >= 1 else -np.inf
    return float(out if side == "greater" else -out)


def interval(d, level=.05):
    """Two-sided interval of the mean and probability of a zero mean, by the same exchange of signs."""
    return {"mean": float(np.mean(d)), "low": bound(d, "greater", level / 2), "high": bound(d, "less", level / 2), "p": min(1., 2 * min(p_value(d), p_value(d, side="less")))}


def holm(p):
    """Adjusted probabilities, in the order given."""
    p = np.asarray(p, float)
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out
