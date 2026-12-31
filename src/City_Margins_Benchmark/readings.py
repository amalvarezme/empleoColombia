"""E7: shares by period, usual and recent, slowdown, phases, return and turn, energy of the inputs and the present forecasts. No claim is tested.

python -m City_Margins_Benchmark.readings PANEL.csv FOLDER [--out FOLDER/readings] [--survey SURVEY.csv ...]

FOLDER holds forecasts.npz (E1) and reasons.npz (E3), with forecasts.json. The forecasters of the slowdown and of the present are fitted here, with the
refit of each year, because the stored runs keep no models. Writes readings.json, slowdown.npz, present.json and its SHA-256 (present.sha256) for an
external time stamp; this program contacts no service. `--survey` gives the persons interviewed by year and city; without it the survey error is the same
in every city."""
import argparse
import csv
import hashlib
import json
import os
import unicodedata
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np  # noqa: E402
from City_Margins import forecaster as F  # noqa: E402
from City_Margins import reasons as R  # noqa: E402
from City_Margins.identity import employment, unemployment  # noqa: E402
from City_Margins.margins import margins  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from so3_baselines.panel import HORIZONS, PANDEMIC, RATES, read  # noqa: E402

from .runs import MEMBERS, until  # noqa: E402
from .score import versions  # noqa: E402

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Phases and energy", "Regions and variability", "Two economic readings"],
    "equations": ["17", "20", "21", "22", "23", "24"],
    "invariants": ["shares_add_to_one", "usual_state_uses_earlier_years", "energy_parts_add_up", "walk_without_return_earns_no_reading"],
}

U, E, P = F.U, F.E, F.P
SEED = 1701
PERIODS = {"before the shocks": (2007, 2012), "payroll cut": (2013, 2015), "migration": (2016, 2019), "pandemic": (2020, 2021), "recent": (2022, 2026)}
ERROR = (.85, .81, .83)  # survey error of a quarter, median of cities: employment, participation and their correlation (so3_phase_planes.py)
DESIGN = 1.5  # design effect of the survey
SIZES = (.5, 1., 1.5, 2., -2.)  # points by which growth is lowered; -2 raises it
GROWTH = ("activity_growth", "department_growth")
VARIANTS = ("expected growth kept", "expected growth lowered alike")
RETURN_QUARTERS = 16  # a period is fitted with at least this many quarters
PHASES = ("expansion with entry", "employment with exit", "search without jobs", "contraction with exit")


def years(panel):
    return panel.quarters // 4


def in_period(panel, period):
    lo, hi = PERIODS[period]
    return (years(panel) >= lo) & (years(panel) <= hi)


def interval(values, level=.95):
    values = values[~np.isnan(values)]
    return [float(np.quantile(values, q)) for q in ((1 - level) / 2, (1 + level) / 2)] if len(values) else None


def redrawn(year, cities, draws, seed=SEED):
    """Weights [draw, quarter, city] when cities and years are drawn again."""
    rng = np.random.default_rng(seed)
    names, at = np.unique(year, return_inverse=True)
    y = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), draws)
    c = rng.multinomial(cities, np.full(cities, 1 / cities), draws)
    return y[:, at, None] * c[:, None, :]


# Shares of the movement: common, regional and of one city (Eq. 17)


def region_share(y, members):
    """Share of the regional part of y [quarter, city], already without the common part, for groups `members` [draw, group, city]."""
    total = np.einsum("dgc,cj,dgj->dg", members, y.T @ y, members)
    return (total / members.sum(2).clip(min=1)).sum(1)


def region_reading(x, labels, draws=9999, seed=SEED):
    """Shares of the changes x [quarter, city], against groups of the same sizes formed at random and against independent noise."""
    x, rng = np.asarray(x, float), np.random.default_rng(seed)
    labels = np.unique(labels, return_inverse=True)[1]
    y = x - x.mean(0)
    total, common = (y ** 2).sum(), y.mean(1, keepdims=True)
    rest = y - common
    groups = np.eye(labels.max() + 1)[labels].T
    share = float(region_share(rest, groups[None])[0] / total)
    random = region_share(rest, groups[:, rng.permuted(np.tile(np.arange(len(labels)), (draws, 1)), axis=1)].transpose(1, 0, 2)) / total
    sd = y.std(0)
    noise = []
    for _ in range(draws):
        z = rng.normal(size=x.shape) * sd
        z = z - z.mean(0)
        m = z.mean(1, keepdims=True)
        noise.append([len(sd) * (m ** 2).sum(), region_share(z - m, groups[None])[0], (z ** 2).sum()])
    noise = np.array(noise)
    one = len(sd) * (common ** 2).sum() / total
    q95 = float(np.quantile(random, .95))
    alone = dict(zip(("common", "region"), (noise[:, :2] / noise[:, 2:]).mean(0).tolist()))
    return {"common": float(one), "region": share, "city": float(1 - one - share), "random groups": float(random.mean()),
            "random groups, 95th percentile": q95, "probability": float((1 + (random >= share - 1e-12).sum()) / (draws + 1)),
            "region named": bool(share > q95), "noise alone": {**alone, "city": 1 - alone["common"] - alone["region"]}}


def regions(panel, draws=9999):
    """Yearly changes of unemployment and of its two margins, by the period of their last quarter."""
    u, e, p = panel.rates
    me, mp = margins(e[:-4], p[:-4], e[4:], p[4:])
    out = {}
    for period in PERIODS:
        k = in_period(panel, period)[4:]
        if k.sum() > 1:
            out[period] = {"quarters": int(k.sum()), **{name: region_reading(x[k], panel.regions, draws)
                                                         for name, x in (("unemployment", u[4:] - u[:-4]), ("employment margin", me), ("participation margin", mp))}}
    return out


# Usual state, survey error


def usual(x, quarters, least=5):
    """Mean of the same quarter in the earlier years, without 2020 and 2021; NaN with fewer than `least` of them. x [quarter, ...]."""
    out = np.full(x.shape, np.nan)
    calm = ~np.isin(quarters, PANDEMIC)
    for t in range(len(x)):
        past = [k for k in range(t - 4, -1, -4) if calm[k]]
        if len(past) >= least:
            out[t] = x[past].mean(0)
    return out


def scales(d, least=4):
    """Standard deviation of the distances of the earlier quarters; NaN with fewer than `least` of them."""
    has = ~np.isnan(d)
    value = np.where(has, d, 0.)
    before = lambda a: np.concatenate([np.zeros_like(a[:1]), np.cumsum(a, 0)[:-1]])
    n, s, q = before(has * 1.), before(value), before(value ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= least, np.sqrt(np.maximum(q / n - (s / n) ** 2, 0)), np.nan)


def constant_error(quarters, cities):
    return tuple(np.full((quarters, cities), v) for v in ERROR)


def plain(name):
    return "".join(k for k in unicodedata.normalize("NFD", name.upper().replace(" D.C.", "")) if not unicodedata.combining(k)).strip()


def survey_error(panel, files):
    """Standard error of the two rates [quarter, city] and their correlation, from the persons interviewed (column n, by year and city)."""
    if not files:
        return constant_error(len(panel.quarters), len(panel.cities))
    persons = {}
    for f in files:
        with open(f, newline="") as h:
            persons |= {(int(r["y"]), plain(r["city"])): float(r["n"]) for r in csv.DictReader(h)}
    have = sorted({y for y, _ in persons})
    nearest = lambda y: min(have, key=lambda k: abs(k - y))  # a year without its file takes the closest one
    n = np.array([[persons[nearest(y), plain(c)] for c in panel.cities] for y in years(panel)])
    e, p = panel.rates[E], panel.rates[P]
    n = n / 4 / (e / 100)  # persons of working age interviewed in the quarter
    sd_e, sd_p = (np.sqrt(DESIGN * r * (100 - r) / n) for r in (e, p))
    return sd_e, sd_p, np.sqrt(e / 100 * (1 - p / 100) / (p / 100 * (1 - e / 100)))


def draw_error(error, rng, draws):
    """Errors [quarter, city, rate, draw]."""
    sd_e, sd_p, rho = (v[..., None] for v in error)
    a, b = rng.normal(size=(2, *sd_e.shape[:2], draws))
    return np.stack([sd_e * a, sd_p * (rho * a + np.sqrt(1 - rho ** 2) * b)], 2)


# Usual and recent (Eq. 20)


def fit_two(y, ubar, distance, w):
    """Slopes on the usual rate and on the distance, weighted; w [..., case]."""
    x = np.column_stack([np.ones_like(ubar), ubar, distance])
    a = np.einsum("...n,ni,nj->...ij", w, x, x)
    b = np.einsum("...n,ni,n->...i", w, x, y)
    return np.linalg.solve(a, b[..., None])[..., 1:, 0]


def usual_recent(panel, forecasts, error, least=5, draws=2000, seed=SEED):
    """`forecasts` [rate, origin, city, horizon]. Origins with a forecast whose origin and target are not in 2020 or 2021."""
    u, e, p = panel.rates
    ubar = usual(u, panel.quarters, least)
    rng, calm, out = np.random.default_rng(seed), ~np.isin(panel.quarters, PANDEMIC), {}
    noise = draw_error(error, rng, 200)
    T, C = u.shape
    for h in (1, 4):
        f = forecasts[..., h - 1]
        ok = np.zeros(u.shape, bool)
        ok[:T - h] = (calm[:T - h] & calm[h:])[:, None]
        ok &= ~np.isnan(ubar) & ~np.isnan(f[U])
        t, c = np.nonzero(ok)
        if len(np.unique(t)) < 2:
            out[str(h)] = None
            continue
        base, d = ubar[t, c], u[t, c] - ubar[t, c]
        later = {"observed": (e[t + h, c], p[t + h, c]), "forecast": (f[E, t, c], f[P, t, c])}
        weights = redrawn(years(panel)[t], C, draws, seed)[:, np.arange(len(t)), c]
        got = {"origins": len(np.unique(t)), "cases": len(t)}
        slope = {}
        for kind, (e1, p1) in later.items():
            me, mp = margins(e[t, c], p[t, c], e1, p1)
            rows = {"unemployment": me + mp, "employment margin": me, "participation margin": mp}
            slope[kind] = {k: (fit_two(y, base, d, np.ones(len(t))), fit_two(y, base, d, weights)) for k, y in rows.items()}
            got[kind] = {part: {k: {"slope": float(v[0][i]), "interval": interval(v[1][:, i])} for k, v in slope[kind].items()} for i, part in enumerate(("usual", "distance"))}
            got[kind]["distance minus usual"] = {k: {"difference": float(v[0][1] - v[0][0]), "interval": interval(v[1][:, 1] - v[1][:, 0])} for k, v in slope[kind].items()}
        low = got["forecast"]["distance minus usual"]["unemployment"]["interval"]
        got["forecaster tells them apart"] = bool(got["forecast"]["distance"]["unemployment"]["slope"] < 0 and (low[1] < 0 or low[0] > 0))
        # Error of the state at the origin enters the distance and, with the opposite sign, the change: that covariance alone, over the variance of the distance.
        x = np.column_stack([np.ones_like(base), base])
        var = (d - x @ np.linalg.lstsq(x, d, rcond=None)[0]).var()
        es, ps = e[t, c][:, None], p[t, c][:, None]
        en, pn = es + noise[t, c, 0], ps + noise[t, c, 1]
        du = unemployment(en, pn) - unemployment(es, ps)
        me, mp = margins(en, pn, es, ps)
        got["survey error alone, slope on the distance"] = {k: float(((v - v.mean(0)) * (du - du.mean(0))).mean() / var)
                                                            for k, v in (("unemployment", me + mp), ("employment margin", me), ("participation margin", mp))}
        out[str(h)] = got
    return out


# Slowdown (Eq. 21)


def slower(c, names, size, expected):
    """Cases with the yearly growth of the last four quarters lowered by `size` points."""
    lowered = c.inputs.copy()
    for k in (*GROWTH, *(("expected_growth",) if expected else ())):
        lowered[:, names.index(k)] -= size
    return c.with_inputs(c.history, lowered)


def slowdown(panel, models, origins):
    """Response of the margins [variant, size, member, origin, city, horizon, margin] of the fitted forecasters `models` = {rate: {member: model}}.

    The members are the trees, the networks and their mean. The variants and sizes are VARIANTS and SIZES."""
    c, n = F.cases(panel, origins), len(panel.cities)

    def forecast(x):
        change = np.stack([np.stack([models[k][m](x) for m in MEMBERS]) for k in (U, P)])  # rate, member, case, horizon
        change = np.concatenate([change, change.mean(1, keepdims=True)], 1)
        return np.stack([np.stack([R.forecast_margins(x.history, change[0, m, :, j], change[1, m, :, j]) for j in range(len(HORIZONS))], 1) for m in range(3)])

    base = forecast(c)
    out = np.array([[forecast(slower(c, panel.input_names, size, lowered)) - base for size in SIZES] for lowered in (False, True)])
    return out.reshape(2, len(SIZES), 3, len(origins), n, len(HORIZONS), 2)


def response_summary(panel, response, origins, draws=2000, seed=SEED):
    """Mean over origins and cities, with cities and years drawn again."""
    year = years(panel)[origins]
    w = redrawn(year, len(panel.cities), draws, seed).astype(float)
    w /= w.sum((1, 2), keepdims=True)
    mean = response.mean((3, 4))
    boot = np.einsum("doc,vsmochq->dvsmhq", w, response, optimize=True)
    names = (*MEMBERS, "mean")
    return [{"variant": v, "points lowered": s, "member": m, "horizon": h, "margin": q, "response": float(mean[i, j, k, a, b]),
             "interval": interval(boot[:, i, j, k, a, b])}
            for i, v in enumerate(VARIANTS) for j, s in enumerate(SIZES) for k, m in enumerate(names)
            for a, h in enumerate(HORIZONS) for b, q in enumerate(("employment", "participation"))]


def past_growth(panel, draws=2000, seed=SEED):
    """Slope of unemployment h quarters later on the growth of the department, given the rate, its rise over a year and the quarter; 2012 to 2019."""
    u, g = panel.rates[U], panel.inputs[panel.input_names.index("department_growth")]
    T, C, out = *u.shape, {}
    for h in HORIZONS:
        ok = np.zeros(u.shape, bool)
        ok[4:T - h] = ((years(panel)[4:T - h] >= 2012) & (years(panel)[4 + h:] <= 2019))[:, None]
        ok &= ~np.isnan(g)
        t, c = np.nonzero(ok)
        if len(np.unique(t)) < 2:
            continue
        x = np.column_stack([g[t, c], u[t, c], u[t, c] - u[t - 4, c], np.eye(4)[panel.quarters[t] % 4]])
        w = np.concatenate([np.ones((1, len(t))), redrawn(years(panel)[t], C, draws, seed)[:, np.arange(len(t)), c]])
        a = np.einsum("dn,ni,nj->dij", w, x, x, optimize=True)
        b = np.einsum("dn,ni,n->di", w, x, u[t + h, c], optimize=True)
        slope = np.einsum("dij,dj->di", np.linalg.pinv(a), b)[:, 0]
        out[str(h)] = {"slope": float(slope[0]), "interval": interval(slope[1:]), "cases": len(t)}
    return out


# Phases, return and turn (Eqs. 22 and 23)


def phase(e, p):
    """Index in PHASES of the signs of the two distances."""
    return np.where(e >= 0, np.where(p >= 0, 0, 1), np.where(p >= 0, 2, 3))


def phases(panel, forecasts, error, least=5, draws=200, seed=SEED):
    """By period of the target quarter: observed phases, those of survey error alone and, one quarter ahead, those of the forecast and of the last quarter."""
    s = np.stack([panel.rates[E], panel.rates[P]], -1)
    base = usual(s, panel.quarters, least)
    d = s - base
    f = np.full(d.shape, np.nan)
    f[1:] = np.stack([forecasts[E, :-1, :, 0], forecasts[P, :-1, :, 0]], -1) - base[1:]
    noise = draw_error(error, np.random.default_rng(seed), draws)
    pure = noise - usual(noise, panel.quarters, least)  # no true distance: only error, through the same usual state
    out = {}
    for period in PERIODS:
        k = in_period(panel, period)
        seen = k[:, None] & ~np.isnan(d[..., 0])
        if not seen.any():
            continue
        share = lambda x: {name: float((x == i).mean()) for i, name in enumerate(PHASES)}
        got = {"cases": int(seen.sum()), "observed": share(phase(d[seen][:, 0], d[seen][:, 1])),
               "survey error alone": share(phase(pure[seen][:, 0], pure[seen][:, 1]))}
        both = seen & ~np.isnan(f[..., 0])
        both[0] = False
        both[1:] &= ~np.isnan(d[:-1, :, 0])
        if both.any():
            t, c = np.nonzero(both)
            now, said, last = (phase(x[..., 0], x[..., 1]) for x in (d[t, c], f[t, c], d[t - 1, c]))
            got |= {"forecast cases": len(t), "observed, forecast cases": share(now), "forecast": share(said),
                    "same phase as observed: forecast": float((now == said).mean()), "same phase as observed: last quarter": float((now == last).mean())}
        out[period] = got
    return out


def plane_states(s, quarters, least, few):
    """States x [quarter, city, rate, ...] and their step to the next quarter, both with the scales of the origin."""
    d = s - usual(s, quarters, least)
    scale = scales(d, few)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = d / scale
        step = np.full(x.shape, np.nan)
        step[:-1] = d[1:] / scale[:-1] - x[:-1]
    return x, step


def step_matrix(x, step, use):
    """Pooled A of Eq. (23), by draw; `use` [quarter, city] names the cases. x and step [quarter, city, 2, draw]."""
    keep = use[..., None, None]
    x, step = np.where(keep, np.nan_to_num(x), 0), np.where(keep, np.nan_to_num(step), 0)
    a = np.einsum("tcin,tcjn->nij", x, x, optimize=True)
    b = np.einsum("tcin,tcjn->nij", x, step, optimize=True)
    return np.linalg.solve(a, b).transpose(0, 2, 1)


def split(a):
    """Decay, turn and both eigenvalues of R for matrices [draw, 2, 2]."""
    r = np.linalg.eigvalsh(-(a + a.transpose(0, 2, 1)) / 2)
    return -(a[:, 0, 0] + a[:, 1, 1]) / 2, (a[:, 1, 0] - a[:, 0, 1]) / 2, r


def psd(m):
    v, q = np.linalg.eigh(m)
    return q * np.sqrt(np.maximum(v, 1e-4))[..., None, :]


def without_return(s, quarters, error, draws, seed=SEED, common=True):
    """Walks without return [quarter, city, rate, draw] with the season, the spread of the data and the survey error.

    With `common`, the cities share the part of their steps that the data share."""
    T, C, _ = s.shape
    calm = ~np.isin(quarters[4:], PANDEMIC) & ~np.isin(quarters[:-4], PANDEMIC)
    change = (s[4:] - s[:-4])[calm]
    change = change - change.mean(0)
    sd_e, sd_p, rho = error
    cov = np.array([[(sd_e ** 2).mean(0), (rho * sd_e * sd_p).mean(0)], [(rho * sd_e * sd_p).mean(0), (sd_p ** 2).mean(0)]]).transpose(2, 0, 1)
    own = (np.einsum("tci,tcj->cij", change, change) / len(change) - 2 * cov) / 4  # quarterly steps left after the season and twice the error
    mean = change.mean(1)
    root = psd((mean.T @ mean / len(mean) - 2 * cov.mean(0) / C) / 4) if common else np.zeros((2, 2))
    rest = psd(own - root @ root.T)
    rng = np.random.default_rng(seed)
    move = np.einsum("cij,tcjn->tcin", rest, rng.normal(size=(T, C, 2, draws)), optimize=True)
    move += np.einsum("ij,tjn->tin", root, rng.normal(size=(T, 2, draws)))[:, None]
    season = np.stack([s[quarters % 4 == q].mean(0) - s.mean(0) for q in range(4)])
    return (s.mean(0) + season[quarters % 4])[..., None] + np.cumsum(move, 0) + draw_error(error, rng, draws)


def plane(s, quarters, error, forecasts=None, least=5, few=4, walks=2000):
    """Eq. (23) on the observed states s [quarter, city, (employment, participation)], on the whole line and by period, against walks without return.

    `forecasts` [quarter of the origin, city, rate] gives the states forecast one quarter ahead."""
    year, calm = quarters // 4, ~np.isin(quarters, PANDEMIC)
    x, step = plane_states(s, quarters, least, few)
    kinds = {"walks, common part": plane_states(without_return(s, quarters, error, walks, common=True), quarters, least, few),
             "walks, independent cities": plane_states(without_return(s, quarters, error, walks, common=False), quarters, least, few)}
    sources = {"observed": step}
    if forecasts is not None:
        base = usual(s, quarters, least)
        scale = scales(s - base, few)
        said = np.full(s.shape, np.nan)
        said[:-1] = (forecasts[:-1] - base[1:]) / scale[:-1] - x[:-1]
        sources["forecast"] = said
    after = np.append(calm[1:], False)
    windows = {"whole line": calm & after}
    for name, (lo, hi) in PERIODS.items():
        inside = (year >= lo) & (year <= hi)
        windows[name] = inside & np.append(inside[1:], False)
    out = {}
    for kind, later in sources.items():
        for window, quarter in windows.items():
            use = quarter[:, None] & np.isfinite(x).all(-1) & np.isfinite(later).all(-1)
            count = int(use.any(1).sum()) + 1
            if not use.any() or (window != "whole line" and count < RETURN_QUARTERS):
                continue
            a = step_matrix(x[..., None], later[..., None], use)
            decay, turn, r = split(a)
            got = {"quarters": count, "cases": int(use.sum()), "A": a[0].round(6).tolist(), "decay": float(decay[0]), "turn": float(turn[0]),
                   "smallest eigenvalue of R": float(r[0, 0]), "largest eigenvalue of R": float(r[0, 1]),
                   "conservative part J": ((a[0] - a[0].T) / 2).round(6).tolist(), "dissipative part R": (-(a[0] + a[0].T) / 2).round(6).tolist()}
            for name, (wx, wstep) in kinds.items():
                wd, wt, wr = split(step_matrix(wx, wstep, use))
                got[name] = {"decay, 95th percentile": float(np.quantile(wd, .95)), "turn, 2.5th and 97.5th percentiles": interval(wt),
                             "share with R positive semidefinite": float((wr[:, 0] >= 0).mean())}
            walk = got["walks, common part"]
            got["return earned"] = bool(got["smallest eigenvalue of R"] >= 0 and got["decay"] > walk["decay, 95th percentile"])
            low, high = walk["turn, 2.5th and 97.5th percentiles"]
            got["turn beyond the walks"] = bool(not low <= got["turn"] <= high)
            out[f"{kind}, {window}"] = got
    return out


# Energy of the inputs (Eq. 24)


def states_of(e, p, m_e, m_p):
    """The later (employment, participation) that gives these margins from (e, p): the root of Eq. (4) near the present state."""
    a, b = -m_e / 50, -m_p / 50
    # With y = 1/p + 1/p1:  2 e y^2 + (a - b - 4 e / p) y - 2 a / p = 0
    k = a - b - 4 * e / p
    y = (-k + np.sqrt(k ** 2 + 16 * e * a / p)) / (4 * e)
    return e + a / y, 1 / (y - 1 / p)


def energy(panel, stored, least=5, few=4):
    """Parts of E3, one quarter ahead, as the energy each block adds to the distance between a city and its usual state.

    The sets of E3 keep the margins; with the last state of each set they give the step of the two rates, whose Shapley parts enter Eq. (24). The
    signs are confirmed by Eq. (10) with the parts of each member and method, turned into points of each rate at the forecast state."""
    s = np.stack([panel.rates[E], panel.rates[P]], -1)
    base = usual(s, panel.quarters, least)
    d = s - base
    scale = scales(d, few)
    origins = [t for t in sorted({int(k.split()[0]) for k in stored if k.endswith("set_values")})
               if t + 1 < len(panel.quarters) and np.isfinite(scale[t]).all() and np.isfinite(d[[t, t + 1]]).all()]
    if not origins:
        return None
    rows, mismatch = {k: [] for k in ("parts", "base", "change of energy", "confirmed", "phase", "residual")}, 0.
    for t in origins:
        v = np.asarray(stored[f"{t} set_values"], float)  # city, past origin, set, margin
        past = R.past_origins(panel, t)
        if v.shape[1] != len(past):
            raise ValueError(f"the stored sets of origin {t} have {v.shape[1]} past origins and the panel gives {len(past)}")
        take = lambda rate, block: np.where(R.SETS[None, None, :, block], panel.rates[rate, t][:, None, None], panel.rates[rate, past].T[:, :, None])
        e, p = take(E, 0), take(P, 1)
        later = states_of(e, p, v[..., 0], v[..., 1])
        step = np.stack([later[0] - e, later[1] - p], -1)
        du, dp = np.asarray(stored[f"{t} change"], float).mean(1)  # the stored forecast in double precision
        u1, p1 = panel.rates[U, t] + du, panel.rates[P, t] + dp
        exact = np.stack([employment(u1, p1), p1], -1)
        mismatch = max(mismatch, float(np.abs(step[:, :, -1] - (exact - s[t])[:, None]).max()))
        step[:, :, -1] = (exact - s[t])[:, None]
        v_step = step.mean(1)
        phi = R.parts_of(v_step)  # city, block, rate
        x = d[t] / scale[t]
        x1 = (exact - base[t + 1]) / scale[t]
        middle = (x + x1) / 2
        w = np.einsum("cr,cbr->cb", middle / scale[t], phi)
        rest = np.einsum("cr,cr->c", middle / scale[t], v_step[:, 0] - (base[t + 1] - base[t]))
        change = ((x1 ** 2).sum(1) - (x ** 2).sum(1)) / 2
        kappa = np.stack([-50 * (1 / s[t, :, 1] + 1 / p1), 50 * (s[t, :, 0] + exact[:, 0]) / (s[t, :, 1] * p1)], -1)
        four = [np.asarray(stored[f"{t} {key}"], float)[0, m] for key in ("phi_members", "psi") for m in range(2)]
        signs = [np.einsum("cr,cbr->cb", middle / scale[t], one / kappa[:, None]) for one in four]
        for k, value in zip(rows, (w, rest, change, R.confirmed(*signs), phase(x[:, 0], x[:, 1]), np.abs(rest + w.sum(1) - change))):
            rows[k].append(value)
    out = {k: np.stack(v) for k, v in rows.items()}
    return out | {"origins": origins, "residual": float(out["residual"].max()), "mismatch with the stored forecast": mismatch}


def energy_table(panel, got, draws=2000, seed=SEED):
    """By block and phase of the city at the origin: energy added and removed, mean over cases, and share of confirmed signs."""
    w = redrawn(years(panel)[got["origins"]], len(panel.cities), draws, seed).astype(float)
    out = []
    for b, block in enumerate(R.BLOCKS):
        for i, name in enumerate(PHASES):
            k = got["phase"] == i
            if not k.any():
                continue
            v = got["parts"][..., b]
            row = {"block": block, "phase": name, "cases": int(k.sum()), "share confirmed": float(got["confirmed"][..., b][k].mean())}
            for label, value in (("energy added", np.maximum(v, 0)), ("energy removed", np.minimum(v, 0))):
                with np.errstate(invalid="ignore"):
                    boot = (w * k * value).sum((1, 2)) / (w * k).sum((1, 2))
                row |= {label: float(value[k].mean()), f"{label}, interval": interval(boot)}
            out.append(row)
    return out


# The present


def fit_plan(panel, first_year):
    """(last quarter used to fit, origins it serves): the refit of each year, up to the last quarter of the panel."""
    start, n = first_year * 4 - 1 - int(panel.quarters[0]), len(panel.quarters)
    plan = [(s, list(range(s, min(s + 4, n)))) for s in range(start, n, 4)]
    return [(s, o) for s, o in plan if o]


def fit_one(panel, last, rate, member, repetitions):
    seeds = [k for i in range(repetitions) for k in F.seeds(i)]
    return F.fit(panel, last, rate, seeds, members=(member,))[member]


def fit_all(panel, first_year, repetitions, workers):
    """{last quarter of the fit: {rate: {member: model}}} for unemployment and participation."""
    plan = fit_plan(panel, first_year)
    jobs = [(s, r, m) for s, _ in plan for r in (U, P) for m in MEMBERS]
    got = Parallel(workers)(delayed(fit_one)(panel, *j, repetitions) for j in jobs)
    out = {}
    for (s, r, m), model in zip(jobs, got):
        out.setdefault(s, {}).setdefault(r, {})[m] = model
    return out


def present(panel, models):
    """Forecasts of the four quarters after the last one of the panel, with their reasons, from the reference version."""
    t, n = len(panel.quarters) - 1, len(panel.cities)
    c, owner = F.cases(panel, [t]), R.owners(panel.input_names)
    change = {k: (models[k]["trees"](c) + models[k]["attention"](c)) / 2 for k in (U, P)}
    rates = F.rates(c, change[U], change[P])  # rate, city, horizon
    q = int(panel.quarters[t])
    out = {"origin": panel.label(t), "cities": list(panel.cities), "blocks": list(R.BLOCKS), "margins": ["employment", "participation"], "horizons": []}
    for h in HORIZONS:
        row = {"quarter": f"{(q + h) // 4}Q{(q + h) % 4 + 1}", **{name: rates[i, :, h - 1].tolist() for i, name in enumerate(RATES)}}
        past = R.past_origins(panel, t, h)
        row["margins of the change"] = R.forecast_margins(c.history, change[U][:, h - 1], change[P][:, h - 1]).tolist()
        if past:
            back = F.cases(panel, past)[(np.arange(n)[:, None] + n * np.arange(len(past))).ravel()]
            why = R.explain(models, c, back, owner, h)
            row |= {"past origins": [panel.label(k) for k in past], "usual margins": why["base"].tolist(),
                    "parts": why["phi"]["mean"].tolist(), "confirmed": why["confirmed"].tolist()}
        out["horizons"].append(row)
    return out


def stamp(record, folder):
    """Writes the forecasts once and their SHA-256, for an external time stamp made outside this program."""
    file = Path(folder) / "present.json"
    if file.exists():
        raise SystemExit(f"{file} exists: stored forecasts are not written again")
    body = (json.dumps(record, indent=1, sort_keys=True) + "\n").encode()
    file.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    file.with_suffix(".sha256").write_text(f"{digest}  {file.name}\n")
    return digest


def first_figure_error(record, panel):
    """Absolute error of the stored forecasts on a panel that has published their quarters, by rate and horizon."""
    labels = [panel.label(t) for t in range(len(panel.quarters))]
    cities = [panel.cities.index(c) for c in record["cities"]]
    return {row["quarter"]: {name: float(np.abs(np.array(row[name]) - panel.rates[i, labels.index(row["quarter"]), cities]).mean()) for i, name in enumerate(RATES)}
            for row in record["horizons"] if row["quarter"] in labels}


def finite(x):
    """The record with null where a number does not exist, so that it stays valid JSON."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def run(panel_path, folder, out=None, survey=(), least_years=5, from_year=2022, repetitions=5, workers=2, groups=9999, walk_draws=2000, draws=2000):
    folder = Path(folder)
    out = Path(out) if out else folder / "readings"
    for name in ("readings.json", "present.json"):  # known before the long fits
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists")
    panel = read(panel_path)
    last = json.loads((folder / "forecasts.json").read_text())["last quarter"]
    panel = until(panel, last)
    changes, reasons = np.load(folder / "forecasts.npz")["changes"], np.load(folder / "reasons.npz")
    if changes.shape[3] != len(panel.quarters):
        raise SystemExit("forecasts.npz was made with another panel")
    forecasts = versions(panel, changes)["reference"]
    error = survey_error(panel, survey)
    states = np.stack([panel.rates[E], panel.rates[P]], -1)
    got = {"panel": Path(panel_path).name, "panel sha256": hashlib.sha256(Path(panel_path).read_bytes()).hexdigest(), "last quarter": last,
           "settings": {"survey": [Path(f).name for f in survey] or "constant", "least years of the usual state": least_years, "repetitions": repetitions,
                        "groups": groups, "walks": walk_draws, "draws": draws, "seed": SEED},
           "regions": regions(panel, groups),
           "usual and recent": usual_recent(panel, forecasts, error, least_years, draws),
           "phases": phases(panel, forecasts, error, least_years),
           "plane": plane(states, panel.quarters, error, np.stack([forecasts[E, ..., 0], forecasts[P, ..., 0]], -1), least_years, walks=walk_draws),
           "past growth": past_growth(panel, draws)}
    blocks = energy(panel, reasons, least_years)
    if blocks is None:
        got["energy"] = None
    else:
        if blocks["residual"] >= 1e-8 or blocks["mismatch with the stored forecast"] > 1e-3:
            raise SystemExit(f"energy: residual {blocks['residual']}, mismatch {blocks['mismatch with the stored forecast']}")
        got["energy"] = {"origins": [panel.label(t) for t in blocks["origins"]], "residual": blocks["residual"],
                         "mismatch with the stored forecast": blocks["mismatch with the stored forecast"], "table": energy_table(panel, blocks, draws)}
    models = fit_all(panel, from_year, repetitions, workers)
    plan = fit_plan(panel, from_year)
    origins = [o for _, served in plan for o in served if years(panel)[o] >= from_year]
    response = np.concatenate([slowdown(panel, models[s], served_) for s, served in plan if (served_ := [o for o in served if o in origins])], 3)
    got["slowdown"] = {"origins": [panel.label(t) for t in origins], "response": response_summary(panel, response, origins, draws)}
    # Largest difference between these fits and the stored reference forecasts, at the origins both have
    gaps = [np.abs(F.rates(c, *((models[s][k]["trees"](c) + models[s][k]["attention"](c)) / 2 for k in (U, P))).reshape(3, len(served), -1, F.H)
                   - forecasts[:, served]) for s, served in plan for c in (F.cases(panel, served),)]
    got["largest difference with the stored forecasts"] = float(np.nanmax(np.concatenate(gaps, 1)))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "slowdown.npz", response=response, origins=np.array(origins), sizes=np.array(SIZES))
    last_fit = plan[-1][0]
    digest = stamp(present(panel, models[last_fit]) | {"panel sha256": got["panel sha256"], "fitted with the quarters up to": panel.label(last_fit)}, out)
    got["present sha256"] = digest
    (out / "readings.json").write_text(json.dumps(finite(got), indent=1, allow_nan=False) + "\n")
    return got


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("panel_path", metavar="panel")
    a.add_argument("folder", type=Path, help="folder with forecasts.npz, forecasts.json and reasons.npz")
    a.add_argument("--out", type=Path, help="folder of the results; FOLDER/readings without it")
    a.add_argument("--survey", nargs="*", default=(), help="csv files with y, city and n")
    a.add_argument("--least-years", type=int, default=5, help="earlier years behind a usual state; below 5 only to rehearse on 2007 to 2012")
    a.add_argument("--from-year", type=int, default=2022, help="first origin year of the slowdown and of the fits")
    a.add_argument("--repetitions", type=int, default=5)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--groups", type=int, default=9999)
    a.add_argument("--walks", type=int, default=2000, dest="walk_draws")
    a.add_argument("--draws", type=int, default=2000)
    got = run(**vars(a.parse_args()))
    print(json.dumps({"present sha256": got["present sha256"], "energy residual": (got["energy"] or {}).get("residual")}))


if __name__ == "__main__":
    main()
