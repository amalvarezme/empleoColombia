"""Scores of E1, E2 and E3 from the stored runs.

python -m City_Margins_Benchmark.score PANEL.csv FOLDER [--first-year 2013] [--last-quarter 2012Q4]

Reads FOLDER/forecasts.npz and, if they exist, without_sign.npz, methods.npz, fewer.npz, tabicl.npz, chronos.npz, tabpfn-ts.npz, sources.npz and reasons.npz; calculates the baselines of the libraries,
and writes FOLDER/scores.json. Verdicts use one quarter ahead; four quarters and the path are secondary results."""
import argparse
import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from City_Margins import checks as C
from City_Margins import forecaster as F
from City_Margins import reasons as R
from City_Margins import scores as S
from City_Margins.identity import employment
from City_Margins.margins import margins
from scipy.stats import rankdata
from so3_baselines import linear_panel, statistical
from so3_baselines.panel import HORIZONS, RATES, absolute_errors, read, scored
from so3_baselines.reconcile import reconcile

from . import inference as T
from .runs import MEMBERS, SOURCES, only, until

U, E, P = F.U, F.E, F.P
LIMITS = {"employment": .03, "unemployment": .10}  # points, H1
CONDITIONS = ("persistence", "seasonal naive", "local linear", "SARIMA", "pooled ridge", "AutoARIMA", "AutoETS", "linear panel")
HYBRIDS = {"PSANH": "PSANH network", "LSTNet and SARIMA": "LSTNet", "ridge and SARIMA": "pooled ridge", "boosting and SARIMA": "gradient boosting"}
APART = ("Chronos-2", "TabPFN-TS", "without the sign of growth")  # no rank: the third is an ablation, the training data of the first cannot be checked, and the second is an outside reference of E6
AFTER_WEIGHTS = 2025 * 4 + 3  # first quarter after the weights of Chronos-2 were published (30 October 2025)
OWN = ("reference", "free", "free, corrected", "city by city")  # versions of PTAH
PATH = "path"
RIVALS = ("undivided", "same input, divided", "one reason, opposite sign", "forecast margin")
VERDICT_H5 = ("undivided", "one reason, opposite sign")  # H5 has to be better than both; the others are described


def coherent(panel, change):
    """Rates [rate, origin, city, horizon] from the changes of unemployment and participation; employment from the identity."""
    out = panel.rates[..., None] + change
    out[E] = employment(out[U], out[P])
    return out


def versions(panel, stored):
    """Forecasts of every version for a set of changes [member, repetition, rate, origin, city, horizon], averaged over repetitions."""
    change = stored.mean(1)
    joined = change.mean(0)
    free = panel.rates[..., None] + joined
    return {"reference": coherent(panel, joined), "free": free, "free, corrected": np.moveaxis(reconcile(np.moveaxis(free, 0, -1)), -1, 0),
            **{f"{m} alone": coherent(panel, change[i]) for i, m in enumerate(MEMBERS)}}


def others(panel, names, changes):
    """Forecasts of the methods of the two studies [method, repetition, rate, origin, city, horizon], and of each mean with SARIMA."""
    change = dict(zip(names, changes.mean(1)))
    change |= {k: (change[v] + change["SARIMA"]) / 2 for k, v in HYBRIDS.items() if v in change}
    return {k: coherent(panel, v) for k, v in change.items()}


def pick(errors, horizon):
    """Errors [.., city] at one horizon, or their mean over the path."""
    if horizon != PATH:
        return errors[..., horizon - 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quarters without any forecast
        return np.nanmean(errors, -1)


def test(d, quarters, mask, limit, side):
    """Result of the shared test for a difference [quarter, city]."""
    y = T.yearly(d, quarters, mask)
    two = T.pairs(y)
    return {"mean": float(y.mean()), "bound": T.bound(y, side), "other bound": T.bound(y, "less" if side == "greater" else "greater"), "limit": limit, "p": T.p_value(y, limit, side), "sd of years": float(y.std(ddof=1)), "years": len(y),
            "blocks of two years": {"bound": T.bound(two, side), "p": T.p_value(two, limit, side)}}


def accuracy(panel, forecasts, mask, horizon=1):
    """E1: errors, the conditions of H1, and the difference of every other method with PTAH."""
    err = {k: absolute_errors(panel, v) for k, v in forecasts.items()}
    mean = lambda e: float(np.nanmean(e[mask]))
    table = {k: {**{r: mean(pick(e[i], horizon)) for i, r in enumerate(RATES)}, "root mean square, unemployment": float(np.sqrt(np.nanmean(pick(e[U] ** 2, horizon)[mask])))} for k, e in err.items()}
    q, at = panel.quarters, {k: pick(e, horizon) for k, e in err.items()}
    ref = at["reference"]
    tests = {"employment against free": test(ref[E] - at["free"][E], q, mask, LIMITS["employment"], "less")}
    for k in CONDITIONS:
        if k in at:
            tests[f"unemployment against {k}"] = test(ref[U] - at[k][U], q, mask, LIMITS["unemployment"], "less")
    described = {k: T.interval(T.yearly(at[k][U] - ref[U], q, mask)) for k in at if k not in (*OWN, *CONDITIONS)}
    for k, p in zip(described, T.holm([v["p"] for v in described.values()]) if described else ()):
        described[k]["p, Holm"] = float(p)
    years = {k: T.yearly(at[k][U], q, mask) for k in at}
    short = [k for k in at if len(years[k]) < len(years["reference"])]  # no forecast in some year: compared in the others, without a rank
    ranked = [k for k in at if k not in (*APART, *OWN[1:], *short)]
    for k, r in zip(ranked, rankdata(np.stack([years[k] for k in ranked]), axis=0).mean(1)):
        table[k]["mean rank by year"] = float(r)
    return {"errors": table, "tests": tests, "p": max(v["p"] for v in tests.values()), "conditions without forecasts": [k for k in CONDITIONS if k not in at], "conditions with fewer years": [k for k in CONDITIONS if k in short],
            "difference of each method with PTAH": described}


def names(panel, forecast, mask, least=1., horizon=1):
    """E2: share of dominant margins named, against each reference.

    Four quarters ahead, the same quarter of the last year is the origin itself: it has no margin to name and is left out."""
    n, shape = len(panel.quarters), panel.rates.shape[1:]
    e, p, j = panel.rates[E], panel.rates[P], horizon - 1
    rivals = [k for k in S.REFERENCES if not (horizon == 4 and k == "same quarter, last year")]
    hits = {k: np.full(shape, np.nan) for k in ("forecaster", *rivals)}
    for o in np.flatnonzero(~np.isnan(forecast[U, :, 0, j])):
        if o + horizon >= n:
            continue
        ref = {k: S.references(x, panel.quarters, o, horizon) for k, x in (("e", e), ("p", p))}
        guess = {"forecaster": (forecast[E, o, :, j], forecast[P, o, :, j]), **{k: (ref["e"][k], ref["p"][k]) for k in rivals}}
        for k, (a, b) in guess.items():
            hits[k][o + horizon] = S.named(e[o], p[o], e[o + horizon], p[o + horizon], a, b, least)
    share = {k: float(np.nanmean(v[mask])) for k, v in hits.items()}
    tests = {k: test(hits["forecaster"] - hits[k], panel.quarters, mask, 0., "greater") for k in rivals}
    return {"cases": int((~np.isnan(hits["forecaster"][mask])).sum()), "share": share, "tests": tests, "p": max(v["p"] for v in tests.values())}


def moved(panel, origin, past):
    """Observed margins [city, margin] one quarter after the origin, minus their mean in the past origins."""
    e, p = panel.rates[E], panel.rates[P]
    m = lambda o: np.stack(margins(e[o], p[o], e[o + 1], p[o + 1]), -1)
    return m(origin) - np.mean([m(r) for r in past], 0)


def divided(panel, stored, mask, which=0):
    """E3: agreement of the reasons with the observed margins. `which` is 0 for all the networks and k for repetition k."""
    out = {k: np.full((len(panel.quarters), len(panel.cities), 2), np.nan) for k in ("divided", *RIVALS)}
    leads, wholes, total, gap = [], [], 0, 0.
    for o in range(len(panel.quarters) - 1):
        if not mask[o + 1] or f"{o} phi" not in stored:
            continue
        get = lambda k: stored[f"{o} {k}"][which]
        phi = get("phi")
        a = S.agreement(phi, get("confirmed"), get("confirmed_whole"), moved(panel, o, R.past_origins(panel, o)), get("value") - get("base"))
        for k in out:
            out[k][o + 1] = a[k]
        keep = ~np.isnan(a["divided"])
        leads += [a["lead"][keep]]
        wholes += [a["lead whole"][keep.any(1)]]
        total, gap = total + keep.size, max(gap, float(np.abs(get("base") + phi.sum(1) - get("value")).max()))
    # Both margins of a city enter the mean of its quarter as cases of their own, as in Eq. (12).
    cases, blocks = lambda k: (out["divided"] - out[k]).reshape(len(panel.quarters), -1), list(R.BLOCKS)
    tests = {k: test(cases(k), panel.quarters, mask, 0., "greater") for k in RIVALS}
    lead, whole = np.concatenate(leads), np.concatenate(wholes)
    n = (~np.isnan(out["divided"])).sum()
    return {"cases": int(n), "share confirmed": float(n / total), "agreement": {k: float(np.nanmean(v)) for k, v in out.items()}, "tests": tests, "p": max(tests[k]["p"] for k in VERDICT_H5),
            "leading block": {blocks[j]: float((lead == j).mean()) for j in range(R.SURVEY, R.J)}, "leading block, undivided": {blocks[j]: float((whole == j).mean()) for j in range(R.SURVEY, R.J)},
            "largest residual of the sums": gap, "quarters without past origins": [panel.label(o + 1) for o in range(len(panel.quarters) - 1) if mask[o + 1] and f"{o} change" in stored and f"{o} phi" not in stored]}


def checks(panel, stored, mask):
    """E3: reliance and stability of the explanation, by margin. Empty for reasons stored before protocol v05."""
    at = [o for o in range(len(panel.quarters) - 1) if mask[o + 1] and f"{o} set_values" in stored]
    if not at:
        return {}
    by_margin = lambda x: dict(zip(("employment", "participation"), np.asarray(x, float).tolist()))
    values, phi = [stored[f"{o} set_values"].astype(float) for o in at], [stored[f"{o} phi"] for o in at]
    out = {"cases": sum(len(v) for v in values)}
    for name, first in (("every block", 0), ("blocks that may lead a reason", R.SURVEY)):
        for k in (1, 2):
            top, other = (np.concatenate(x) for x in zip(*(C.deletion(v, k, first) for v in values)))
            out[f"deletion ratio, {name}, {k}"] = by_margin(top.mean(0) / other.mean(0))
    out["same leading block with one past origin"] = by_margin(np.concatenate([C.same_leader(v).mean(1) for v in values]).mean(0))
    if len(phi[0]) > 2:  # index 0 holds all the networks
        out["cosine between repetitions"] = by_margin(np.concatenate([C.cosine(p[1:]) for p in phi]).mean(0))
    return out


def by_city(panel, forecasts, mask, horizon=1):
    """E1: error of unemployment of each city, in points and in thousands of persons of its labor force."""
    out = {c: {} for c in panel.cities}
    for name, f in forecasts.items():
        e = pick(absolute_errors(panel, f), horizon)[U][mask]
        for c, row in zip(panel.cities, e.T):
            out[c][name] = {"points": float(np.nanmean(row))}
        if panel.labor_force is not None:
            for c, row in zip(panel.cities, (e / 100 * panel.labor_force[mask]).T):
                out[c][name]["persons, thousands"] = float(np.nanmean(row))
    return out


def verdicts(r):
    """Verdict of H1, how H2, H3 and H5 are read after it, and the correction of Holm over the hypotheses that keep a verdict.

    The check with the 55 quarters, which can also lower a verdict to partially supported, is read beside this one."""
    h1 = r["E1"]
    against = any(v["other bound"] > v["limit"] for v in h1["tests"].values())
    p = {"H1": h1["p"]} | ({} if against else {h: r[e]["p"] for h, e in (("H2", "E2"), ("H5", "E3")) if e in r})
    fixed = dict(zip(p, T.holm(list(p.values())).tolist()))
    name = "not supported" if against else "supported" if fixed["H1"] <= .05 else "partially supported" if p["H1"] <= .05 else "inconclusive"
    reading = {"not supported": "described, without a verdict", "inconclusive": "conditional on accepting the cost"}.get(name, "as written")
    return {"H1": name, "reading of H2, H3 and H5": reading, "Holm": {k: round(v, 12) for k, v in fixed.items()}}


def smallest_cost(sd, years=12, share=.8, draws=2000, seed=1701):
    """Cost that a true zero would show in `share` of the samples, for years with this spread: H1 cannot show less."""
    return float(sd * spread_of_bound(years, share, draws, seed))


@lru_cache
def spread_of_bound(years, share, draws, seed):
    z = np.random.default_rng(seed).normal(size=(draws, years))
    return np.quantile([T.bound(d, "less") for d in z], share)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("panel")
    a.add_argument("folder", type=Path)
    a.add_argument("--first-year", type=int, default=2013)
    a.add_argument("--last-quarter")
    a.add_argument("--workers", type=int, default=8)
    o = a.parse_args()
    panel = read(o.panel)
    if o.last_quarter:
        panel = until(panel, o.last_quarter)
    got = np.load(o.folder / "forecasts.npz")
    base = {k: statistical.forecast(panel, k, o.first_year, workers=o.workers) for k in statistical.MODELS}
    base["linear panel"] = linear_panel.forecast(panel, o.first_year)
    forecasts = versions(panel, got["changes"]) | base
    if not np.isnan(got["by_city"]).all():
        forecasts["city by city"] = coherent(panel, got["by_city"].mean(1).mean(0))
    if (o.folder / "without_sign.npz").exists():  # the same forecaster with the sign of growth left free
        forecasts["without the sign of growth"] = versions(panel, np.load(o.folder / "without_sign.npz")["changes"])["reference"]
    in_time = panel.quarters >= o.first_year * 4
    extra = {k: dict(np.load(o.folder / f"{k}.npz")) for k in ("methods", "fewer", "tabicl", "chronos", "tabpfn-ts", "sources", "reasons") if (o.folder / f"{k}.npz").exists()}
    if "methods" in extra:
        forecasts |= others(panel, extra["methods"]["names"].tolist(), extra["methods"]["changes"])
    before = {}
    if "fewer" in extra:
        old = extra["fewer"]
        before = others(panel, [*old["names"].tolist(), "SARIMA"], np.concatenate([old["changes"], extra["methods"]["changes"][[extra["methods"]["names"].tolist().index("SARIMA")]]]))
        before = {k: v for k, v in before.items() if k != "SARIMA"} | {"linear panel": linear_panel.forecast(only(panel, SOURCES["inputs of version 03"]), o.first_year)}
    for k in ("tabicl", "chronos"):
        if k in extra:
            forecasts |= others(panel, extra[k]["names"].tolist(), extra[k]["changes"])
            before |= others(panel, extra[k]["names"].tolist(), extra[k]["fewer"])
    if "tabpfn-ts" in extra:  # reads only the series, so it has no version without the added inputs
        forecasts |= others(panel, extra["tabpfn-ts"]["names"].tolist(), extra["tabpfn-ts"]["changes"])
    main_ = scored(panel) if scored(panel).any() else in_time
    masks = {"main": main_, "with 2020 and 2021": in_time, "2013 to 2019": main_ & (panel.quarters < 2020 * 4), "2022 to 2026": main_ & (panel.quarters >= 2022 * 4)}
    reasons = extra.get("reasons")
    out = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        r = out[name] = {"quarters": int(mask.sum()), "E1": accuracy(panel, forecasts, mask), "E2": names(panel, forecasts["reference"], mask), "E2, at least 2 points": names(panel, forecasts["reference"], mask, 2.)}
        if np.isfinite(absolute_errors(panel, forecasts["reference"])[U, mask][..., 3]).any():
            r |= {"E1, 4 quarters": accuracy(panel, forecasts, mask, 4), "E1, path": accuracy(panel, forecasts, mask, PATH), "E2, 4 quarters": names(panel, forecasts["reference"], mask, horizon=4)}
        if before:
            # With the added series against without them: the mean is the error without them minus the error with them.
            r["E1, without the added series"] = {k: {"unemployment": accuracy(panel, {"reference": forecasts[k], "free": forecasts[k], k: v}, mask)["errors"][k]["unemployment"],
                                                     **T.interval(T.yearly(pick(absolute_errors(panel, v)[U] - absolute_errors(panel, forecasts[k])[U], 1), panel.quarters, mask))} for k, v in before.items()}
        late = mask & (panel.quarters >= AFTER_WEIGHTS)
        if name == "main" and "chronos" in extra and late.any():
            r["E1, after the weights of Chronos-2"] = {"quarters": int(late.sum()), "errors": {k: float(np.nanmean(pick(absolute_errors(panel, v)[U], 1)[late])) for k, v in forecasts.items()}}
        if name == "main":
            r["E1, by city"] = by_city(panel, {k: v for k, v in forecasts.items() if k in ("reference", *CONDITIONS)}, mask)
        if "sources" in extra:
            kinds = {k: coherent(panel, v.mean(1).mean(0)) for k, v in zip(extra["sources"]["names"].tolist(), extra["sources"]["changes"])}
            got_ = accuracy(panel, {"reference": forecasts["reference"], "free": forecasts["free"]} | kinds, mask)
            r["E1, kinds of source"] = {k: got_["errors"][k] | got_["difference of each method with PTAH"][k] for k in kinds}
        for v in r["E1"]["tests"].values():
            v["smallest cost that could be shown"] = smallest_cost(v["sd of years"])
        if reasons:
            r["E3"] = divided(panel, reasons, mask)
            r["E3, checks of the explanation"] = checks(panel, reasons, mask)
            r["verdicts"] = verdicts(r)
    repetitions = got["changes"].shape[1]
    out["repetitions"] = [{"E1": accuracy(panel, versions(panel, got["changes"][:, k:k + 1]), masks["main"])["errors"]["reference"], **({"E3": divided(panel, reasons, masks["main"], k + 1)["agreement"]} if reasons else {})}
                          for k in range(repetitions if repetitions > 1 else 0)]
    (o.folder / "scores.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["main"], indent=1))


if __name__ == "__main__":
    main()
