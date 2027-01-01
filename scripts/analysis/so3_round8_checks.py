"""Three explorations asked by the final judge in round 8 (revisions 2, 4 and 8). After the results, no verdict. Everything comes from stored forecasts.

Rules fixed before their results were read:
1. Pairs. Two cities in one quarter whose forecast changes of unemployment differ by 0.2 points or less, over the 47 quarters. Share of pairs whose OBSERVED dominant margins differ,
   among the pairs that the forecast separates (different dominant forecast margins) minus among the others, by year, with the exchange of signs between years. Also with both observed movements of one point or more.
2. Identity. Coherent and free versions of PTAH: share of cases that name another margin, share that names the observed margin (cases of H2) with the test by year, and how far the margins of the free
   version are from adding up to its own forecast change of unemployment.
3. Interval. Forecast plus or minus the 90% quantile, with the finite sample correction, of the past errors of all cities, each divided by the typical size of the quarterly change of its city up to the origin.
   Only errors of targets known at the origin enter; the first two years of errors only calibrate. 2020 and 2021 neither calibrate nor score, and are reported apart with their errors included.
Run: PYTHONPATH=src python scripts/analysis/so3_round8_checks.py"""
import json, warnings
from pathlib import Path
import numpy as np
from City_Margins import scores as S
from City_Margins.margins import dominant, margins
from City_Margins_Benchmark import inference as T
from City_Margins_Benchmark import score as B
from so3_baselines.panel import read, scored
warnings.simplefilter("ignore")
R = Path(__file__).resolve().parents[2]; RES = R / "City-Margins/Results/real-2026-r3"
panel = read(R / "datasets/so3-city-panel/panel-2007-2026.csv"); mask = scored(panel); Q = panel.quarters; n, m = len(Q), len(panel.cities)
V = B.versions(panel, np.load(RES / "forecasts.npz")["changes"]); U, E, P = B.U, B.E, B.P; e, p, u = panel.rates[E], panel.rates[P], panel.rates[U]
out = {"status": "exploration after the results, no verdict"}

# 1. pairs
i, j = np.triu_indices(m, 1)
Z = np.load(RES / "reasons.npz") if (RES / "reasons.npz").exists() else None  # the readings of the separate training wait for it
def pairs(least, reasons=False):  # `reasons`: the separate training of the reasons, whose pairs the article counts
    # The second training was added after the first reading of the results, because the count of the article comes from it.
    d = {k: np.full((n, len(i)), np.nan) for k in ("separated", "not separated")}; both = []; right = []
    for o in range(n - 1):
        if not mask[o + 1] or np.isnan(V["reference"][U, o, 0, 0]): continue
        f = margins(e[o], p[o], V["reference"][E, o, :, 0], V["reference"][P, o, :, 0]); s = margins(e[o], p[o], e[o + 1], p[o + 1])
        f = tuple(Z[f"{o} value"][0].T) if reasons else f
        lf, ls, change = dominant(*f), dominant(*s), f[0] + f[1]; near = np.abs(change[i] - change[j]) <= .2
        near &= (np.abs(s[0]) + np.abs(s[1]) >= least)[i] & (np.abs(s[0]) + np.abs(s[1]) >= least)[j]
        apart, seen = lf[i] != lf[j], (ls[i] != ls[j]).astype(float)
        d["separated"][o + 1, near & apart] = seen[near & apart]; d["not separated"][o + 1, near & ~apart] = seen[near & ~apart]
        k = near & apart; both.append(((lf[i] == ls[i]) & (lf[j] == ls[j]))[k]); right.append(((lf[i] != ls[i]) & (lf[j] != ls[j]))[k])
    y = {k: np.array([np.nanmean(v[(Q // 4 == a) & mask]) for a in np.unique(Q[mask] // 4)]) for k, v in d.items()}
    g = y["separated"] - y["not separated"]
    return {"pairs": {k: int((~np.isnan(v)).sum()) for k, v in d.items()}, "observed margins differ": {k: float(np.nanmean(v)) for k, v in d.items()}, "difference by year": float(g.mean()), "low": float(T.bound(g, "greater")), "p": float(T.p_value(g, 0., "greater")),
            "years": len(g), "both cities right": float(np.concatenate(both).mean()), "both cities wrong": float(np.concatenate(right).mean())}
out["pairs"] = {"all movements": pairs(0.), "both observed movements of one point or more": pairs(1.),
                **({"all movements, training of the reasons": pairs(0., True), "one point or more, training of the reasons": pairs(1., True)} if Z is not None else {})}

# 2. identity against the free version
a, f = V["reference"], V["free"]; other = []; gap = []; wide = []; hit = {k: np.full((n, m), np.nan) for k in ("coherent", "free")}
for o in range(n - 1):
    if not mask[o + 1] or np.isnan(a[U, o, 0, 0]): continue
    ma, mf = (margins(e[o], p[o], v[E, o, :, 0], v[P, o, :, 0]) for v in (a, f))
    other.append(dominant(*ma) != dominant(*mf)); gap.append(np.abs(mf[0] + mf[1] - (f[U, o, :, 0] - u[o]))); wide.append(np.abs(f[U, o, :, 0] - u[o]))
    for k, v in (("coherent", a), ("free", f)): hit[k][o + 1] = S.named(e[o], p[o], e[o + 1], p[o + 1], v[E, o, :, 0], v[P, o, :, 0])
gap = np.concatenate(gap); t = B.test(hit["coherent"] - hit["free"], Q, mask, 0., "greater")
out["identity"] = {"cases": int(np.concatenate(other).size), "another dominant margin": float(np.concatenate(other).mean()), "named": {k: float(np.nanmean(v[mask])) for k, v in hit.items()}, "cases named": int((~np.isnan(hit["free"][mask])).sum()),
                   "coherent minus free by year": t["mean"], "low": t["bound"], "p": t["p"], "gap of the free margins, points": {"mean": float(gap.mean()), "median": float(np.median(gap)), "95th percentile": float(np.quantile(gap, .95)), "largest": float(gap.max())},
                   "mean absolute forecast change of the free version": float(np.concatenate(wide).mean()), "gap above 0.1 points": float((gap > .1).mean())}

# 3. interval
def interval(h, use, level=.9, first=8):
    err = np.full((n, m), np.nan); scale = np.full((n, m), np.nan)  # by target
    for o in range(n - h):
        c = np.abs(np.diff(u[:o + 1], axis=0)); scale[o + h] = c.mean(0); err[o + h] = np.abs(a[U, o, :, h - 1] - u[o + h])
    ratio = np.where(use[:, None], err / scale, np.nan); inside = np.full((n, m), np.nan); half = np.full((n, m), np.nan); clear = np.full((n, m), np.nan); known = ~np.isnan(ratio).all(1)
    for t in np.flatnonzero(known):
        past = [s for s in np.flatnonzero(known) if s <= t - h]
        if len(past) < first: continue
        r = np.sort(ratio[past].ravel()); r = r[~np.isnan(r)]; k = int(np.ceil((len(r) + 1) * level)) - 1
        half[t] = r[min(k, len(r) - 1)] * scale[t]; inside[t] = err[t] <= half[t]; clear[t] = np.abs(a[U, t - h, :, h - 1] - u[t - h]) > half[t]
    y = {int(b): round(float(np.nanmean(inside[Q // 4 == b])), 3) for b in np.unique(Q // 4) if not np.isnan(inside[Q // 4 == b]).all()}
    c = np.nanmean(inside, 0)
    return {"quarters": int((~np.isnan(inside).all(1)).sum()), "cases": int((~np.isnan(inside)).sum()), "coverage": float(np.nanmean(inside)), "mean half width": float(np.nanmean(half)), "leaves out no change": float(np.nanmean(clear)), "by year": y, "by city, lowest": [str(panel.cities[c.argmin()]), float(c.min())], "by city, highest": [str(panel.cities[c.argmax()]), float(c.max())],
            "pandemic": float(np.nanmean(inside[np.isin(Q // 4, (2020, 2021))])) if use[np.isin(Q // 4, (2020, 2021))].any() else None}
in_time = Q >= 2013 * 4
out["interval of 90%"] = {f"{h} quarters ahead": {"without 2020 and 2021": interval(h, mask), "with them": interval(h, in_time)} for h in (1, 2, 3, 4)}
(RES / "restored/round8-checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps(out, indent=1, ensure_ascii=False))
