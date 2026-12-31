"""How often a forecast gives the direction of unemployment right. Asked by the final judge in round 9, who had already read some of these shares. After the results, no verdict.

Rules fixed before this script was run: a case is right when the forecast and the observed change have the same sign; cases without an observed change are left out. 47 quarters, one and four quarters ahead.
References with a direction: the statistical references of the article (persistence has none, nor the seasonal naive forecast four quarters ahead), the change of the same quarter one year before and the mean of the past changes of that quarter.
Test by year with the exchange of signs, one-sided, and Holm over these references. The other methods are described without a test. Also with observed changes of one point or more.
The dominant margin is also read for the free version corrected afterwards, which is exact too, and the 90% interval is read for how often it leaves out no change.
Run: PYTHONPATH=src python scripts/analysis/so3_round9_direction.py"""
import json, warnings
from pathlib import Path
import numpy as np
from City_Margins import scores as S
from City_Margins_Benchmark import inference as T
from City_Margins_Benchmark import score as B
from City_Margins_Benchmark.score import linear_panel, statistical
from so3_baselines.panel import read, scored
warnings.simplefilter("ignore")
R = Path(__file__).resolve().parents[2]; RES = R / "City-Margins/Results/real-2026-r2"
panel = read(R / "datasets/so3-city-panel/panel-2007-2026.csv"); mask = scored(panel); Q = panel.quarters; n, m = len(Q), len(panel.cities)
U, E, P = B.U, B.E, B.P; e, p, u = panel.rates[E], panel.rates[P], panel.rates[U]
V = B.versions(panel, np.load(RES / "forecasts.npz")["changes"])
base = {k: statistical.forecast(panel, k, 2013, workers=8) for k in statistical.MODELS if k != "persistence"} | {"linear panel": linear_panel.forecast(panel, 2013)}
other = {}
for f in ("methods", "tabicl", "chronos", "tabpfn-ts"):
    z = np.load(RES / f"{f}.npz", allow_pickle=True); other |= B.others(panel, z["names"].tolist(), z["changes"])
seen = [o for o in range(n) if not np.isnan(V["reference"][U, o, 0, 0])]
def rule(kind, h):
    d = np.full((n, m), np.nan)
    for o in seen:
        past = [t for t in range(o, h - 1, -1) if (o + h - t) % 4 == 0]
        c = np.array([u[t] - u[t - h] for t in past]); d[o] = c[0] if kind == "last" else c.mean(0)
    return d
def right(change, h, least):  # by target quarter
    out = np.full((n, m), np.nan)
    for o in seen:
        if o + h < n:
            real = u[o + h] - u[o]; out[o + h] = np.where((np.abs(real) >= least) & (real != 0), np.sign(change[o]) == np.sign(real), np.nan)
    return np.where(np.isnan(np.vstack([np.full((h, m), np.nan), change[:n - h]])), np.nan, out)
def read_(h, least):
    F = {k: v[U, ..., h - 1] - u for k, v in ({"PTAH": V["reference"], "free, corrected": V["free, corrected"]} | base | other).items()}
    ref = {k: F[k] for k in B.CONDITIONS if k != "persistence" and not (k == "seasonal naive" and h == 4)} | {"same quarter, one year before": rule("last", h), "mean of that quarter": rule("mean", h)}
    F = {k: v for k, v in F.items() if k != "persistence" and not (k == "seasonal naive" and h == 4)}
    hit = {k: right(c, h, least) for k, c in (F | ref).items()}; share = {k: round(100 * float(np.nanmean(v[mask])), 1) for k, v in hit.items()}
    t = {k: B.test(hit["PTAH"] - hit[k], Q, mask, 0., "greater") for k in ref}; q = T.holm([t[k]["p"] for k in t])
    return {"cases": int((~np.isnan(hit["PTAH"][mask])).sum()), "right, %": share, "PTAH minus reference by year": {k: {"points": round(100 * t[k]["mean"], 1), "low": round(100 * t[k]["bound"], 1), "p": t[k]["p"], "p, Holm": float(b)} for k, b in zip(t, q)}}
out = {"status": "exploration after the results, no verdict", "one quarter ahead": read_(1, 0.), "one quarter ahead, one point or more": read_(1, 1.), "four quarters ahead": read_(4, 0.)}
named = {k: np.full((n, m), np.nan) for k in ("reference", "free, corrected")}
for o in seen:
    if o + 1 < n:
        for k in named: named[k][o + 1] = S.named(e[o], p[o], e[o + 1], p[o + 1], V[k][E, o, :, 0], V[k][P, o, :, 0])
out["dominant margin named, %"] = {k: round(100 * float(np.nanmean(v[mask])), 1) for k, v in named.items()} | {"p, coherent above corrected": B.test(named["reference"] - named["free, corrected"], Q, mask, 0., "greater")["p"]}
same = named["reference"] * right(V["reference"][U, ..., 0] - u, 1, 0.); out["direction and dominant margin both right, % of the cases of H2"] = round(100 * float(np.nanmean(same[mask])), 1)
c4 = V["reference"][U, ..., 3] - u; r4 = right(c4, 4, 0.); every = Q >= 2013 * 4; origin = np.isin(np.arange(n), [o + 4 for o in range(n - 4) if mask[o] or o + 1 < n and mask[o + 1]])
out["check, four quarters ahead, %"] = {"with 2020 and 2021": round(100 * float(np.nanmean(r4[every])), 1), "2020 and 2021 only": round(100 * float(np.nanmean(r4[every & ~mask])), 1), "origins whose next quarter is scored": round(100 * float(np.nanmean(r4[origin])), 1)}
(RES / "restored/round9-direction.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
