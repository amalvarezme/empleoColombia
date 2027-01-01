"""Stricter confirmation, asked by the final judge in round 7 (question 2). Exploration after the results, no verdict.

Rule fixed before its result was read: a reason counts when its four signs are equal and its size is above the 95th percentile of the sizes
of the parts of the same group and margin in the synthetic panel without signal, over the 47 quarters. The rest is the test of H5 as planned.
Run: PYTHONPATH=src python scripts/analysis/so3_strict_confirmation.py <panel without signal.csv>"""
import json
import sys
from pathlib import Path

import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import score as B
from so3_baselines.panel import read, scored

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "City-Margins/Results"
KEYS = ("divided", "undivided", "one reason, opposite sign", "forecast margin")


def collect(path, folder):
    panel = read(path); mask, z = scored(panel), np.load(RES / folder / "reasons.npz"); rows = []
    for o in range(len(panel.quarters) - 1):
        if mask[o + 1] and f"{o} phi" in z.files:
            g = lambda k: z[f"{o} {k}"][0]
            rows.append((o + 1, g("phi"), g("confirmed"), g("confirmed_whole"), B.moved(panel, o, R.past_origins(panel, o)), g("value") - g("base")))
    return panel, mask, rows


def reading(data, limit, first):
    panel, mask, rows = data
    out = {k: np.full((len(panel.quarters), len(panel.cities), 2), np.nan) for k in KEYS}; total = strict = 0
    for t, phi, c, cw, moved, forecast in rows:
        n, right = np.arange(len(phi)), np.sign(moved)
        lead, other = np.abs(phi[:, first:]).argmax(1) + first, np.abs(phi.sum(-1)[:, first:]).argmax(1) + first
        own = np.stack([phi[n, lead[:, q], q] for q in range(2)], -1)
        four = np.stack([c[n, lead[:, q], q] for q in range(2)], -1); big = np.abs(own) > np.stack([limit[lead[:, q], q] for q in range(2)], -1)
        total += four.size; strict += int((four & big & cw[n, other][:, None]).sum())  # the base of the article: the undivided reason confirmed as well
        keep = four & big & cw[n, other][:, None]
        score = lambda s: np.where(keep, (np.sign(s) == right).astype(float), np.nan)
        for k, s in zip(KEYS, (own, np.repeat(phi.sum(-1)[n, other][:, None], 2, 1), np.stack([own[:, 0], -own[:, 0]], -1), forecast)):
            out[k][t] = np.where(keep[:, :1], score(s), np.nan) if k == KEYS[2] else score(s)
    r = {"leading reasons": total, "confirmed by the strict rule": strict / total, "cases": int((~np.isnan(out["divided"])).sum()), "share": {k: float(np.nanmean(v)) for k, v in out.items()}}
    for k in KEYS[1:]:
        t = B.test((out["divided"] - out[k]).reshape(len(panel.quarters), -1), panel.quarters, mask, 0., "greater")
        r[f"against {k}"] = {"mean": t["mean"], "low": t["bound"], "p": t["p"]}
    return r


real, none = collect(ROOT / "datasets/so3-city-panel/panel-2007-2026.csv", "real-2026-r3"), collect(sys.argv[1], "synthetic-v04-r3/none")
limit = np.quantile(np.abs(np.concatenate([r[1] for r in none[2]])), .95, axis=0)
res = {f"{who}, {name}": reading(d, limit, first) for who, d in (("cities", real), ("without signal", none)) for name, first in (("four groups as planned", R.SURVEY), ("any group", 0))}
(RES / "real-2026-r3/restored/strict-confirmation.json").write_text(json.dumps({"status": "exploration after the results, no verdict", "limits by group and margin": limit.tolist(), "readings": res}, indent=1))
# Check of scale: the two panels may differ in how much their margins move, so the limit is also scaled by the spread of the observed movements.
spread = [np.concatenate([r[4] for r in d[2]]).std(0) for d in (real, none)]; scaled = limit * spread[0] / spread[1]
for name, first in (("four groups as planned", R.SURVEY), ("any group", 0)): res[f"cities, {name}, limit scaled by spread"] = reading(real, scaled, first)
out = json.loads((RES / "real-2026-r3/restored/strict-confirmation.json").read_text()); out["spread of the observed movement, cities and without signal"] = [s.tolist() for s in spread]
def by_margin(rows, first):
    c = np.stack([np.take_along_axis(r[2] & (np.abs(r[1]) > limit), np.abs(r[1][:, first:]).argmax(1)[:, None] + first, 1)[:, 0] for r in rows]); return c.mean((0, 1)).tolist()
def by_year(d):
    y = {}
    for r in d[2]:
        c = np.take_along_axis(r[2] & (np.abs(r[1]) > limit), np.abs(r[1][:, R.SURVEY:]).argmax(1)[:, None] + R.SURVEY, 1); y.setdefault(str(d[0].quarters[r[0]])[:4], []).append(c.mean())
    return {k: round(float(np.mean(v)), 3) for k, v in y.items()}
out["confirmed by margin, four groups"] = {"cities": by_margin(real[2], R.SURVEY), "without signal": by_margin(none[2], R.SURVEY)}; out["confirmed by margin, any group"] = {"cities": by_margin(real[2], 0), "without signal": by_margin(none[2], 0)}
out["confirmed by year, four groups"] = {"cities": by_year(real), "without signal": by_year(none)}; out["readings"] = res
(RES / "real-2026-r3/restored/strict-confirmation.json").write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k.startswith(("spread", "confirmed"))})
print(limit.round(3).tolist())
for k, v in res.items():
    print(f"{k:42s} strict={100 * v['confirmed by the strict rule']:.1f}% n={v['cases']}", {a: round(100 * b, 1) for a, b in v["share"].items()}, [(round(100 * v['against ' + a]['mean'], 1), round(100 * v['against ' + a]['low'], 1), round(v['against ' + a]['p'], 3)) for a in KEYS[1:]])
