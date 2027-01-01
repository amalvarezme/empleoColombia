"""Exploration after the results: why the leading reason seldom gives the direction of a margin, and other ways to read it.

Not in proposal r11 nor in protocol v09. Reads stored results only and trains nothing. Each reading compares divided reasons with the undivided
one and with one reason of opposite signs, over the 47 quarters, with the yearly test of H5 and no correction for the number of readings.
Run: PYTHONPATH=src python scripts/analysis/so3_reason_alternatives.py"""
import json
import sys
from pathlib import Path

import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import score as B
from so3_baselines.panel import read, scored

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "City-Margins/Results/real-2026-r3"
NULL = len(sys.argv) > 1  # path of the synthetic panel without signal: how much of each reading is mechanical
panel = read(sys.argv[1] if NULL else ROOT / "datasets/so3-city-panel/panel-2007-2026.csv")
mask, z = scored(panel), np.load((OUT.parent / "synthetic-v04-r3/none" if NULL else OUT) / "reasons.npz")
KEYS = ("divided", "undivided", "one reason, opposite sign", "forecast margin")


def collect():
    rows = []
    for o in range(len(panel.quarters) - 1):
        if mask[o + 1] and f"{o} phi" in z.files:
            g = lambda k: z[f"{o} {k}"][0]
            rows.append((o + 1, g("phi"), g("confirmed"), g("confirmed_whole"), B.moved(panel, o, R.past_origins(panel, o)), g("value") - g("base")))
    return rows


ROWS = collect()


def reading(first=R.SURVEY, confirmed=True, part=0., move=0.):
    """`first` is the first group that may lead; `part` and `move` are the least sizes of the part and of the observed movement, in points."""
    out = {k: np.full((len(panel.quarters), len(panel.cities), 2), np.nan) for k in KEYS}
    for t, phi, c, cw, moved, forecast in ROWS:
        n, right = np.arange(len(phi)), np.sign(moved)
        lead, other = np.abs(phi[:, first:]).argmax(1) + first, np.abs(phi.sum(-1)[:, first:]).argmax(1) + first
        own = np.stack([phi[n, lead[:, q], q] for q in range(2)], -1)
        keep = (np.abs(own) >= part) & (np.abs(moved) >= move)
        if confirmed:
            keep &= np.stack([c[n, lead[:, q], q] for q in range(2)], -1) & cw[n, other][:, None]
        score = lambda s: np.where(keep, (np.sign(s) == right).astype(float), np.nan)
        for k, s in zip(KEYS, (own, np.repeat(phi.sum(-1)[n, other][:, None], 2, 1), np.stack([own[:, 0], -own[:, 0]], -1), forecast)):
            out[k][t] = np.where(keep[:, :1] | (not confirmed), score(s), np.nan) if k == KEYS[2] else score(s)
    flat = lambda k: (out["divided"] - out[k]).reshape(len(panel.quarters), -1)
    r = {"cases": int((~np.isnan(out["divided"])).sum()), "share": {k: float(np.nanmean(v)) for k, v in out.items()},
         "share by margin, divided": [float(np.nanmean(out["divided"][..., q])) for q in range(2)]}
    for k in KEYS[1:3]:
        t = B.test(flat(k), panel.quarters, mask, 0., "greater")
        r[f"against {k}"] = {"mean": t["mean"], "low": t["bound"], "p": t["p"]}
    return r


P = np.concatenate([np.abs(np.take_along_axis(r[1][:, R.SURVEY:], np.abs(r[1][:, R.SURVEY:]).argmax(1)[:, None], 1)).ravel() for r in ROWS])
Q = {k: float(np.quantile(P, k)) for k in (.5, .75, .9)}
res = {"H5 as planned": reading(), "any group may lead": reading(0), "any group, movement of 1 point or more": reading(0, move=1.),
       "outside groups, movement of 1 point or more": reading(move=1.), **{f"outside groups, part above its {int(100 * k)}th percentile": reading(part=v) for k, v in Q.items()}}
phi, moved, value = (np.concatenate([r[i] for r in ROWS]) for i in (1, 4, 5))
hist, outside = phi[:, :R.HISTORIES].sum(1), phi[:, R.HISTORIES:].sum(1)
sums = {k: {"direction right": [float((np.sign(s[:, q]) == np.sign(moved[:, q])).mean()) for q in range(2)], "correlation": [float(np.corrcoef(s[:, q], moved[:, q])[0, 1]) for q in range(2)],
            "mean size": [float(np.abs(s[:, q]).mean()) for q in range(2)]} for k, s in (("labor histories", hist), ("five other groups", outside), ("all, the forecast", value))}
(OUT / f"restored/reason-alternatives{'-without-signal' * NULL}.json").write_text(json.dumps({"status": "exploration after the results, no verdict", "percentiles of the leading part": Q, "readings": res, "sums": sums, "mean size of the observed movement": np.abs(moved).mean(0).tolist()}, indent=1))
for k, v in res.items():
    print(f"{k:48s} n={v['cases']:5d} " + " ".join(f"{a[:9]}={100 * b:.1f}" for a, b in v["share"].items()), "|", " ".join(f"{100 * v['against ' + a]['mean']:+.1f} (low {100 * v['against ' + a]['low']:+.1f}, p {v['against ' + a]['p']:.3f})" for a in KEYS[1:3]))
print(json.dumps(sums, indent=0).replace("\n", " ")); print(Q, np.abs(moved).mean(0))
