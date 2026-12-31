"""Second readings of E1 and E3: SENA graduates added, reasons of the PSANH network, and reasons trained on the card of Kaggle.

Run from the workspace: PYTHONPATH=src python scripts/analysis/so3_second_scores.py OUT.json"""
import json, sys
from pathlib import Path
import numpy as np
from City_Margins_Benchmark import score as Q
from City_Margins_Benchmark.score import R, S, T, U, E, P
W = Path(__file__).resolve().parents[2]
B, D, C = W / "City-Margins/Results", W / "datasets/so3-city-panel", W / "cache"
panel, with_sena = Q.read(D / "panel-2007-2026.csv"), Q.read(D / "panel-2007-2026-sena.csv")
main = Q.scored(panel)
load = lambda f: dict(np.load(f))
ptah, card = load(B / "real-2026-r2/reasons.npz"), load(B / "real-2026/reasons.npz")
net, sena_r = load(B / "real-2026-r2/network_reasons.npz"), load(C / "so3-colab-sena_reasons/sena_reasons.npz")
out = {}

base, extra = np.load(B / "real-2026-r2/forecasts.npz"), np.load(B / "real-2026-r2/sena.npz")
meth = np.load(B / "real-2026-r2/methods.npz")
print({"sena changes": extra["changes"].shape, "sena network": extra["network"].shape, "forecasts": base["changes"].shape, "methods": meth["changes"].shape, "names": meth["names"].tolist()})
err = lambda c: Q.absolute_errors(panel, Q.coherent(panel, c))
a, b = err(base["changes"].mean(1).mean(0)), err(extra["changes"].mean(1).mean(0))
def pair(x, y, mask):  # error with the series minus error without it
    return {**{r: [float(np.nanmean(x[i][mask][..., 0])), float(np.nanmean(y[i][mask][..., 0]))] for i, r in enumerate(Q.RATES)},
            "difference in unemployment": T.interval(T.yearly(y[U][..., 0] - x[U][..., 0], panel.quarters, mask))}
masks = {"main": main, "from 2014": main & (panel.quarters >= 2014 * 4)}
out["PTAH, without and with the graduates of SENA"] = {k: pair(a, b, m) for k, m in masks.items()}
name = [n for n in meth["names"].tolist() if n.startswith("PSANH")]
print("PSANH names", name)
if extra["network"].ndim == 5 and "PSANH network" in name:
    n = err(meth["changes"][meth["names"].tolist().index("PSANH network")].mean(0)); m_ = err(extra["network"].mean(0))
    out["PSANH network, without and with the graduates of SENA"] = {k: pair(n, m_, m) for k, m in masks.items()}

origins = lambda s: {int(k.split()[0]) for k in s if k.endswith(" phi")}
def h5(stored, at, p=panel):
    mask = main & np.isin(np.arange(len(main)), [o + 1 for o in at])
    r = Q.divided(p, {k: v for k, v in stored.items() if int(k.split()[0]) in at}, mask)
    return {k: r[k] for k in ("cases", "share confirmed", "agreement", "leading block")} | {"D1": r["tests"]["undivided"], "D2": r["tests"]["one reason, opposite sign"], "sign of the forecast": r["tests"]["forecast margin"]}
def same(x, y, at):
    lead = lambda s, o: np.abs(s[f"{o} phi"][0][:, R.SURVEY:]).argmax(1)
    at = [o for o in at if main[o + 1]]
    return {"origins": len(at), "largest source the same": float(np.mean([lead(x, o) == lead(y, o) for o in at])), "confirmed mark the same": float(np.mean([x[f"{o} confirmed"][0] == y[f"{o} confirmed"][0] for o in at]))}
last = len(panel.quarters) - 2
for label, other, p in (("card of Kaggle, panel before the correction", card, panel), ("PSANH network, card of Colab", net, panel), ("with the graduates of SENA, card of Colab", sena_r, with_sena)):
    at = {o for o in origins(ptah) & origins(other) if o <= last and main[o + 1]}
    out[label] = {"same cases, PTAH of this computer": h5(ptah, at), "this one": h5(other, at, p), "coincidence with this computer": same(ptah, other, at)}
    print(label, len(at), {k: other[k].shape for k in list(other)[:7]})
    if other is not card:
        t = {o for o in at & origins(card)}
        out[label]["coincidence with the card of Kaggle"] = same(card, other, t)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
