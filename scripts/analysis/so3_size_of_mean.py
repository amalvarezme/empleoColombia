"""How much of a forecast change no input receives: size of the mean of the past origins against the sum of the seven parts,
by margin, and the error of the forecasts of the separate training whose changes are divided.

Usage: PYTHONPATH=src python scripts/analysis/so3_size_of_mean.py"""
import json
import numpy as np
from City_Margins_Benchmark import score as Q

W = "City-Margins/Results/real-2026-r3/"
p, Z = Q.read("datasets/so3-city-panel/panel-2007-2026.csv"), np.load(W + "reasons.npz")
main, u = Q.scored(p), p.rates[0]
rows = {"main span": [], "with 2020 and 2021": []}
for o in sorted(int(k.split()[0]) for k in Z.files if k.endswith(" phi")):
    value, base, phi = (Z[f"{o} {k}"][0] for k in ("value", "base", "phi"))
    assert np.abs(phi.sum(1) + base - value).max() < 1e-8
    seen = u[o + 1] - u[o]
    row = np.abs(value.sum(1) - seen), np.abs(seen), np.abs(base), np.abs(phi.sum(1))
    rows["with 2020 and 2021"].append(row)
    if main[o + 1]:
        rows["main span"].append(row)
out = {}
for name, r in rows.items():
    e, keep, base, parts = (np.stack(k) for k in zip(*r))
    out[name] = {"quarters": len(r), "error of the divided forecasts": round(float(np.nanmean(e)), 3), "error of persistence, check": round(float(np.nanmean(keep)), 3),
                 **{m: {"mean size of the mean of the past origins": round(float(base[..., i].mean()), 3), "mean size of the sum of the seven parts": round(float(parts[..., i].mean()), 3),
                        "cases in which the mean is larger (%)": round(100 * float((base[..., i] > parts[..., i]).mean()), 1)} for i, m in enumerate(("employment margin", "participation margin"))}}
json.dump(out, open(W + "size-of-mean.json", "w"), indent=1)
print(json.dumps(out, indent=1))
