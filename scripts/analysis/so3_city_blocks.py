"""Hybrid relevance, phases with energy and graph signs by city and economic block, one quarter ahead. A description after the results, without a verdict.
Nothing is fitted: everything comes from the stored parts by series, sets and rates.
Usage: PYTHONPATH=<signed>/src python so3_city_blocks.py PANEL RESULTS OUT.npz OUT.json"""
import json, sys
from pathlib import Path
import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import score as Q, readings as G
panel, res = Q.read(sys.argv[1]), Path(sys.argv[2])
z, w, mask = np.load(res / "nested_reasons.npz"), np.load(res / "reasons.npz"), Q.scored(panel)
series = [str(s) for s in z["series"]]
BLOCK = {"State: employment history": ("employment history",), "State: participation history": ("participation history",),
         "Demand and prices": ("activity_growth", "department_growth", "expected_growth", "relative_inflation", "permits_growth"),
         "Economic policy": ("policy_rate", "income_tax_growth", "vat_growth"), "Structure and institutions": ("informality", "relative_minimum_wage")}
BLOCK["Education"] = tuple(s for s in series if not any(s in v for v in BLOCK.values()))
own = np.array([next(i for i, v in enumerate(BLOCK.values()) if s in v) for s in series])
every = sorted(int(k.split()[0]) for k in z.files if k.endswith(" phi")); rows = [o for o in every if mask[o + 1]]
by = lambda x, ax: np.stack([x.take(np.flatnonzero(own == i), ax).sum(ax) for i in range(6)], ax)
phi, psi = (by(np.stack([z[f"{o} {k}"] for o in rows]), 3) for k in ("phi", "psi"))  # origin, member, city, block, margin
four = np.abs(np.sign(np.concatenate([phi[:, 1:], psi], 1)).sum(1)) == 4
shap, grad = np.abs(phi[:, 0]).mean(0), np.abs(psi.mean(1)).mean(0)  # city, block, margin
share = lambda x: 100 * x / x.sum(1, keepdims=True)
# energy: the stored function by group, and the same parts by series turned from margins into rates
got = G.energy(panel, w); keep = [i for i, t in enumerate(got["origins"]) if t in every]; at = [got["origins"][i] for i in keep]
for k in ("parts", "phase", "change of energy", "base"): got[k] = got[k][keep]
s = np.stack([panel.rates[G.E], panel.rates[G.P]], -1); base = G.usual(s, panel.quarters, 5); d = s - base; scale = G.scales(d, 4); E = []
for t in at:
    du, dp = np.asarray(w[f"{t} change"], float).mean(1); u1, p1 = panel.rates[G.U, t] + du, panel.rates[G.P, t] + dp
    exact = np.stack([G.employment(u1, p1), p1], -1); mid = (d[t] / scale[t] + (exact - base[t + 1]) / scale[t]) / 2
    kappa = np.stack([-50 * (1 / s[t, :, 1] + 1 / p1), 50 * (s[t, :, 0] + exact[:, 0]) / (s[t, :, 1] * p1)], -1)
    E.append(np.einsum("cr,csr->cs", mid / scale[t], z[f"{t} phi"][0] / kappa[:, None]))
E = np.stack(E); names = list(R.BLOCKS); group = np.array([names.index(str(g)) for g in z["group"]])
back = np.stack([E[..., group == g].sum(-1) for g in range(7)], -1); gap = back - got["parts"]
print("energy by series against the stored one by group: mean |gap|", np.abs(gap).mean().round(4), "mean |part|", np.abs(got["parts"]).mean().round(4), "corr", np.corrcoef(back.ravel(), got["parts"].ravel())[0, 1].round(5))
# the group parts stay exact; the policy rate, the only series outside the block of its group, keeps its part by series
g = {n: got["parts"][..., i] for i, n in enumerate(names)}; rate = E[..., series.index("policy_rate")]
energy = np.stack([g["employment history"], g["participation history"], g["permits"] + g["demand, prices and money"] - rate, g["taxes"] + rate, g["local structure"], g["graduates"]], -1)
f = np.full(d.shape[:2], -1); ok = ~np.isnan(d[..., 0]); f[ok] = G.phase(d[ok][:, 0], d[ok][:, 1]); x = d / scale; H = (x ** 2).sum(-1) / 2
np.savez(sys.argv[3], blocks=list(BLOCK), cities=list(panel.cities), regions=list(getattr(panel, "regions", [])), labels=[panel.label(i) for i in range(len(panel.quarters))], shap=shap, grad=grad, four=four.mean(0), phase=f, H=H, energy=energy, energy_rest=got["base"] if "base" in got else 0, energy_phase=got["phase"], energy_at=at, parts=np.stack([by(z[f"{o} phi"][0], 1) for o in every]), parts_at=every)
m = lambda v: np.round(v, 1).tolist()
out = {"cases": len(rows) * 23, "blocks": list(BLOCK), "shapley share, mean of cities (employment, participation)": m(share(shap).mean(0)), "gradients share": m(share(grad).mean(0)), "four signs": m(100 * four.mean((0, 1))),
       "correlation of both shares over cities and blocks": [round(float(np.corrcoef(share(shap)[..., q].ravel(), share(grad)[..., q].ravel())[0, 1]), 3) for q in (0, 1)], "largest block outside the state, cities": {}, "energy from contraction with exit, mean by block": np.round(energy[got["phase"] == 3].mean(0), 3).tolist()}
for q, n in enumerate(("employment", "participation")):
    for a, v in (("shapley", shap), ("gradients", grad)):
        top = v[:, 2:, q].argmax(1); out["largest block outside the state, cities"][f"{n}, {a}"] = {list(BLOCK)[2 + i]: int((top == i).sum()) for i in range(4)}
Path(sys.argv[4]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print("range of shares outside the state", m(share(shap)[:, 2:].min(0)), m(share(shap)[:, 2:].max(0)))
