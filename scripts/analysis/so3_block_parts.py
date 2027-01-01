"""Parts of the forecast change by economic block of Table tab:inputs, one quarter ahead: exact sums of the parts by series (nested_reasons.npz).
A description after the results, without a verdict. Usage: PYTHONPATH=<signed>/src python so3_block_parts.py PANEL RESULTS OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
from City_Margins_Benchmark import score as Q

panel, res = Q.read(sys.argv[1]), Path(sys.argv[2])
z, w, mask = np.load(res / "nested_reasons.npz"), np.load(res / "reasons.npz"), Q.scored(panel)
series = [str(s) for s in z["series"]]
BLOCK = {"State of the labor market": ("employment history", "participation history"),
         "Demand and prices": ("activity_growth", "department_growth", "expected_growth", "relative_inflation", "permits_growth"),
         "Economic policy": ("policy_rate", "income_tax_growth", "vat_growth"), "Structure and institutions": ("informality", "relative_minimum_wage")}
BLOCK["Education"] = tuple(s for s in series if not any(s in v for v in BLOCK.values()))
names = list(BLOCK); owner = np.array([next(i for i, v in enumerate(BLOCK.values()) if s in v) for s in series])
assert len(BLOCK["Education"]) == 13 and len(series) == 25, series
rows = [int(k.split()[0]) for k in z.files if k.endswith(" phi")]; rows = [o for o in rows if mask[o + 1]]
phi, psi = np.concatenate([z[f"{o} phi"] for o in rows], 1), np.concatenate([z[f"{o} psi"] for o in rows], 1)  # [mean, trees, attention; case; series; margin], [trees, attention; ...]
att = np.concatenate([w[f"{o} attention"].reshape(2, 23, 25) for o in rows], 1)  # rows of the network: the two other rates, then the inputs in their order
total = lambda x: np.stack([x[:, :, owner == i].sum(2) for i in range(5)], 2)
p, q = total(phi), total(psi)
share = np.stack([att[:, :, owner == i].sum(2) for i in range(5)], 2).mean((0, 1))
four = np.abs(np.sign(np.concatenate([p[1:], q])).sum(0)) == 4
out = {"cases": int(p.shape[1]), "quarters": len(rows), "largest gap with the parts by group": float(np.abs(phi[0].sum(1) - np.concatenate([w[f"{o} phi"][0] for o in rows]).sum(1)).max()), "blocks": {}}
lead = np.abs(p[0][:, 1:]).argmax(1) + 1
for i, n in enumerate(names):
    out["blocks"][n] = {"series": int((owner == i).sum()), "mean size, points": np.abs(p[0][:, i]).mean(0).round(3).tolist(), "share of the size (%)": (100 * np.abs(p[0][:, i]).mean(0) / np.abs(p[0]).mean(0).sum(0)).round(1).tolist(),
                        "four signs equal (%)": (100 * four[:, i].mean(0)).round(1).tolist(), "leads among the four outside (%)": None if i == 0 else (100 * (lead == i).mean(0)).round(1).tolist(),
                        "attention (%)": round(100 * float(share[i]), 1), "even attention (%)": round(100 * float((owner == i).mean()), 1),
                        "opposite signs of the margins (%)": round(100 * float((np.sign(p[0][:, i, 0]) != np.sign(p[0][:, i, 1])).mean()), 1)}
Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["blocks"], indent=None)); print({k: v for k, v in out.items() if k != "blocks"})
