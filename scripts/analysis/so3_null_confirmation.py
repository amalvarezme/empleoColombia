"""Leading reasons confirmed in the synthetic panel without signal, with and without the sign of growth, and in the cities. Case confirmed as in H5: four equal signs in the leading divided part and in the leading undivided group.
Writes restored/null-confirmation.json of real-2026-r3. Exploration, no verdict. .micromamba/envs/papersmith/bin/python scripts/analysis/so3_null_confirmation.py"""
import json
from pathlib import Path
import numpy as np
B = Path(__file__).resolve().parents[2] / "City-Margins/Results"
NAMES = ("permits", "demand, prices and money", "taxes", "graduates")
out = {}
for label, folder in (("without signal, FORCE-Col", "synthetic-v04-r3/none"), ("without signal, PTAH", "synthetic-v04/none"), ("cities, FORCE-Col", "real-2026-r3")):
    z = np.load(B / folder / "reasons.npz"); rows = []
    for o in sorted(int(k.split()[0]) for k in z.files if k.endswith(" phi")):
        if (o + 1) // 4 + 2007 in (2020, 2021) or not 24 <= o + 1 <= 78: continue
        phi, c, cw = (z[f"{o} {k}"][0] for k in ("phi", "confirmed", "confirmed_whole")); n = np.arange(len(phi))
        lead, other = np.abs(phi[:, 3:]).argmax(1) + 3, np.abs(phi.sum(-1)[:, 3:]).argmax(1) + 3
        rows.append((lead, np.stack([c[n, lead[:, q], q] for q in (0, 1)], -1) & cw[n, other][:, None]))
    L, K = (np.stack(x) for x in zip(*rows))
    out[label] = {"quarters": len(rows)} | {m: {"confirmed (%)": round(100 * float(K[..., q].mean()), 1),
        "by leading group": {g: {"leads (%)": round(100 * float((L[..., q] == i + 3).mean()), 1), "confirmed (%)": round(100 * float(K[..., q][L[..., q] == i + 3].mean()), 1)} for i, g in enumerate(NAMES)}} for q, m in enumerate(("employment", "participation"))}
(B / "real-2026-r3/restored/null-confirmation.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
