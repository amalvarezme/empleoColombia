"""Second readings of the reasons beside the constrained forecaster: PTAH without the sign of growth, and the PSANH network. Stored runs, nothing trained.

Writes real-2026-r3/second-scores.json, read by so3_fig_reasons.py. PYTHONPATH=src python so3_second_readings_r3.py"""
import json
from pathlib import Path
import numpy as np
from City_Margins_Benchmark import score as Q
from City_Margins_Benchmark.score import R
W = Path(__file__).resolve().parents[2]
B = W / "City-Margins/Results"
panel = Q.read(W / "datasets/so3-city-panel/panel-2007-2026.csv"); main = Q.scored(panel); last = len(panel.quarters) - 2
load = lambda f: dict(np.load(f))
own, origins = load(B / "real-2026-r3/reasons.npz"), lambda s: {int(k.split()[0]) for k in s if k.endswith(" phi")}
lead = lambda s, o: np.abs(s[f"{o} phi"][0][:, R.SURVEY:]).argmax(1)
out = {}
for label, other in (("PTAH", load(B / "real-2026-r2/reasons.npz")), ("PSANH network", load(B / "real-2026-r3/network_reasons.npz"))):
    at = sorted(o for o in origins(own) & origins(other) if o <= last and main[o + 1])
    r = Q.divided(panel, {k: v for k, v in other.items() if int(k.split()[0]) in at}, main & np.isin(np.arange(len(main)), [o + 1 for o in at]))
    out[label] = {"origins": len(at), "this one": {k: r[k] for k in ("cases", "share confirmed", "agreement")} | {"tests": r["tests"]}, "same leading group": float(np.mean([lead(own, o) == lead(other, o) for o in at]))}
    print(label, json.dumps(out[label], default=float)[:900])
(B / "real-2026-r3/second-scores.json").write_text(json.dumps(out, indent=1, default=float))
