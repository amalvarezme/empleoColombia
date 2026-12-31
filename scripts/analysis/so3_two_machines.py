"""The reasons on two machines with the final panel: this computer (processor, real-2026-r2) against a graphics card.
Gains over the two ablations and coincidence of the reasons.

Usage: PYTHONPATH=src python scripts/analysis/so3_two_machines.py [CARD.npz OUT.json]
Without arguments the card is the one of Kaggle (real-2026), read only up to the origin 2021Q3, since its first panel differs later.
With a card run on the final panel (Colab), every target quarter is read."""
import json
import sys
import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import score as Q

W = "City-Margins/Results/"
panel = Q.read("datasets/so3-city-panel/panel-2007-2026.csv")
FULL = len(sys.argv) > 1
CARD = sys.argv[1] if FULL else W + "real-2026/reasons.npz"
runs = {"processor": np.load(W + "real-2026-r2/reasons.npz"), "graphics card": np.load(CARD)}
last = next(o for o in range(len(panel.quarters)) if panel.label(o) == "2021Q3")
target = np.arange(len(panel.quarters)); early = (panel.quarters >= 2013 * 4) & (target <= last + 1)
spans = {"2013 to 2019": early & Q.scored(panel), "2013 to 2021": early}
if FULL:
    every = panel.quarters >= 2013 * 4
    spans |= {"2022 to 2026": every & (panel.quarters >= 2022 * 4), "47 quarters": every & Q.scored(panel), "55 quarters": every}
out = {}
for span, mask in spans.items():
    out[span] = {"quarters": int(mask.sum())}
    for name, z in runs.items():
        d = Q.divided(panel, z, mask)
        out[span][name] = {"cases": d["cases"], "share confirmed": d["share confirmed"], "agreement": d["agreement"], "tests": {k: {a: d["tests"][k][a] for a in ("mean", "bound", "other bound", "p")} for k in ("undivided", "one reason, opposite sign")}}
    same = {"leading group": [], "confirmed mark": []}
    for o in np.flatnonzero(mask) - 1:
        phi = [z[f"{o} phi"][0][:, R.SURVEY:] for z in runs.values()]; sure = [z[f"{o} confirmed"][0][:, R.SURVEY:] for z in runs.values()]
        lead = [np.abs(p).argmax(1) for p in phi]
        same["leading group"].append(lead[0] == lead[1]); same["confirmed mark"].append(np.take_along_axis(sure[0], lead[0][:, None], 1)[:, 0] == np.take_along_axis(sure[1], lead[1][:, None], 1)[:, 0])
    out[span]["same"] = {k: float(np.mean(v)) for k, v in same.items()}
json.dump(out, open(sys.argv[2] if FULL else W + "real-2026-r2/two-machines.json", "w"), indent=1)
print(json.dumps(out, indent=1))
