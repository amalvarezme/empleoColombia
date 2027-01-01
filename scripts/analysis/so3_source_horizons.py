"""Errors four quarters ahead and over the path for FORCE-Col with parts of its inputs; score.py gives them one quarter ahead only.
PYTHONPATH=<signed>/src python so3_source_horizons.py PANEL FOLDER OUT.json   (FOLDER holds forecasts.npz and sources.npz)"""
import json
import sys
from pathlib import Path

import numpy as np
from City_Margins_Benchmark import score as S

panel = S.read(sys.argv[1])
folder = Path(sys.argv[2])
got, src = np.load(folder / "forecasts.npz"), np.load(folder / "sources.npz")
v = S.versions(panel, got["changes"])
kinds = {k: S.coherent(panel, c.mean(1).mean(0)) for k, c in zip(src["names"].tolist(), src["changes"])}
mask, out = S.scored(panel), {}
for name, h in (("E1", 1), ("E1, 4 quarters", 4), ("E1, path", S.PATH)):
    e = S.accuracy(panel, {"reference": v["reference"], "free": v["free"]} | kinds, mask, h)["errors"]
    out[name] = {k: e[k] for k in ("reference", *kinds)}
Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
print({n: {k: round(x["unemployment"], 3) for k, x in r.items()} for n, r in out.items()})
