"""Share of the migration exposure left after the controls that each city holds: squared residual over their sum.

Run from the workspace root: python scripts/analysis/so3_cucuta_weight.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so3_causal_evidence import CACHE, E, RESULTS, ROOT  # noqa: E402
from so3_baselines.panel import read  # noqa: E402

pre = read(ROOT / "datasets/so3-city-panel/panel-2007-2012.csv")
values = E.city_values(pre, ROOT / "scripts/analysis/so3_city_exposures.csv", CACHE / "survey-2007-2012.csv", CACHE / "anex-PIBDep-Activecono-2025pr.xlsx")
keep, names, out = np.ones(len(pre.cities), bool), E.PROTOCOL["migration"], {}
for label, use in (("controls of the protocol", names), ("no control", ())):
    z = values[E.SHOCKS["migration"]["exposure"]][keep]
    W = np.column_stack([np.ones(keep.sum())] + ([E.matrix(values, use, keep)] if use else []))
    r = z - W @ np.linalg.lstsq(W, z, rcond=None)[0]
    share = dict(sorted(zip(pre.cities, (r**2 / (r**2).sum()).tolist()), key=lambda x: -x[1]))
    out[label] = {"controls": list(use), "share of each city": share}
    print(label, list(use), {k: round(v, 3) for k, v in list(share.items())[:3]})
(RESULTS / "real-2026-r2/causal/migration-exposure-by-city.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
