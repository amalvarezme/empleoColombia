"""Share of the yearly changes of the 23 cities whose two margins have opposite signs: observed and under survey error alone.
Usage: so3_opposite_margins.py <panel.csv> <out.json> <survey csv>... Survey error comes from the study's own functions (E7)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from City_Margins.margins import margins
from City_Margins_Benchmark import readings as Q
panel_path, out, *survey = sys.argv[1:]
panel = Q.read(panel_path)
u, e, p = panel.rates
calm = ~np.isin(panel.quarters, Q.PANDEMIC)
use = calm[4:] & calm[:-4]
year = np.array(Q.years(panel))[4:]
def opposite(e, p):
    a = np.stack(margins(e[:-4], p[:-4], e[4:], p[4:]))  # employment margin, participation margin
    ok = ~np.isnan(a[0])
    return np.where(ok, np.sign(a[0]) * np.sign(a[1]) < 0, np.nan)
seen = opposite(e, p)
rng = np.random.default_rng(1701)
noise = Q.draw_error(Q.survey_error(panel, survey), rng, 1000)
flat = lambda r: np.nanmean(r[calm], 0)[None, :, None]  # no real change: every city stays at its own mean
alone = opposite(flat(e) + noise[:, :, 0], flat(p) + noise[:, :, 1])
sel = {"2008 to 2026": use, "2013 to 2026": use & (year >= 2013), "2009 to 2025": use & (year >= 2009) & (year <= 2025)}
res = {k: {"changes": int((~np.isnan(seen[m])).sum()), "observed": float(np.nanmean(seen[m])),
           "survey error alone": float(np.nanmean(alone[m])),
           "survey error alone, by draw, 2.5 and 97.5": np.percentile(np.nanmean(alone[m], (0, 1)), [2.5, 97.5]).tolist()} for k, m in sel.items()}
Path(out).write_text(json.dumps({"panel sha256": hashlib.sha256(Path(panel_path).read_bytes()).hexdigest(), "survey": [Path(s).name for s in survey],
    "seed": 1701, "draws": 1000, "without": "2020 and 2021 at either end", "share of yearly changes with margins of opposite sign": res}, indent=1) + "\n")
print(json.dumps(res, indent=1))
