"""Panel for the sensitivity to the graduates of SENA (protocol v07, E1): panel-2007-2026.csv with one column more, `graduates_sena`.

Graduates in person of SENA in the city area in year Y (so3_sena_city.csv), by 1,000 people of working age of the quarter, from the first quarter of Y+2 as the other
graduates; the first year reported in full is 2011, so the column is empty up to 2012Q4 and is not filled in. The own mean of the city divides it later, inside each training.
Before writing, the technical graduates are divided again by the same people and compared with the panel. The file is private, as the panel it comes from.
Source of the labor data: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co.
Usage: python -I so3_sena_panel.py <raw folder>      (~/.cache/so3-sources)"""
import csv, hashlib, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; DATA = ROOT / "datasets/so3-city-panel"; raw = Path(sys.argv[1]); OUT = DATA / "panel-2007-2026-sena.csv"
sys.argv = ["make_panel.py", "--last", "2026"]; spec = importlib.util.spec_from_file_location("make_panel", DATA / "make_panel.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
people = M.rates(raw)["people"]
near = pd.read_csv(ROOT / "scripts/analysis/so3_sena_city.csv").pivot(index="year", columns="city", values="graduates_in_person")[M.CITY]
new = {(c, f"{y}Q{q}"): near.loc[y - 2, c] / people.loc[[(y, q)], c].iloc[0] for y, q in M.QUARTERS if y >= 2013 for c in M.CITY}
assert np.isfinite(list(new.values())).all() and min(new.values()) >= 0
with open(DATA / "panel-2007-2026.csv", newline="") as f: rows = list(csv.reader(f))
head, body = rows[0], rows[1:]; at = {k: head.index(k) for k in ("city", "quarter", "graduates_technical")}
# the same count divided by the people of two quarters of one year has to give the ratio of those people
by = {(r[at["city"]], r[at["quarter"]]): float(r[at["graduates_technical"]]) for r in body}
gap = max(abs(by[c, f"{y}Q{q}"] * people.loc[[(y, q)], c].iloc[0] - by[c, f"{y}Q1"] * people.loc[[(y, 1)], c].iloc[0]) for y, q in M.QUARTERS for c in M.CITY)
assert gap < 5e-6 * people.max().max(), gap
OUT.write_text("\n".join([",".join([*head, "graduates_sena"]), *(",".join([*r, f"{new[k]:.6f}" if (k := (r[at["city"]], r[at["quarter"]])) in new else ""]) for r in body)]) + "\n")
v = pd.Series(new); print(OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest(), "rows", len(body), "empty", len(body) - len(new), "first year: min, median, max", v[[k for k in new if k[1].startswith("2013")]].describe()[["min", "50%", "max"]].round(3).tolist())
