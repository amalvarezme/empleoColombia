"""Registered vacancies of the Public Employment Service (municipality and month, 2015 to November 2023) in the 23 city areas. Exploratory description.

python so3_vacancies_check.py MUNICIPALITIES.json (the sheet `Municipios` as rows of {column: value})"""
import ast, json, re, sys
import numpy as np
sys.path.insert(0, "src")
from City_Margins_Benchmark import readings as B
from so3_baselines.panel import read
src = open("datasets/so3-city-panel/make_panel.py").read()
AREA = ast.literal_eval(re.search(r"^AREA = (\{.*?\n?\})", src, re.S | re.M).group(1))
R = json.load(open(sys.argv[1])); p = read("datasets/so3-city-panel/panel-2007-2026.csv"); q0 = int(p.quarters[0]); T = len(p.quarters)
def number(c):
    k = 0
    for ch in c: k = k * 26 + ord(ch) - 64
    return k
years = {number(c): int(y) for c, y in R[1].items() if str(y).isdigit()}
MONTHS = "Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split()
cols = {}
for c, m in R[2].items():
    if m in MONTHS: cols[c] = (years[max(k for k in years if k <= number(c))], MONTHS.index(m))
of = {m: c for c, v in AREA.items() for m in v.split()}
V = np.zeros((9, 12, len(p.cities))); nat = np.zeros((9, 12)); V[8, 11] = nat[8, 11] = np.nan
seen = set()
for r in R[3:]:
    code = str(r.get("A", "")).split(".")[0]
    if code == "0" and r.get("B", "").startswith("Total"): 
        for c, (y, m) in cols.items(): nat[y - 2015, m] = float(r.get(c, 0))
    k = of.get(code.zfill(5))
    if k in p.cities:
        seen.add(code.zfill(5))
        for c, (y, m) in cols.items(): V[y - 2015, m, list(p.cities).index(k)] += float(r.get(c, 0) or 0)
print("municipalities found", len(seen), "of", sum(v in p.cities for v in of.values()), "| share of the country in the 23 areas by year", np.round(np.nansum(V, (1, 2)) / np.nansum(nat, 1), 2))
Q = V.reshape(9 * 4, 3, -1).sum(1); lab = [f"{2015 + i // 4}Q{i % 4 + 1}" for i in range(36)]
print("national by quarter (thousands)", dict(zip(lab, np.round(nat.reshape(36, 3).sum(1) / 1e3).tolist())))
v = np.full((T, len(p.cities)), np.nan); s = 2015 * 4 - q0; v[s:s + 36] = Q; v[:s + 4] = np.nan  # the series doubles in October 2015
lf = np.array([[float(x) for x in row] for row in p.labor_force]) if hasattr(p, "labor_force") else None
if lf is not None: print("vacancies per 100 in the labor force, 2019 mean", dict(zip(p.cities, np.round(np.nanmean((v / (lf * 10))[2019 * 4 - q0:2020 * 4 - q0], 0), 1))))
g = np.full_like(v, np.nan); g[4:] = np.log(v[4:]) - np.log(v[:-4]); g *= 100
u, e, P = p.rates; yr = B.years(p); rng = np.random.default_rng(1701)
def slope(x, y, ok, own=True):
    """Slope with the mean of each quarter taken out (own) or not; interval with cities drawn again."""
    x, y = np.where(ok, x, np.nan), np.where(ok, y, np.nan); bad = np.isnan(x) | np.isnan(y); x, y = np.where(bad, np.nan, x), np.where(bad, np.nan, y)
    keep = ~bad.all(1); x, y = x[keep], y[keep]
    if own: x, y = x - np.nanmean(x, 1, keepdims=True), y - np.nanmean(y, 1, keepdims=True)
    else: x, y = x - np.nanmean(x), y - np.nanmean(y)
    f = lambda c: np.nansum(x[:, c] * y[:, c]) / np.nansum(x[:, c] ** 2)
    n = x.shape[1]; b = [f(rng.integers(0, n, n)) for _ in range(2000)]
    return "%.3f [%.3f, %.3f] n=%d" % (10 * f(np.arange(n)), *(10 * np.percentile(b, [2.5, 97.5])), (~bad).sum())
d = lambda a, h: np.concatenate([a[h:] - a[:-h], np.full((h, a.shape[1]), np.nan)])
calm = lambda h: np.array([yr[t] not in (2020, 2021) and (t + h >= T or yr[t + h] not in (2020, 2021)) and (t < 4 or yr[t - 4] not in (2020, 2021)) for t in range(T)])[:, None]
same = np.full_like(u, np.nan); same[4:] = u[4:] - u[:-4]
print("points of unemployment for 10 log points more vacancies in a year")
print("  same year, all, raw", slope(g, same, True, False), "| between cities", slope(g, same, True)); print("  same year, no 2020-2021, raw", slope(g, same, calm(0), False), "| between cities", slope(g, same, calm(0)))
F = B.versions(p, np.load("City-Margins/Results/real-2026-r2/forecasts.npz")["changes"])["reference"]
for h in (1, 4):
    err = np.full_like(u, np.nan); err[:-h] = u[h:] - F[0][:-h, :, h - 1]
    print("  h", h, "later change, between cities", slope(g, d(u, h), calm(h)), "| error of PTAH, between cities", slope(g, err, calm(h)), "| all quarters", slope(g, err, True))
np.savez(sys.argv[1].replace(".json", "-q.npz"), vacancies=v)
