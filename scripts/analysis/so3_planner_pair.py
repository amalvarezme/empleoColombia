"""Pair of cities whose forecast change of unemployment is alike and whose margins differ, for the reading of a planner.

Run from the workspace: python scripts/analysis/so3_planner_pair.py
Rule, fixed before looking at the pairs: the four illustrative cities at the two origins of the figures; of the six pairs of each origin, the one with the closest forecast change.
It also counts, over the 47 quarters, how often two cities with forecast changes within 0.2 points have different dominant forecast margins."""
import csv, itertools
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]
Z = np.load(W / "City-Margins/Results/real-2026-r2/reasons.npz")
rows = list(csv.DictReader(open(W / "datasets/so3-city-panel/panel-2007-2026.csv")))
cities, quarters = list(dict.fromkeys(r["city"] for r in rows)), list(dict.fromkeys(r["quarter"] for r in rows))
state = {(r["city"], r["quarter"]): (float(r["employment"]), float(r["participation"])) for r in rows}
def seen(c, t):
    (e, p), (f, q) = state[c, quarters[t]], state[c, quarters[t + 1]]
    return np.array([-50 * (1 / p + 1 / q) * (f - e), -50 * (e + f) * (1 / q - 1 / p)])
FOUR = ("Bogota", "Cucuta", "Quibdo", "Manizales")
for start in ("2018Q4", "2025Q3"):
    t = quarters.index(start); v = Z[f"{t} value"][0]
    for c in FOUR: print(start, c, "forecast", v[cities.index(c)].round(2), "sum", v[cities.index(c)].sum().round(2), "observed", seen(c, t).round(2), "sum", seen(c, t).sum().round(2))
    print("closest:", sorted((round(abs(v[cities.index(a)].sum() - v[cities.index(b)].sum()), 2), a, b) for a, b in itertools.combinations(FOUR, 2))[:3])
near = diff = 0; pairs = []
for k in Z.files:
    if not k.endswith(" value"): continue
    t = int(k.split()[0]); target = quarters[t + 1]
    if target[:4] in ("2020", "2021") or target < "2013": continue
    v = Z[k][0]; s = v.sum(1); lead = np.abs(v).argmax(1)
    for a, b in itertools.combinations(range(len(cities)), 2):
        if abs(s[a] - s[b]) <= .2: near += 1; diff += lead[a] != lead[b]
    pairs.append(target)
print("quarters", len(pairs), "pairs within 0.2 points", near, "different dominant margin", diff, round(100 * diff / near, 1))
