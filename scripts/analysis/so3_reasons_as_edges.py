"""Could the reasons of the trained forecaster propose or order the arrows of a causal graph? Stored runs only, nothing is trained.

1. False arrows: in the synthetic panel without any signal, how often a block outside the labor history gets a confirmed reason.
2. True arrows: in the panel with a signal, how often the leading reason is the block that truly moved the margin most, all cases and confirmed ones.
3. Causal order: Shapley parts that only average the orders in which national series enter first, then the records of the city, and the labor history last
   (asymmetric Shapley values, Frye et al. 2020), on the sets of blocks already evaluated. How often the leading reason changes.
Usage: PYTHONPATH=src python so3_reasons_as_edges.py <folder of Results> <truth.csv>"""
import csv
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
from City_Margins import reasons as R

root, names = Path(sys.argv[1]), list(R.BLOCKS)
LEVELS = [["demand, prices and money"], ["permits", "taxes", "graduates", "local structure"], ["employment history", "participation history"]]


def ordered(v, levels):
    """Parts [case, block, margin] over the orders that respect the levels, from the values of the sets [case, set, margin]."""
    code = lambda s: int(sum(1 << (R.J - 1 - j) for j in s))
    out, before = np.zeros((len(v), R.J, v.shape[-1])), []
    for level in levels:
        group = [names.index(k) for k in level]
        orders = list(permutations(group))
        for order in orders:
            seen = list(before)
            for j in order:
                out[:, j] += (v[:, code([*seen, j])] - v[:, code(seen)]) / len(orders)
                seen.append(j)
        before += group
    return out


def load(folder):
    d = np.load(root / folder / "reasons.npz")
    at = sorted(int(k.split()[0]) for k in d if k.endswith(" phi"))
    return at, lambda k: np.stack([d[f"{o} {k}"].mean(1) if k == "set_values" else d[f"{o} {k}"] for o in at]).astype(float)  # the sets, over the past origins


for folder in ("synthetic/none", "synthetic-v04-r3/signal", "real-2012"):
    at, get = load(folder)
    phi, ok = get("phi")[:, 0], get("confirmed")[:, 0].astype(bool)  # origin, city, block, margin
    outside = slice(R.HISTORIES if folder == "synthetic/none" else R.SURVEY, None)  # that run is of protocol v02, whose blocks after the labor history are all outside the survey
    a = np.abs(phi[:, :, outside])
    lead = a.argmax(2)
    sure = np.take_along_axis(ok[:, :, outside], lead[:, :, None], 2)[:, :, 0]
    print(f"{folder}: leading reason confirmed, employment {sure[..., 0].mean():.2f}, participation {sure[..., 1].mean():.2f}; any reason outside the survey confirmed {ok[:, :, outside].mean():.2f}; "
          f"median size of the leading part {np.median(a.max(2)):.3f} points")
    if f"{at[0]} set_values" not in np.load(root / folder / "reasons.npz"):
        continue  # the earliest runs did not store the values of the sets
    v = get("set_values")
    whole = np.concatenate([R.parts_of(x) for x in v]).reshape(phi.shape)
    assert np.abs(whole - phi).max() < 1e-4
    other = np.concatenate([ordered(x, LEVELS) for x in v]).reshape(phi.shape)
    assert np.abs(other.sum(2) - phi.sum(2)).max() < 1e-4
    changed = np.abs(other[:, :, outside]).argmax(2) != lead
    print(f"   causal order: leading reason changes in {changed.mean():.2f} of the cases; mean change of a part {np.abs(other - phi)[:, :, outside].mean():.4f} points, mean size of a part {a.mean():.4f}")
    if folder.startswith("synthetic"):
        rows = list(csv.DictReader(open(sys.argv[2])))
        quarters = sorted({r["quarter"] for r in rows})
        cities = sorted({r["city"] for r in rows})
        T = np.zeros((len(quarters), len(cities), len(names), 2))
        for r in rows:
            for j, b in enumerate(names):
                for q, m in enumerate(("employment", "participation")):
                    T[quarters.index(r["quarter"]), cities.index(r["city"]), j, q] = float(r.get(f"{m}: {b}", 0) or 0)
                # effect on the next quarter: difference with the mean of the same quarter of the three earlier years, as in the reasons
        t = np.stack([T[o] - np.mean([T[o - 4 * k] for k in (1, 2, 3) if o - 4 * k >= 0], 0) for o in at])[:, :, outside]
        best = np.abs(t).argmax(2)
        for name, l in (("Shapley", lead), ("causal order", np.abs(other[:, :, outside]).argmax(2))):
            print(f"   {name}: right block, all cases {(l == best).mean((0, 1)).round(2)}, confirmed {[round(float((l == best)[..., q][sure[..., q]].mean()), 2) for q in (0, 1)]}")
        print("   chance: 0.25;", "share of each block, truth", {names[outside][k]: [round(float((best[..., q] == k).mean()), 2) for q in (0, 1)] for k in range(4)})
