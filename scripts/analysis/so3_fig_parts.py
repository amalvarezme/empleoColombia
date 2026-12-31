"""Divided reasons of four cities, one quarter ahead: parts by input group and margin at the two origins of the forecast examples.

Run from the workspace: python scripts/analysis/so3_fig_parts.py OUT_FOLDER
Reads reasons.npz of the final run (mean of the five repetitions). The script stops if parts and base do not add up to the forecast change."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
W, OUT = Path(__file__).resolve().parents[2], Path(sys.argv[1])
sys.path.insert(0, str(W / "src"))
from City_Margins.reasons import BLOCKS
Z = np.load(W / "City-Margins/Results/real-2026-r2/reasons.npz")
rows = list(csv.DictReader(open(W / "datasets/so3-city-panel/panel-2007-2026.csv")))
cities, quarters = list(dict.fromkeys(r["city"] for r in rows)), list(dict.fromkeys(r["quarter"] for r in rows))
state = {(r["city"], r["quarter"]): (float(r["employment"]), float(r["participation"])) for r in rows}
INK, SOFT, GRID, BLUE, ORANGE = "#1f1f1e", "#8a8984", "#e6e5e0", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
NAMES = {"employment history": "Employment history", "participation history": "Participation history", "local structure": "Local structure", "permits": "Building permits", "demand, prices and money": "Demand, prices, money", "taxes": "Taxes", "graduates": "Graduates"}
order = [list(BLOCKS).index(k) for k in NAMES]


def observed(city, a, b):
    (e, p), (f, q) = state[city, a], state[city, b]
    return -50 * (1 / p + 1 / q) * (f - e), -50 * (e + f) * (1 / q - 1 / p)


fig, axes = plt.subplots(2, 4, figsize=(6.3, 4.7), sharey=True, constrained_layout=True)
for i, (letter, start) in enumerate((("a", "2018Q4"), ("b", "2025Q3"))):
    t = quarters.index(start); phi, base, value, sure = (Z[f"{t} {k}"][0] for k in ("phi", "base", "value", "confirmed"))
    assert np.abs(phi.sum(1) + base - value).max() < 1e-8
    for a, (key, name) in zip(axes[i], (("Bogota", "Bogotá"), ("Cucuta", "Cúcuta"), ("Quibdo", "Quibdó"), ("Manizales", "Manizales"))):
        c, seen = cities.index(key), observed(key, start, quarters[t + 1])
        for m, color in enumerate((BLUE, ORANGE)):
            for y, g in enumerate(order):
                a.barh(y + (-.19 if m == 0 else .19), phi[c, g, m], .34, color=color if sure[c, g, m] else "white", edgecolor=color, lw=.8)
        text = lambda v: "0.0" if abs(v) < .05 else f"{v:+.1f}".replace("-", "−")
        a.set_title(f"{name}\nemp. {text(value[c, 0])} ({text(seen[0])})\npart. {text(value[c, 1])} ({text(seen[1])})", loc="left", fontsize=7.6)
        a.axvline(0, color=INK, lw=.7); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True); a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(axis="y", length=0)
        w = 1.08 * np.abs(phi[[cities.index(k) for k in ("Bogota", "Cucuta", "Quibdo", "Manizales")]]).max(); a.set_xlim(-w, w)
        print(start, key, "forecast", value[c].round(2), "observed", np.round(seen, 2), "base", base[c].round(2), {n: (phi[c, g].round(2).tolist(), sure[c, g].astype(int).tolist()) for n, g in zip(NAMES, order)})
    axes[i, 0].set_yticks(range(7), NAMES.values()); axes[i, 0].set_ylim(6.6, -.6)
    axes[i, 0].text(-1.02, 1.17, f"({letter}) From {start}", transform=axes[i, 0].transAxes, fontweight="bold")
fig.supxlabel("Part of the forecast change of unemployment (points)", fontsize=8)
box = lambda c, f, l: plt.Rectangle((0, 0), 1, 1, fc=f, ec=c, lw=.8, label=l)
fig.legend(handles=[box(BLUE, BLUE, "Employment margin"), box(ORANGE, ORANGE, "Participation margin"), box(SOFT, "white", "Not confirmed")], loc="outside upper center", ncols=3, frameon=False, fontsize=8)
fig.savefig(OUT / "divided-reasons.pdf"); fig.savefig(OUT / "divided-reasons.png", dpi=200)
