"""Figures of E6: groups behind the yearly change, and predicted against observed state of persons. Usage: so3_fig_people.py FOLDER_OF_E6 OUT_FOLDER"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
src, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
INK, SOFT, BLUE, ORANGE = "#1f1f1e", "#8a8984", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
z = np.load(src / "margins.npz")
x, q = z["h4 point"], z["quarters"][4:]
PERIODS = (("Before the shocks", 2008, 2012), ("Payroll cut", 2013, 2015), ("Migration", 2016, 2019), ("Pandemic", 2020, 2021), ("Recent", 2022, 2026))
NAMES = ["Men", "Women", "15 to 24", "25 to 54", "55 and over", "Up to upper secondary", "After upper secondary"]
at = np.array([0, 1, 2.5, 3.5, 4.5, 6, 7])
f, axes = plt.subplots(2, 5, figsize=(7.2, 4.1), sharex=True, sharey=True, constrained_layout=True)
table = {}
for j, (name, a, b) in enumerate(PERIODS):
    m = np.nanmean(x[(q >= a * 4) & (q <= b * 4 + 3)], (0, 1))
    table[name] = m.round(3).tolist()
    for i in range(2):
        ax = axes[i, j]
        ax.barh(at - .19, m[i, 0], .36, color=BLUE, label="Behavior")
        ax.barh(at + .19, m[i, 1], .36, color=ORANGE, label="Composition")
        ax.axvline(0, color=INK, lw=.7); ax.grid(axis="x", color="#e6e5e0", lw=.5); ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
        if i == 0: ax.set_title(name, fontsize=8, loc="left")
axes[0, 0].set_yticks(at, NAMES); axes[0, 0].invert_yaxis()
axes[0, 0].set_ylabel("Employment margin"); axes[1, 0].set_ylabel("Participation margin")
f.supxlabel("Yearly change of the unemployment rate, mean of cities and quarters (points)", fontsize=8)
h, l = axes[0, 0].get_legend_handles_labels()
f.legend(h, l, loc="outside upper right", ncols=2, frameon=False, fontsize=7.5)
f.savefig(out / "groups-behind-change.pdf"); f.savefig(out / "groups-behind-change.png", dpi=150)
STATES = ("Employed", "Unemployed", "Inactive")
f, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True, constrained_layout=True)
for a, (k, t) in zip(axes, (("trees", "Trees"), ("tabnet", "TabNet"), ("transformer", "Transformer"))):
    c = np.nansum(np.load(src / f"smooth-{k}.npz")["confusion"], 0); c = 100 * c / c.sum(1, keepdims=True)
    table[t] = c.round(1).tolist()
    a.imshow(c, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3): a.text(j, i, f"{c[i, j]:.1f}", ha="center", va="center", color="white" if c[i, j] > 55 else INK)
    a.set_xticks(range(3), STATES, fontsize=6.5); a.set_yticks(range(3), STATES); a.set_title(t, fontsize=8, loc="left"); a.tick_params(length=0); a.spines[:].set_visible(False)
axes[0].set_ylabel("Observed state"); f.supxlabel("Predicted state (% of the persons observed in each state)", fontsize=8)
f.savefig(out / "state-of-persons.pdf"); f.savefig(out / "state-of-persons.png", dpi=150)
(out / "people-figures.json").write_text(json.dumps(table, indent=1) + "\n"); print(json.dumps({k: table[k] for k in ("Trees", "TabNet", "Transformer")}))
