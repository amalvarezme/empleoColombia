"""Figures of the readings of so3_restored_readings.py: phase plane of four cities by period, phases by period and the training loss.

Run from the workspace: python scripts/analysis/so3_restored_figures.py
Reads only restored/readings.json and writes output/supplement/figures/ (PDF, and a PNG to look at). Drawn at the width of the text (6.3 in)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

W = Path(__file__).resolve().parents[2]
R = json.loads((W / "City-Margins/Results/real-2026-r2/restored/readings.json").read_text())
OUT = W / "output/supplement/figures"
INK, SOFT, GRID, BLUE, ORANGE, GREEN, PURPLE = "#1f1f1e", "#8a8984", "#e6e5e0", "#2a78d6", "#eb6834", "#0f8a5f", "#8A62A8"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "font.family": "serif",
                     "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
PERIODS = {"payroll cut": "2013–2015", "migration": "2016–2019", "pandemic": "2020–2021", "recent": "2022–2026"}
CITIES = {"Bogota": "Bogotá", "Cucuta": "Cúcuta", "Quibdo": "Quibdó", "Manizales": "Manizales"}
BLOCK = {"employment history": "employment history", "participation history": "particip. history", "local structure": "local structure", "permits": "permits",
         "demand, prices and money": "demand, prices", "taxes": "taxes", "graduates": "graduates"}


def save(f, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    f.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(f)


def phase_plane():
    paths = R["plane and phases"]["paths of the four cities"]
    f, axes = plt.subplots(4, 4, figsize=(6.3, 7.4), constrained_layout=True)
    for i, (city, shown) in enumerate(CITIES.items()):
        states = [s["state"] for v in paths[city].values() for s in v["observed"]] + [s["to"] for v in paths[city].values() for s in v["forecast one quarter ahead"]]
        top = np.abs(np.array(states)).max() * 1.08  # one scale for each city, equal on both axes
        for j, (period, label) in enumerate(PERIODS.items()):
            a, v = axes[i, j], paths[city][period]
            x = np.array([s["state"] for s in v["observed"]])
            a.axhline(0, color=SOFT, lw=.6, zorder=0); a.axvline(0, color=SOFT, lw=.6, zorder=0)
            for s in v["forecast one quarter ahead"]:
                a.plot(*np.array([s["from"], s["to"]]).T, color=ORANGE, lw=.7, zorder=2)
                a.plot(*s["to"], "o", ms=1.8, color=ORANGE, zorder=2)
            a.plot(*x.T, color=BLUE, lw=.9, zorder=3)
            a.plot(*x[0], "o", ms=4, mfc="white", mec=BLUE, mew=1, zorder=4)
            a.plot(*x[-1], "s", ms=4, color=BLUE, zorder=4)
            a.set_xlim(-top, top); a.set_ylim(-top, top); a.set_box_aspect(1)
            a.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True)); a.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
            a.tick_params(length=2, pad=1)
            a.set_xlabel(BLOCK[v["block with most energy at the last origin"]["block"]], fontsize=7.2, labelpad=1, style="italic")
            if i == 0:
                a.set_title(label, loc="left")
            if j == 0:
                a.set_ylabel(f"{shown}\nparticipation")
    f.legend(handles=[Line2D([], [], color=BLUE, lw=.9, label="Observed"), Line2D([], [], color=BLUE, marker="o", mfc="white", ls="", label="First quarter"),
                      Line2D([], [], color=BLUE, marker="s", ls="", label="Last quarter"), Line2D([], [], color=ORANGE, marker="o", ms=3, lw=.8, label="Forecast step")],
             loc="outside upper center", ncols=4, frameon=False)
    f.supxlabel("Employment, distance to the usual state (standard deviations). Below each panel: the input group\nwith most energy in the forecast of its last quarter.", fontsize=7.5)
    save(f, "phase-plane")


def phases_by_period():
    ph = R["plane and phases"]["phases by period"]
    names = {"before the shocks": "2012", **PERIODS}
    kinds = ("observed", "survey error alone", "forecast")
    order = ("expansion with entry", "employment with exit", "search without jobs", "contraction with exit")
    colors, hatches = (BLUE, GREEN, PURPLE, ORANGE), ("", "////", "....", "\\\\\\\\")
    f, axes = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True, constrained_layout=True)
    for a, kind, title in zip(axes, kinds, ("(a) Observed", "(b) Survey error alone", "(c) Forecast, one quarter")):
        for y, p in enumerate(names):
            if kind not in ph[p]:
                a.text(50, y, "no forecast", ha="center", va="center", fontsize=7.2, color=INK)
                continue
            left = 0.
            for name, color, hatch in zip(order, colors, hatches):
                v = 100 * ph[p][kind][name]
                a.barh(y, v, .68, left=left, color=color, hatch=hatch, edgecolor="white", lw=.4, label=name.capitalize() if y == 1 and kind == "observed" else None)
                if v >= 14:
                    a.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.2, color=INK, bbox=dict(fc="white", ec="none", pad=.8))
                left += v
        a.set_xlim(0, 100); a.set_xticks([0, 50, 100]); a.set_title(title, loc="left")
        a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), list(names.values())); axes[0].invert_yaxis()
    f.supxlabel("Share of cases (%)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    f.legend(h, l, loc="outside upper center", ncols=4, frameon=False, fontsize=7.2, handlelength=1.3, columnspacing=1)
    save(f, "phases-by-period")


def training_curve():
    f, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), constrained_layout=True)
    for a, name, label in zip(axes, ("training loss", "validation error"), ("Training loss", "Validation error\n(absolute, scaled)")):
        for rate, color, style in (("unemployment", BLUE, "-"), ("participation", ORANGE, (0, (4, 1.5)))):
            v = R["training curve"][rate][name]
            a.fill_between(v["epoch"], v["10th percentile"], v["90th percentile"], color=color, alpha=.18, lw=0)
            a.plot(v["epoch"], v["mean"], color=color, ls=style, lw=1.1, label=rate.capitalize())
        a.set_xlabel("Epoch"); a.set_ylabel(label); a.grid(color=GRID, lw=.5); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    save(f, "training-loss")


if __name__ == "__main__":
    phase_plane()
    phases_by_period()
    training_curve()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
