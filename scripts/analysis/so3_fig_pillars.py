"""Figures of the results by component, city and economic block: hybrid relevance, phases with their energy and the return, and the reasons on the causal graph.
Run from the workspace: PYTHONPATH=<signed>/src python so3_fig_pillars.py OUT_FOLDER. Everything comes from stored results (city-blocks.npz, readings.json, nested_reasons.npz)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm, TwoSlopeNorm
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from so3_causal_evidence import E, RESULTS, ROOT, SIGNED
import so3_nested_readings as N
OUT, R = Path(sys.argv[1]), RESULTS / "real-2026-r3"
INK, SOFT, GRID, BLUE, ORANGE = "#1f1f1e", "#8a8984", "#e6e5e0", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
Z = np.load(R / "restored/city-blocks.npz"); panel = N.read(ROOT / "datasets/so3-city-panel/panel-2007-2026.csv")
ACCENT = {"Bogota": "Bogotá", "Cucuta": "Cúcuta", "Ibague": "Ibagué", "Medellin": "Medellín", "Monteria": "Montería", "Popayan": "Popayán", "Quibdo": "Quibdó"}
cities, region = list(panel.cities), list(panel.regions); ORDER = ["Caribbean", "Eastern", "Central", "Pacific", "Bogota"]
rows = sorted(range(23), key=lambda i: (ORDER.index(region[i]), cities[i])); cut = [k for k in range(1, 23) if region[rows[k]] != region[rows[k - 1]]]
LAB = ["Employment history", "Participation history", "Demand and prices", "Economic policy", "Structure, institutions", "Education"]
SEQ = LinearSegmentedColormap.from_list("s", ["#f7fafd", "#9cc4ee", "#2a78d6", "#123a6b"]); DIV = LinearSegmentedColormap.from_list("d", [BLUE, "#a9cbef", "#f1f0ee", "#f6b99f", ORANGE])


def save(f, n): f.savefig(OUT / f"{n}.pdf", dpi=300); f.savefig(OUT / f"{n}.png", dpi=170); plt.close(f)
def frame(a, names=True):
    a.set_yticks(range(23), [ACCENT.get(cities[i], cities[i]) for i in rows] if names else [""] * 23); a.tick_params(length=0); a.spines[:].set_visible(False)
    for k in cut: a.axhline(k - .5, color="white", lw=2.6)
def regions(a, x=-.62):
    for lo, hi in zip([0, *cut], [*cut, 23]):
        if region[rows[lo]] != "Bogota": a.text(x, (lo + hi - 1) / 2, region[rows[lo]], transform=a.get_yaxis_transform(), rotation=90, ha="center", va="center", color="#55534e", fontsize=7.5)


def relevance():
    share = lambda x: 100 * x / x.sum(1, keepdims=True)
    f, ax = plt.subplots(1, 3, figsize=(6.3, 5.1), constrained_layout=True)
    data = (("(a) Shapley values", share(Z["shap"]), SEQ, PowerNorm(.5, 0, 70), "Share of the size (%)", [0, 5, 20, 40, 70]), ("(b) Integrated gradients", share(Z["grad"]), SEQ, PowerNorm(.5, 0, 70), "Share of the size (%)", [0, 5, 20, 40, 70]),
            ("(c) Four equal signs", 100 * Z["four"], SEQ, plt.Normalize(0, 100), "Share of cases (%)", [0, 50, 100]))
    for k, (a, (title, v, cmap, norm, lab, ticks)) in enumerate(zip(ax, data)):
        m = np.concatenate([v[rows, :, 0], np.full((23, 1), np.nan), v[rows, :, 1]], 1); im = a.imshow(m, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest"); frame(a, k == 0)
        a.set_xticks([*range(6), *range(7, 13)], LAB * 2, rotation=90, fontsize=7); a.set_title(title, loc="left", pad=14); a.text(2.5, -.75, "Employment", ha="center", color=INK, fontsize=7.5); a.text(9.5, -.75, "Participation", ha="center", fontsize=7.5)
        c = f.colorbar(im, ax=a, orientation="horizontal", fraction=.035, pad=.01, aspect=22); c.set_label(lab); c.set_ticks(ticks); c.outline.set_visible(False)
    regions(ax[0], -.66); save(f, "hybrid-relevance")
    a, b = share(Z["shap"]), share(Z["grad"]); print("four blocks outside the histories, correlation of both methods over cities:", [round(float(np.corrcoef(a[:, 2:, q].ravel(), b[:, 2:, q].ravel())[0, 1]), 3) for q in (0, 1)], "largest gap, points", np.abs(a - b).max().round(1), np.abs(a[:, 2:] - b[:, 2:]).max().round(1))


def phases():
    C = ["#2a78d6", "#d9c3ea", "#1f5c46", "#e9a13b"]; P = ["Expansion with entry", "Employment with exit", "Search without jobs", "Contraction with exit"]
    r = json.loads((R / "readings/readings.json").read_text()); paths = json.loads((R / "restored/readings.json").read_text())["plane and phases"]["paths of the four cities"]
    f = plt.figure(figsize=(6.3, 7.9), constrained_layout=True); up, low = f.subfigures(2, 1, height_ratios=(1.5, 1)); a, b = up.subplots(1, 2, width_ratios=(2.1, 1)); c, e = low.subplots(1, 2, width_ratios=(1.35, 1)); lab = [str(x) for x in Z["labels"]]; t = [i for i, l in enumerate(lab) if "2013" <= l[:4]]
    v = Z["phase"][t][:, rows].T.astype(float); v[v < 0] = np.nan; a.imshow(v, cmap=ListedColormap(C), vmin=-.5, vmax=3.5, aspect="auto", interpolation="nearest"); frame(a); regions(a, -.325); a.set_facecolor("white"); [a.add_patch(plt.Rectangle((q - .5, p - .5), 1, 1, fc="white", ec=SOFT, hatch="//////", lw=0)) for p, q in zip(*np.nonzero(np.isnan(v)))]
    y = [k for k, i in enumerate(t) if lab[i].endswith("Q1") and int(lab[i][:4]) % 2 == 1]; a.set_xticks(y, [lab[t[k]][:4] for k in y]); a.set_title("(a) Phase of each city by quarter", loc="left")
    for n, k in zip(P, C): a.plot([], [], "s", color=k, label=n, ms=6)
    a.legend(loc="upper center", bbox_to_anchor=(.38, -.055), ncols=2, frameon=False, handletextpad=.1, columnspacing=.9)
    w = np.stack([Z["energy"][:, i][Z["energy_phase"][:, i] == 3].mean(0) for i in rows]); n = [(Z["energy_phase"][:, i] == 3).sum() for i in rows]; top = .5
    im = b.imshow(w, cmap=DIV, norm=TwoSlopeNorm(0, -top, top), aspect="auto", interpolation="nearest"); frame(b, False); b.set_xticks(range(6), LAB, rotation=90, fontsize=7); b.set_title("(b) Energy added by block", loc="left")
    k = up.colorbar(im, ax=b, fraction=.07, pad=.03, aspect=30, extend="both", ticks=[-.5, 0, .5]); k.set_label("Closer to usual  |  farther", labelpad=1); k.outline.set_visible(False); print("cases from contraction by city", min(n), max(n), "energy range", w.min().round(2), w.max().round(2), "cities where the block brings closer", (w < 0).sum(0))
    A = np.array(r["plane"]["observed, whole line"]["A"]); s = np.linspace(-2.3, 2.3, 8); gx, gy = np.meshgrid(s, s); q = np.einsum("ij,jkl->ikl", A, np.stack([gx, gy])); c.quiver(gx, gy, *q, color=SOFT, alpha=.7, width=.005, scale=5, zorder=1)
    for (key, name), col in zip((("Bogota", "Bogotá"), ("Cucuta", "Cúcuta"), ("Quibdo", "Quibdó"), ("Manizales", "Manizales")), ("#a3321f", "#111111", "#111111", "#111111")):
        x = np.array([q["state"] for q in paths[key]["recent"]["observed"]]); x = np.array([x[i:i + 4].mean(0) for i in range(len(x) - 3)]); c.plot(*x.T, color=col, lw=1.2, zorder=3); c.plot(*x[0], "o", ms=4.4, mfc="white", mec=col, mew=1.1, zorder=4); c.plot(*x[-1], "s", ms=4.4, color=col, zorder=4)
        dx, dy, ha = {"Bogotá": (.1, -.16, "left"), "Cúcuta": (.1, -.3, "left"), "Quibdó": (-.85, .32, "center"), "Manizales": (.12, -.06, "left")}[name]; c.text(x[-1][0] + dx, x[-1][1] + dy, name, color=col, ha=ha, va="center", zorder=6, bbox=dict(fc="white", ec="none", alpha=.8, pad=.5))
    for i, (x0, y0) in enumerate(((0, 0), (0, -2.5), (-2.5, 0), (-2.5, -2.5))): c.add_patch(plt.Rectangle((x0, y0), 2.5, 2.5, color=C[i], alpha=.13, lw=0, zorder=0))
    c.axhline(0, color=INK, lw=.6); c.axvline(0, color=INK, lw=.6); c.set_xlim(-2.5, 2); c.set_ylim(-2.5, 2); c.set_xlabel("Employment, distance (s.d.)"); c.set_ylabel("Participation, distance (s.d.)"); c.spines[["top", "right"]].set_visible(False); c.plot([], [], "o", ms=4.4, mfc="white", mec=INK, label="First year"); c.plot([], [], "s", ms=4.4, color=INK, label="Last year"); c.legend(loc="upper left", handletextpad=.1, ncols=2, columnspacing=.8, framealpha=1, edgecolor="none"); c.set_title("(c) Four cities, 2022 to 2026", loc="left")
    fit = {"Observed, all": "observed, whole line", "Observed, 2014–19": "observed, migration", "Observed, 2022–26": "observed, recent", "Forecast, all": "forecast, whole line", "Forecast, 2014–19": "forecast, migration", "Forecast, 2022–26": "forecast, recent"}
    for i, key in enumerate(fit.values()):
        z = r["plane"][key]; lim = max(z[h]["decay, 95th percentile"] for h in ("walks, common part", "walks, independent cities")); e.barh(i, lim, .62, color=GRID, label="Random walks, up to the 95th percentile" if i == 0 else None); e.plot(z["decay"], i, "o", ms=6, color=BLUE, mec="white", mew=.7, label="Cities" if i == 0 else None); print(key, round(z["decay"], 3), round(lim, 3), z["cases"])
    e.set_yticks(range(6), fit); e.set_ylim(5.6, -.6); e.set_xlim(0, .2); e.set_xticks([0, .1, .2]); e.set_xlabel("Decay per quarter"); e.tick_params(axis="y", length=0); e.spines[["top", "right", "left"]].set_visible(False); e.set_title("(d) Return to usual", loc="left"); e.legend(frameon=False, loc="upper center", bbox_to_anchor=(.3, -.2), handletextpad=.3, fontsize=7.5)
    save(f, "phases-by-city")


def graph():
    got, zero = N.load(R), N.load(RESULTS / "synthetic-v04-r3/none"); series = got["series"]; phi, sure = got["phi"][:, 0], got["confirmed"]; delta = N.deltas(panel, got); st = json.loads((R / "restored/nested.json").read_text())
    f, _ = plt.figure(figsize=(6.3, 4.6), constrained_layout=True), 0; lhs, rhs = f.subfigures(1, 2, width_ratios=(1.15, 1)); a, b = lhs.subplots(), rhs.subplots(); short = {"permits_growth": "Building permits", "activity_growth": "National activity*", "department_growth": "Department production*", "expected_growth": "Expected growth*", "policy_rate": "Policy rate", "relative_minimum_wage": "Relative minimum wage", "graduates_technical": "Technical graduates", "graduates_university": "University graduates", "graduates_postgraduate": "Postgraduates"}
    M = np.full((23, len(SIGNED)), np.nan); blocks = {"permits_growth": "Demand and prices", "policy_rate": "Economic policy", "relative_minimum_wage": "Structure, institutions", "graduates_technical": "Education"}
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(10.6, -1.3); at, y = [], 0
    for s, m in SIGNED: y += .75 if s in blocks and at else 0; at.append(y); y += 1
    top = at[-1]; at = [9.6 * v / top + .3 for v in at]; node = {"employment": (6.9, 3.1), "participation": (6.9, 8.2)}
    for k, (s, m) in enumerate(SIGNED):
        j, q = series.index(s), ("employment", "participation").index(m); lim = st["series"][s]["limit without signal"][m]; use = sure[:, :, j, q].astype(bool) & (np.abs(phi[:, :, j, q]) > lim); up = np.sign(phi[:, :, j, q]) * np.sign(delta[:, :, j]); use &= np.nan_to_num(up) != 0; hit = up == E.sigma(s, m)
        card = st["graph"]["cards"][f"{s}, {m}"]; share = hit[use].mean(); assert use.sum() == card["reasons"] and abs(share - card["share"]) < 1e-9, (s, use.sum(), card)
        for r, i in enumerate(rows):
            if use[:, i].sum() >= 3: M[r, k] = 100 * hit[:, i][use[:, i]].mean()
        col = DIV(1 - share); x1, y1 = node[m]; a.annotate("", (x1 - .1, y1 + (.38 if m == "employment" else .32) * (k - (2.5 if m == "employment" else 7))), (4.3, at[k]), arrowprops=dict(arrowstyle="-|>", color=col if abs(share - .5) > .12 else "#a9a7a1", lw=1 + 3.2 * use.sum() / 372, shrinkA=0, shrinkB=0))
        a.text(4.2, at[k], short[s], ha="right", va="center"); xm = 4.3 + .28 * (x1 - 4.4); ym = at[k] + .28 * (y1 + (.38 if m == "employment" else .32) * (k - (2.5 if m == "employment" else 7)) - at[k]); a.text(xm, ym, f"{100 * share:.0f}", ha="center", va="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=.6))
        if s in blocks: a.text(0, at[k] - .68, blocks[s], ha="left", va="center", fontweight="bold", fontsize=7.5)
    for m, n in (("employment", "\n\nEmployment\nmargin\n\n"), ("participation", "Participation\nmargin")): a.text(node[m][0] + .05, node[m][1], n, va="center", ha="left", bbox=dict(fc="white", ec=INK, lw=1.2, boxstyle="round,pad=.35"))
    a.text(8.25, 5.65, "Unemployment", ha="center", va="center", bbox=dict(fc="white", ec=INK, lw=1.2, boxstyle="round,pad=.35")); 
    for y0, y1 in ((4.5, 5.25), (7.5, 6.1)): a.annotate("", (8.25, y1), (8.25, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    a.set_title("(a) Signed arrows of the graph, all cities", loc="left"); b.set_facecolor("#ffffff"); [b.add_patch(plt.Rectangle((q - .5, p - .5), 1, 1, fc="white", ec="#b9b7b1", hatch="////", lw=0)) for p, q in zip(*np.nonzero(np.isnan(M)))]; im = b.imshow(M, cmap=DIV.reversed(), vmin=0, vmax=100, aspect="auto", interpolation="nearest"); frame(b); b.set_xticks(range(len(SIGNED)), [short[s] for s, _ in SIGNED], rotation=90, fontsize=7); b.set_title("(b) By city", loc="left")
    c = rhs.colorbar(im, ax=b, orientation="horizontal", fraction=.045, pad=.01); c.set_label("Reasons with the expected sign (%)"); c.set_ticks([0, 50, 100]); c.outline.set_visible(False); save(f, "reasons-on-graph")
    print("cells with fewer than 3 reasons", int(np.isnan(M).sum())); [print(s, m, "cities at or above 50:", int((M[:, k] >= 50).sum()), "of", int((~np.isnan(M[:, k])).sum()), "range", np.nanmin(M[:, k]).round(0), np.nanmax(M[:, k]).round(0)) for k, (s, m) in enumerate(SIGNED)]


relevance(); phases(); graph()
