"""Figure of the local biplot of the divided reasons and its relation with the usual state of each city.
Usage: python -I so3_fig_biplot.py <ulbiplot dir> <biplot.npz> <panel.csv> <figure without extension> <out.json>"""
import csv, json, sys; sys.path.insert(0, sys.argv[1]); import numpy as np, ulbiplot as U
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, SOFT, BLUE, RED = "#1f1f1e", "#8a8984", "#2a78d6", "#eb6834"; C = ["#3B8C6E", "#8A62A8"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
S = ["Employment history", "Participation history", "Local structure", "Permits", "Demand, prices, money", "Taxes", "Graduates"]; N = [f"{g}|{m}" for g in S for m in "EP"]
d = np.load(sys.argv[2]); X, Z, lab, city, when, names = (d[k] for k in ("X", "Z", "labels", "city", "when", "cities"))
P = {(r["city"], r["quarter"]): (float(r["employment"]), float(r["participation"])) for r in csv.DictReader(open(sys.argv[3]))}
def distance(c, q):
    past = [P[(c, f"{y}{q[4:]}")] for y in range(2007, int(q[:4])) if y not in (2020, 2021)]
    return np.array(P[(c, q)]) - np.mean(past, axis=0) if len(past) >= 5 else np.full(2, np.nan)
D = np.array([distance(names[c], w) for c, w in zip(city, when)]); ok = ~np.isnan(D).any(1); L = U.local_biplots(X, Z, lab, N); years = np.array([w[:4] for w in when]); ys = sorted(set(years))
out = {"with a usual state": int(ok.sum()), "distance to the usual state by cluster (employment, participation)": {str(k): D[ok & (lab == k)].mean(0).round(2).tolist() for k in (0, 1)}, "share of cases with employment above the usual state": {str(k): round(float((D[ok & (lab == k), 0] > 0).mean()), 3) for k in (0, 1)},
       "distance without 2020 and 2021": {str(k): D[ok & (lab == k) & ~np.isin(years, ["2020", "2021"])].mean(0).round(2).tolist() for k in (0, 1)}, "parts without 2020 and 2021 (employment history E, participation history P)": {str(k): X[(lab == k) & ~np.isin(years, ["2020", "2021"])].mean(0)[[0, 3]].round(2).tolist() for k in (0, 1)},
       "correlation of the employment history part with the employment distance": round(float(np.corrcoef(X[ok, 0], D[ok, 0])[0, 1]), 3), "correlation of the participation history part with the participation distance": round(float(np.corrcoef(X[ok, 3], D[ok, 1])[0, 1]), 3),
       "share of cluster 0 by year": {y: round(float((lab[years == y] == 0).mean()), 3) for y in ys}, "leading": {str(k): L[k]["leading"] for k in L}, "relevance of the leading": {str(k): sorted(L[k]["ranking"].round(3).tolist(), reverse=True)[:4] for k in L}}
json.dump(out, open(sys.argv[5], "w"), indent=1); print(json.dumps(out, indent=1))
f, (a, b, c) = plt.subplots(1, 3, figsize=(6.6, 3.1), width_ratios=(1, 1.35, 1), layout="constrained")
for k in (0, 1):
    a.scatter(*Z[lab == k].T, s=3, color=C[k], alpha=.35, lw=0, rasterized=True)
span = np.ptp(Z, axis=0).max()
for k in (0, 1):
    top = np.argsort(-L[k]["ranking"])[:2]; A = L[k]["arrows"]; scale = .2 * span / np.linalg.norm(A[top], axis=1).max()
    for i in top:
        p, q = L[k]["centre"], L[k]["centre"] + scale * A[i]; col = BLUE if N[i].endswith("E") else RED
        a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, shrinkA=0, shrinkB=0))
        u = (q - p) / np.linalg.norm(q - p); w = q + .055 * span * u
        a.text(*w, "E" if col == BLUE else "P", fontsize=8, fontweight="bold", ha="center", va="center", color=INK, bbox=dict(fc="white", ec=col, lw=.8, boxstyle="circle,pad=.12"))
a.set_xticks([]); a.set_yticks([]); a.set_xlabel("Layout, first axis"); a.set_ylabel("Layout, second axis"); a.set_title("(a) Cases by their 14 parts", loc="left")
y = np.arange(7); h = .19
for k in (0, 1):
    m = X[lab == k].mean(0)
    for j, col in ((0, BLUE), (1, RED)): b.barh(y + (2 * k + j - 1.5) * h, m[j::2], h * .9, color=col, alpha=1 if k == 0 else .45, hatch=None if k == 0 else "////", edgecolor="white", lw=.3)
b.axvline(0, color=SOFT, lw=.8); b.set_yticks(y, ["Employment\nhistory", "Participation\nhistory", "Local structure", "Permits", "Demand, prices\nand money", "Taxes", "Graduates"]); b.invert_yaxis(); b.set_xlabel("Mean part (points)\nblue: employment, orange: participation"); b.set_title("(b) Parts by group", loc="left")
for s, o, n in ((.95, 0, "First group"), (.45, 1, "Second group")): b.barh([0], [0], color=SOFT, alpha=s, hatch=None if o == 0 else "////", edgecolor="white", label=n)
b.legend(frameon=False, loc="lower right", handlelength=1.2, bbox_to_anchor=(1.03, -.02))
b.set_xlim(-1, 1.3)
for k in (0, 1):
    m = ok & (lab == k); c.scatter(*D[m].T, s=3, color=C[k], alpha=.3, lw=0, rasterized=True)
for k in (0, 1): c.plot(*D[ok & (lab == k)].mean(0), "o", ms=8, mfc=C[k], mec="white", mew=1.2, label=("First group", "Second group")[k])
c.axhline(0, color=SOFT, lw=.7, zorder=0); c.axvline(0, color=SOFT, lw=.7, zorder=0); c.set_xlabel("Employment, distance\nto the usual state"); c.set_ylabel("Participation, distance"); c.set_title("(c) State of the city", loc="left"); c.legend(loc="lower right", handletextpad=.2, borderpad=.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
for x in (a, b, c): x.spines[["top", "right"]].set_visible(False)
f.savefig(sys.argv[4] + ".pdf", dpi=300); f.savefig(sys.argv[4] + ".png", dpi=170)
