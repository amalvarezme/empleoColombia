"""Figure of the local biplot of the divided reasons and its relation with the usual state of each city.
Usage: python -I so3_fig_biplot.py <ulbiplot dir> <biplot.npz> <panel.csv> <figure without extension> <out.json>"""
import csv, json, sys; sys.path.insert(0, sys.argv[1]); import numpy as np, ulbiplot as U
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
INK, SOFT, BLUE, RED = "#1f1f1e", "#8a8984", "#2a78d6", "#eb6834"; C = ["#3B8C6E", "#8A62A8"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
S = ["Employment history", "Participation history", "Demand and prices", "Economic policy", "Structure, institutions", "Education"]; N = [f"{g}|{m}" for g in S for m in "EP"]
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
f, (a, b) = plt.subplots(2, 1, figsize=(6.6, 5.7), height_ratios=(1.55, 1), layout="constrained"); s_, c = plt.subplots(figsize=(3.4, 3), layout="constrained")  # the state of the city goes to the supplement
for k in (0, 1):
    a.scatter(*Z[lab == k].T, s=4, color=C[k], alpha=.3, lw=0, rasterized=True)
span = np.ptp(Z, axis=0).max()
for k in (0, 1):
    top = np.argsort(-L[k]["ranking"])[:2]; A = L[k]["arrows"]; scale = .095 * span / np.linalg.norm(A[top], axis=1).max()
    for i in top:
        p, q = L[k]["centre"], L[k]["centre"] + scale * A[i]; col = BLUE if N[i].endswith("E") else RED
        a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, shrinkA=0, shrinkB=0), zorder=3)
        u = (q - p) / np.linalg.norm(q - p); w = q + .03 * span * u
        a.text(*w, "E" if col == BLUE else "P", fontsize=8, fontweight="bold", ha="center", va="center", zorder=8, color=INK, bbox=dict(fc="white", ec=col, lw=.8, boxstyle="circle,pad=.12"))
ABB = {"Bogota": "Bogotá", "Cucuta": "Cúcuta", "Ibague": "Ibagué", "Medellin": "Medellín", "Monteria": "Montería", "Popayan": "Popayán", "Quibdo": "Quibdó"}; last = when == when[-1]; texts = []
for i in np.where(last)[0]:
    a.plot(*Z[i], "o", ms=5, mfc=C[lab[i]], mec=INK, mew=.8, zorder=5); n = str(names[city[i]])
    texts.append(a.annotate(ABB.get(n, n), Z[i], xytext=(4, 3), textcoords="offset points", fontsize=7.5, zorder=6, path_effects=[pe.withStroke(linewidth=2, foreground="white")]))
[a.text(Z[lab == k][:, 0].mean(), Z[:, 1].min() - .045 * span, ("First group", "Second group")[k], color=C[k], ha="center", va="center", fontweight="bold") for k in (0, 1)]; a.set_ylim(Z[:, 1].min() - .08 * span, None); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("Layout, first axis"); a.set_ylabel("Layout, second axis"); a.set_title("(a) Cases by their 12 parts", loc="left")
y = np.arange(6); h = .19
for k in (0, 1):
    m = X[lab == k].mean(0)
    for j, col in ((0, BLUE), (1, RED)): b.barh(y + (2 * k + j - 1.5) * h, m[j::2], h * .9, color=col, alpha=1 if k == 0 else .45, hatch=None if k == 0 else "////", edgecolor="white", lw=.3)
b.axvline(0, color=SOFT, lw=.8); b.set_yticks(y, S); b.invert_yaxis(); b.set_xlabel("Mean part (points)\nblue: employment, orange: participation"); b.set_title("(b) Mean parts by block", loc="left")
for s, o, n in ((.95, 0, "First group"), (.45, 1, "Second group")): b.barh([0], [0], color=SOFT, alpha=s, hatch=None if o == 0 else "////", edgecolor="white", label=n)
b.legend(frameon=False, loc="lower right", handlelength=1.2, bbox_to_anchor=(1, -.02))
b.set_xlim(-1, 1.3)
for k in (0, 1):
    m = ok & (lab == k); c.scatter(*D[m].T, s=3, color=C[k], alpha=.3, lw=0, rasterized=True)
for k in (0, 1): c.plot(*D[ok & (lab == k)].mean(0), "o", ms=8, mfc=C[k], mec="white", mew=1.2, label=("First group", "Second group")[k])
c.axhline(0, color=SOFT, lw=.7, zorder=0); c.axvline(0, color=SOFT, lw=.7, zorder=0); c.set_xlabel("Employment, distance\nto the usual state"); c.set_ylabel("Participation, distance"); c.legend(loc="lower right", handletextpad=.2, borderpad=.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
for x in (a, b, c): x.spines[["top", "right"]].set_visible(False)


def spread(texts):
    """Each label goes to the free place around its point that covers the least of the other labels, points, letters and arrows; three rounds."""
    f.canvas.draw(); f.set_layout_engine("none"); r = f.canvas.get_renderer(); px = f.dpi / 72; dots = a.transData.transform([t.xy for t in texts])
    fixed = [np.array([*(p - 4 * px), *(p + 4 * px)]) for p in dots] + [np.array(t.get_window_extent(r).extents) for t in a.texts if t not in texts and t.get_text()]
    for t in a.texts:
        if getattr(t, "arrow_patch", None) is not None:
            q, p = a.transData.transform(t.xy), a.transData.transform(t.xyann); fixed += [np.array([*(p + s * (q - p) - 2 * px), *(p + s * (q - p) + 2 * px)]) for s in np.linspace(0, 1, 12)]
    size, frame = [t.get_window_extent(r) for t in texts], a.get_window_extent(r); w, h = np.array([[b.width, b.height * .8] for b in size]).T; box = [None] * len(texts)
    cover = lambda u, v: max(0, min(u[2], v[2]) - max(u[0], v[0])) * max(0, min(u[3], v[3]) - max(u[1], v[1]))
    for _ in range(3):
        for i, t in enumerate(texts):
            best = None
            for far in (6, 10, 15, 21):
                for g in np.arange(0, 2 * np.pi, np.pi / 8):
                    e = np.array([np.cos(g), np.sin(g)]); m = dots[i] + far * px * e + e * (w[i] / 2, h[i] / 2); u = np.array([m[0] - w[i] / 2, m[1] - h[i] / 2, m[0] + w[i] / 2, m[1] + h[i] / 2])
                    out = u[0] < frame.x0 or u[2] > frame.x1 or u[1] < frame.y0 or u[3] > frame.y1
                    cost = sum(cover(u, v) for j, v in enumerate(fixed) if j != i) + 2 * sum(cover(u, v) for j, v in enumerate(box) if v is not None and j != i) + 1e6 * out + .4 * far * px
                    if best is None or cost < best[0]:
                        best = cost, u, m
            box[i] = best[1]; t.set(ha="center", va="center"); t.set_position((best[2] - dots[i]) / px); e = best[2] - dots[i]; edge = dots[i] + e * max(0, 1 - min(w[i] / 2 / max(abs(e[0]), 1e-9), h[i] / 2 / max(abs(e[1]), 1e-9))); a.plot(*a.transData.inverted().transform([dots[i], edge]).T, color=INK, lw=.5, zorder=4)
    print("labels that still cover something:", [t.get_text() for i, t in enumerate(texts) if sum(cover(box[i], v) for j, v in enumerate(box) if j != i) > 0 or sum(cover(box[i], v) for j, v in enumerate(fixed) if j != i) > 4])


spread(texts)
f.savefig(sys.argv[4] + ".pdf", dpi=300); f.savefig(sys.argv[4] + ".png", dpi=170)
s_.savefig(sys.argv[4] + "-state.pdf", dpi=300); s_.savefig(sys.argv[4] + "-state.png", dpi=170)
