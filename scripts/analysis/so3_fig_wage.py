"""Figure of E8: slope of the yearly change on the bite against the rise of the decree, by outcome. Usage: so3_fig_wage.py effect.json OUT.pdf"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open(sys.argv[1])); S = r["slope on the bite by year, between quartiles"]; L = r["2026, three quarters, described"]
OFF = {("participation margin", "2009"): (4, -8), ("unemployment", "2024"): (-7, -11), ("unemployment", "2023"): (-8, -12), ("unemployment", "2025"): (-10, 6), ("employment margin", "2022"): (4, -8)}   # labels that would touch a line or another dot
INK, SOFT = "#1f1f1e", "#8a8984"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
f, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True, constrained_layout=True)
for a, k, title in zip(axes, ("unemployment", "employment margin", "participation margin"), ("(a) Unemployment", "(b) Employment margin", "(c) Participation margin")):
    a.axhline(0, color=INK, lw=.7)
    x, y = [v["rise"] for v in S.values()], [v[k] for v in S.values()]
    a.plot(x, y, "o", color="#2a78d6", ms=5, mec="white", mew=.7, alpha=.75)
    a.plot(L["rise"], L[k], "o", mfc="white", mec=SOFT, mew=1.2, ms=5)
    for n, v in S.items():
        if n in ("2009", "2022", "2023", "2024", "2025"): a.annotate(n, (v["rise"], v[k]), xytext=OFF.get((k, n), (4, 4)), textcoords="offset points", fontsize=6.5)
    a.annotate("2026", (L["rise"], L[k]), xytext=(-8, 5), textcoords="offset points", fontsize=6.5, color="#5f5e5a")
    a.set_title(title, fontsize=8.5, loc="left"); a.set_xlabel("Rise of the minimum wage (%)"); a.set_xlim(2, 25); a.set_ylim(-2.1, 2.5)
    a.grid(axis="y", color="#e6e5e0", lw=.5); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Change, upper minus lower\nquartile of the bite (points)")
f.savefig(sys.argv[2]); f.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=170)
for y, v in S.items(): print(y, {a: round(b, 2) for a, b in v.items()})
print({k: round(max(v[k] for v in r["each year out"].values()), 2) for k in ("unemployment", "employment margin", "participation margin")}, {k: round(min(v[k] for v in r["each year out"].values()), 2) for k in ("unemployment", "employment margin", "participation margin")})
print({k: (round(min(v[k] for v in r["each city out"].values()), 2), round(max(v[k] for v in r["each city out"].values()), 2)) for k in ("unemployment", "employment margin", "participation margin")})
