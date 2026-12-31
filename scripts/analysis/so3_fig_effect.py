"""Figure of E5: effect of the payroll cut by year in each margin. Usage: so3_fig_effect.py payroll.json OUT.pdf"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open(sys.argv[1]))["payroll"]["by year"]
MAIN, INK, SOFT = range(2013, 2016), "#1f1f1e", "#8a8984"   # outcome of 2015 against 2012; later years are read apart
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
f, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True, constrained_layout=True)
for a, (k, title) in zip(axes, (("employment", "Employment margin"), ("participation", "Participation margin"), ("rate", "Unemployment rate"))):
    a.axhline(0, color=INK, lw=.7)
    for y, v in r.items():
        c, m = ("#2a78d6", "o") if int(y) in MAIN else (SOFT, "s")
        a.plot([int(y)] * 2, [v[k]["low"], v[k]["high"]], color=c, lw=1.6, solid_capstyle="round")
        a.plot(int(y), v[k]["estimate"], m, color=c, ms=4.5, mec="white", mew=.7)
    a.set_title(title, fontsize=8.5, loc="left"); a.set_xticks([2013, 2016, 2019, 2022, 2025]); a.grid(axis="y", color="#e6e5e0", lw=.5); a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Effect against 2012 (points)")
axes[2].legend(handles=[plt.Line2D([], [], color="#2a78d6", marker="o", ms=4.5, label="Main window"), plt.Line2D([], [], color=SOFT, marker="s", ms=4.5, label="Later years")], frameon=False, fontsize=7, loc="upper left")
f.savefig(sys.argv[2]); f.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=170)
print({y: [round(v["rate"][x], 2) for x in ("estimate", "low", "high")] for y, v in r.items()})
