"""Figures of the contributions: margin named (E2), direction of the reasons (E3), reports (E4), payroll cut by year (E5), people and groups (E6), regions, return, energy and growth (E7).

Run from the workspace: python scripts/analysis/so3_fig_reasons.py OUT_FOLDER
Everything is read from stored results. For E4 the stored figures are recalculated from the stored answers, to add the share of each side and the years, and the
script stops if they differ from e4.json. Only aggregates are written: no passage of a report. Drawn at the width of the text (6.3 in), so sizes print as set."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
W, OUT = Path(__file__).resolve().parents[2], Path(sys.argv[1])
sys.path.insert(0, str(W / "src"))
from City_Margins_Benchmark import documents as D
B = W / "City-Margins/Results"
R, E4 = B / "real-2026-r3", Path.home() / ".cache/so3-sources/e4"
load = lambda f: json.loads(Path(f).read_text())
INK, SOFT, GRID, BLUE, ORANGE = "#1f1f1e", "#8a8984", "#e6e5e0", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "serif", "axes.edgecolor": SOFT,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def save(f, name):
    f.savefig(OUT / f"{name}.pdf"); f.savefig(OUT / f"{name}.png", dpi=200); plt.close(f)


def bare(a, title, x=None, rows=None, zero=None):
    """Horizontal panel: rows from top to bottom, vertical grid, no frame but the lower axis."""
    a.set_title(title, loc="left"); a.set_axisbelow(True); a.grid(axis="x", color=GRID, lw=.5)
    a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(axis="y", length=0)
    if x: a.set_xlabel(x)
    if rows is not None: a.set_yticks(range(len(rows)), rows); a.set_ylim(len(rows) - .5, -.5)
    if zero is not None: a.axvline(zero, color=INK, lw=.7)


def whisker(a, y, mid, low, high, color=BLUE, mark="o", face=None):
    a.plot([low, high], [y, y], color=color, lw=1.6, solid_capstyle="round")
    a.plot(mid, y, mark, color=color, ms=5, mec="white" if face is None else color, mew=.7 if face is None else 1.1, mfc=color if face is None else face)


def number(p): return "<0.001" if p < .001 else f"{p:.3f}"


def margin_named():
    s, more = load(R / "scores.json")["main"]["E2"], load(R / "scores.json")["main"]["E2, at least 2 points"]
    refs = {"city mean": "City mean", "seasonal mean": "Seasonal mean", "same quarter, last year": "Same quarter, last year", "last four quarters, with season": "Last four quarters, with season"}
    f, (a, b) = plt.subplots(1, 2, figsize=(6.3, 1.95), constrained_layout=True, width_ratios=(1, 1.15), sharey=True)
    bare(a, "(a) Dominant margin named", "Share of cases (%)", ["FORCE-Col forecast", *refs.values()])
    for i, k in enumerate(("forecaster", *refs)):
        v, w = 100 * s["share"][k], 100 * more["share"][k]
        a.plot(w, i, "o", ms=5, mfc="white", mec=SOFT, mew=1.1); a.plot(v, i, "o", ms=6, color=BLUE if i == 0 else SOFT, mec="white", mew=.7)
        a.text(74.5, i, f"{v:.1f}", ha="right", va="center")
    a.set_xlim(52, 75); a.set_xticks([55, 60, 65, 70])
    bare(b, "(b) FORCE-Col forecast minus reference", "Difference (percentage points)", None, 0)
    for i, k in enumerate(refs, 1):
        t = s["tests"][k]; whisker(b, i, 100 * t["mean"], 100 * t["bound"], 100 * t["other bound"])
        b.text(20, i, f"{100 * t['mean']:.1f}", ha="right", va="center"); b.text(27, i, number(t["p"]), ha="right", va="center")
    b.text(33, 0, "$p$-value", ha="right", va="center"); b.set_xlim(-3, 27.5); b.set_xticks([0, 5, 10, 15]); b.tick_params(labelleft=False)
    save(f, "margin-named")


def reason_direction():
    s, two = load(R / "scores.json")["main"]["E3"], load(R / "second-scores.json")
    toy = load(R.parent / "synthetic-v04-r3/signal/scores.json")["main"]["E3"]
    checks = load(R / "scores.json")["main"]["E3, checks of the explanation"]
    f = plt.figure(figsize=(6.3, 6.5), constrained_layout=True)
    left, right = f.subfigures(1, 2, width_ratios=(1, 1.02))
    a, c = left.subplots(2, 1, height_ratios=(5, 3.6))
    names = {"divided": "Divided reason", "undivided": "Undivided reason", "same input, divided": "Same input, divided", "one reason, opposite sign": "One reason, opposite signs", "forecast margin": "Sign of the forecast"}
    bare(a, "(a) Right direction", "Share of confirmed cases (%)", list(names.values()))
    a.axvline(50, color=INK, lw=.7, ls=(0, (3, 2)))
    for i, k in enumerate(names):
        v = 100 * s["agreement"][k]; a.plot(v, i, "o", ms=6, color=BLUE if i == 0 else SOFT, mec="white", mew=.7); a.text(64.6, i, f"{v:.1f}", ha="right", va="center")
    a.set_xlim(46, 65); a.set_xticks([50, 55, 60])
    one = checks["same leading block with one past origin"]
    rows = {"One past origin alone": 50 * (one["employment"] + one["participation"]), "Without the growth sign": 100 * two["PTAH"]["same leading group"], "PSANH network": 100 * two["PSANH network"]["same leading group"]}
    bare(c, "(c) Same leading test group", "Share of cases (%)", list(rows))
    for i, v in enumerate(rows.values()): c.barh(i, v, .5, color=SOFT); c.text(v + 2, i, f"{v:.1f}", va="center")
    c.set_xlim(0, 118); c.set_xticks([0, 50, 100])
    b = right.subplots()
    group = [("Main reasons", s["tests"], BLUE, None), ("With 2020 and 2021", load(R / "scores.json")["with 2020 and 2021"]["E3"]["tests"], BLUE, "white"), ("Without the growth sign", two["PTAH"]["this one"]["tests"], BLUE, "white"), ("PSANH network", two["PSANH network"]["this one"]["tests"], BLUE, "white"), ("Synthetic panel", toy["tests"], ORANGE, "white")]
    rows, y = [], 0
    for title, t, color, face in group:
        rows.append((y, title, True)); y += 1
        get = [("Minus undivided", t["undivided"]), ("Minus opposite signs", t["one reason, opposite sign"]), ("Minus forecast sign", t["forecast margin"])]
        if title == "Main reasons": get.insert(2, ("Minus same input", t["same input, divided"]))
        if color == ORANGE or title == "With 2020 and 2021": del get[2]
        for label, v in get:
            whisker(b, y, 100 * v["mean"], 100 * v["bound"], 100 * v["other bound"], color if label in ("Minus undivided", "Minus opposite signs") else SOFT, "o", face)
            b.text(20.5, y, f"{100 * v['mean']:.1f}".replace("-", "−").replace("−0.0", "0.0"), ha="right", va="center"); b.text(33, y, number(v["p"]), ha="right", va="center"); rows.append((y, label, False)); y += 1
    bare(b, "(b) Divided minus others", "Difference (points)", None, 0)
    b.set_yticks([r[0] for r in rows], [r[1] for r in rows]); b.set_ylim(y - .5, -.5)
    for lab, r in zip(b.get_yticklabels(), rows): lab.set_fontweight("bold" if r[2] else "normal")
    b.text(33, 0, "$p$-value", ha="right", va="center"); b.set_xlim(-17, 33.5); b.set_xticks([-15, -5, 0, 5])
    save(f, "reason-direction")


def report_agreement():
    stored, texts = load(E4 / "e4.json"), D.load(Path.home() / ".cache/so3-sources/icer-text")
    cases = [c for c in load(E4 / "cases.json") if not c["decoy"]]
    answers = {m: D.read_answers(E4, m)[0] for m in D.READERS}
    moved = {tuple(r[:3]): r[3] for r in load(E4 / "moves.json")}
    asked = {(r["city"], r["year"], r["input"]) for r in stored["grades"]["rows"]}
    each, voted = {m: {} for m in answers}, {}
    for c in cases:
        reads = {m: D.checked(texts[c["report"]], a[c["id"]], c["year"]) for m, a in answers.items()}
        for m, r in reads.items(): each[m] |= {(c["city"], c["year"], v): x for v, x in r.items()}
        voted |= {(c["city"], c["year"], v): x for v, x in D.vote(list(reads.values())).items()}

    def sides(rows, year=None):
        stated = D.statements(rows); gain = {k: v for k, v in D.advantage(stated, moved).items() if k in asked and year in (None, k[1])}
        by = lambda v: float(np.mean([np.mean([v[k] for k in v if k[0] == c]) for c in sorted({k[0] for k in v})]))
        own = {k: float(stated[k] == moved[k]) for k in gain}
        t = D.compare(gain); low, high, p = D.signs(list(t["by city"].values()))
        return {"cases": len(gain), "own": by(own), "others": by({k: own[k] - gain[k] for k in gain}), "mean": t["mean"], "lower": low, "upper": high, "p": p}

    label = {"claude-opus-5-6": "Claude Opus 5.6", "gpt-6.3-astra": "GPT-6.3 Astra", "gemini-helium-medium": "Gemini Helium"}
    rows = {"Two of three readers": sides(voted)} | {str(y): sides(voted, y) for y in (2013, 2014, 2015)} | {label[m]: sides(each[m]) for m in D.READERS}
    for k, v in ({"Two of three readers": stored["h3"]} | {label[m]: stored["h3, each reader"][m] for m in D.READERS}).items():
        assert rows[k]["cases"] == v["cases"] and all(abs(rows[k][x] - v[x]) < 1e-9 for x in ("mean", "lower", "upper", "p")), k
    print(json.dumps(rows, indent=1))
    f, (a, b, c) = plt.subplots(1, 3, figsize=(6.3, 2.5), constrained_layout=True, width_ratios=(1.1, .95, .75))
    bare(a, "(a) Agreement", "Statements (%)", [f"{k} ({v['cases']})" for k, v in rows.items()])
    bare(b, "(b) Difference", "Points", [""] * len(rows), 0)
    for i, v in enumerate(rows.values()):
        a.plot([100 * v["others"], 100 * v["own"]], [i, i], color=GRID, lw=2, zorder=1)
        a.plot(100 * v["others"], i, "s", ms=5, color=ORANGE, mec="white", mew=.7, label="Other cities" if i == 0 else None); a.plot(100 * v["own"], i, "o", ms=6, color=BLUE, mec="white", mew=.7, label="Own city" if i == 0 else None)
        whisker(b, i, 100 * v["mean"], 100 * v["lower"], 100 * v["upper"]); b.text(47, i, f"{100 * v['mean']:.1f}", ha="right", va="center")
    a.set_xlim(45, 90); a.set_xticks([50, 60, 70, 80]); b.set_xlim(0, 48); b.set_xticks([0, 10, 20, 30])
    f.legend(*a.get_legend_handles_labels(), loc="outside lower left", ncols=2, frameon=False, handletextpad=.3)
    k = stored["causes"]; name = {"participation": "Participation", "employment": "Employment", "unemployment": "Unemployment", "inflation": "Inflation", "building": "Building"}
    bars = [(f"All ({k['name a cause']} of {k['passages']})", 100 * k["name a cause"] / k["passages"])] + [(f"{n} ({k['by input'][i]['name a cause']} of {k['by input'][i]['passages']})", 100 * k["by input"][i]["name a cause"] / k["by input"][i]["passages"]) for i, n in name.items()]
    bare(c, "(c) Causes", "Passages (%)", [x[0] for x in bars])
    c.barh(range(len(bars)), [x[1] for x in bars], .5, color=[BLUE] + [SOFT] * 5); c.set_xlim(0, 30); c.set_xticks([0, 10, 20, 30])
    save(f, "report-agreement")


def effect_payroll():
    r = load(B / "real-2026/effects/payroll.json")["payroll"]["by year"]
    f, axes = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True, constrained_layout=True)
    for a, (k, title) in zip(axes, (("rate", "(a) Unemployment rate"), ("employment", "(b) Employment margin"), ("participation", "(c) Participation margin"))):
        a.axhline(0, color=INK, lw=.7)
        for y, v in r.items():
            c, m = (BLUE, "o") if v["main window"] else (SOFT, "s")
            a.plot([int(y)] * 2, [v[k]["low"], v[k]["high"]], color=c, lw=1.6, solid_capstyle="round"); a.plot(int(y), v[k]["estimate"], m, color=c, ms=4.5, mec="white", mew=.7)
        a.set_title(title, loc="left"); a.set_xticks([2013, 2017, 2021, 2025]); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Effect against 2012 (points)")
    axes[0].legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", ms=4.5, label="2013 to 2015"), plt.Line2D([], [], color=SOFT, marker="s", ms=4.5, label="Later years")], frameon=False, loc="upper left")
    save(f, "effect-payroll")


def groups_behind_change():
    t = load(R / "figures/people-figures.json")
    periods = {"Before the shocks": "Before the\nshocks", "Payroll cut": "Payroll cut", "Migration": "Migration", "Pandemic": "Pandemic", "Recent": "Recent"}
    names = ["Men", "Women", "15 to 24", "25 to 54", "55 and over", "Up to upper secondary", "After upper secondary"]; at = np.array([0, 1, 2.5, 3.5, 4.5, 6, 7])
    f, axes = plt.subplots(2, 5, figsize=(6.3, 3.7), sharex=True, sharey=True, constrained_layout=True)
    for j, (k, title) in enumerate(periods.items()):
        for i in range(2):
            a, m = axes[i, j], np.array(t[k])[i]
            a.barh(at - .19, m[0], .36, color=BLUE, label="Behavior"); a.barh(at + .19, m[1], .36, color=ORANGE, label="Composition")
            a.axvline(0, color=INK, lw=.7); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True); a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(axis="y", length=0)
            if i == 0: a.set_title(title, loc="left")
    axes[0, 0].set_yticks(at, names); axes[0, 0].invert_yaxis(); axes[0, 0].set_xticks([-2, 0, 2])
    axes[0, 0].set_ylabel("Employment margin"); axes[1, 0].set_ylabel("Participation margin")
    f.supxlabel("Yearly change of the unemployment rate (points)", fontsize=8)
    f.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False)
    save(f, "groups-behind-change")


def people():
    c, e, late = load(R / "people/compare.json")["differences with the reference"], {}, load(R / "people/later.json")["error"]
    for k in ("gates", "groups", "table"): e |= load(R / f"people/judge-{k}.json")["error"]
    rows = {"reference": "Without data on people", "name": "City name as control", "groups": "Rates of groups", "gates": "Traits through gates", "table-trees": "Smoothed by trees", "table-tabnet": "Smoothed by TabNet", "table-transformer": "Smoothed by transformer"}
    f, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.75), constrained_layout=True, width_ratios=(1.35, 1))
    bare(a, "(a) Error with data on people", "Difference in error (points)", ["", *rows.values()]); a.plot([0, 0], [.5, 7.5], color=INK, lw=.7)
    for x, y in ((.079, "2013–\n2019"), (.118, "2022–\n2026")): a.text(x, 0, y, ha="right", va="center", linespacing=.95)
    for i, k in enumerate(rows, 1):
        if k in c: whisker(a, i, c[k]["mean"], c[k]["low"], c[k]["high"], BLUE if k == "gates" else SOFT)
        a.text(.079, i, f"{e[k]:.3f}", ha="right", va="center"); a.text(.118, i, f"{late[k]:.3f}" if k in late else "–", ha="right", va="center")
    a.set_xlim(-.026, .119); a.set_xticks([-.02, 0, .02, .04], ["−.02", "0", ".02", ".04"])
    t, y, ticks = load(R / "figures/people-figures.json"), 0, []
    for k in ("Trees", "TabNet", "Transformer"):
        ticks.append((y, k, True)); y += 1
        for name, row in zip(("Employed", "Unemployed", "Inactive"), t[k]):
            for j, v in enumerate(row):
                b.add_patch(plt.Rectangle((j - .48, y - .46), .96, .92, fc=plt.cm.Blues(.05 + .75 * v / 100), lw=0)); b.text(j, y, f"{v:.1f}", ha="center", va="center", color="white" if v > 70 else INK)
            ticks.append((y, name, False)); y += 1
    b.set_title("(b) State of persons", loc="left"); b.set_xlim(-.5, 2.5); b.set_ylim(y - .5, -.5); b.spines[:].set_visible(False); b.tick_params(length=0)
    b.set_xticks(range(3), ["Empl.", "Unempl.", "Inact."]); b.set_xlabel("Predicted state (%)"); b.set_yticks([x[0] for x in ticks], [x[1] for x in ticks])
    for lab, x in zip(b.get_yticklabels(), ticks): lab.set_fontweight("bold" if x[2] else "normal")
    save(f, "people-data")


def regions():
    """Shares of the movement, return and energy: supplement."""
    r = load(R / "readings/readings.json")
    f = plt.figure(figsize=(6.3, 4.9), constrained_layout=True)
    left, right = f.subfigures(1, 2, width_ratios=(1, 1.08))
    b, y, ticks = left.subplots(), 0, []
    for p, name in (("before the shocks", "Before the shocks"), ("payroll cut", "Payroll cut"), ("migration", "Migration"), ("pandemic", "Pandemic"), ("recent", "Recent")):
        ticks.append((y, name, True)); y += 1
        for k, n in (("unemployment", "Unemployment"), ("employment margin", "Employment"), ("participation margin", "Participation")):
            v = r["regions"][p][k]; b.plot(100 * v["common"], y - .16, "s", ms=5, color=ORANGE, mec="white", mew=.7); b.plot(100 * v["region"], y + .12, "o", ms=6, color=BLUE, mec="white", mew=.7)
            b.plot(100 * v["random groups, 95th percentile"], y, "|", ms=9, mew=1.6, color=INK); ticks.append((y, n, False)); y += 1
    bare(b, "(a) Movement shared by cities", "Share of the movement (%)"); b.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); b.set_ylim(y - .5, -.5); b.set_xlim(0, 100)
    for lab, t in zip(b.get_yticklabels(), ticks): lab.set_fontweight("bold" if t[2] else "normal")
    b.legend(handles=[plt.Line2D([], [], ls="", marker="s", color=ORANGE, ms=5, label="Common"), plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=6, label="Region"), plt.Line2D([], [], ls="", marker="|", color=INK, ms=9, mew=1.6, label="Chance, 95%")], loc="upper right", frameon=False, handletextpad=.2)
    d, e = right.subplots(2, 1, height_ratios=(6, 7))
    fits = [("observed, whole line", "Observed, all"), ("observed, migration", "Observed, migration"), ("observed, recent", "Observed, recent"), ("forecast, whole line", "Forecast, all"), ("forecast, migration", "Forecast, migration"), ("forecast, recent", "Forecast, recent")]
    bare(d, "(b) Return to the usual state", "Decay by quarter", [x[1] for x in fits])
    for i, (k, _) in enumerate(fits):
        v = r["plane"][k]; d.plot(v["decay"], i, "o", ms=6, color=BLUE, mec="white", mew=.7); d.plot(v["walks, common part"]["decay, 95th percentile"], i, "|", ms=9, mew=1.6, color=INK)
    d.set_xlim(0, .2)
    name = {"employment history": "Employment history", "participation history": "Participation history", "local structure": "Local structure", "permits": "Building permits", "demand, prices and money": "Demand, prices, money", "taxes": "Taxes", "graduates": "Graduates"}
    bare(e, "(c) Energy by input group", "Mean energy added or removed", list(name.values()), 0)
    for i, k in enumerate(name):
        t = [x for x in r["energy"]["table"] if x["block"] == k]; n = sum(x["cases"] for x in t)
        up, down = (sum(x["cases"] * x[z] for x in t) / n for z in ("energy added", "energy removed")); print(k, n, round(up, 3), round(down, 3))
        e.barh(i, up, .55, color=ORANGE); e.barh(i, down, .55, color=BLUE)
    save(f, "regions-return-energy")


def phases():
    """Phase plane of four cities, without the regions and the return, which are in the supplement."""
    r = load(R / "readings/readings.json"); f, g = plt.subplots(figsize=(4.3, 3.9), constrained_layout=True)
    paths = load(R / "restored/readings.json")["plane and phases"]["paths of the four cities"]
    A = np.array(r["plane"]["observed, whole line"]["A"]); top = 2.6; s = np.linspace(-2.3, 2.3, 8); gx, gy = np.meshgrid(s, s)
    step = np.einsum("ij,jkl->ikl", A - np.eye(2) if A.trace() > 1 else A, np.stack([gx, gy]))
    g.quiver(gx, gy, *step, color=SOFT, alpha=.75, width=.005, scale=5, zorder=1)
    shown = {"Bogota": ("Bogotá", BLUE), "Cucuta": ("Cúcuta", ORANGE), "Quibdo": ("Quibdó", "#3B8C6E"), "Manizales": ("Manizales", "#8A62A8")}
    for k, (name_, color) in shown.items():
        x = np.array([q["state"] for q in paths[k]["recent"]["observed"]]); print(k, len(x), np.abs(x).max().round(2))
        x = np.array([x[i:i + 4].mean(0) for i in range(len(x) - 3)])
        g.plot(*x.T, color=color, lw=1.2, zorder=3); g.plot(*x[0], "o", ms=4.2, mfc="white", mec=color, mew=1.1, zorder=4); g.plot(*x[-1], "s", ms=4.2, color=color, zorder=4, label=name_)
    g.axhline(0, color=INK, lw=.6, zorder=2); g.axvline(0, color=INK, lw=.6, zorder=2); g.set_xlim(-2.4, 2); g.set_ylim(-2.4, 2)
    for x, y, w, ha in ((-2.3, 1.8, "Search\nwithout jobs", "left"), (1.9, 1.8, "Expansion\nwith entry", "right"), (-2.3, -2.3, "Contraction with exit", "left"), (1.9, -2.3, "Employment\nwith exit", "right")): g.text(x, y, w, ha=ha, va="top" if y > 0 else "bottom", fontsize=7.5, style="italic", bbox=dict(fc="white", ec="none", pad=1), zorder=5)
    g.set_title("Phase plane, 2022 to 2026", loc="left"); g.set_xlabel("Employment, distance (s.d.)"); g.set_ylabel("Participation, distance (s.d.)"); g.spines[["top", "right"]].set_visible(False)
    f.legend(*g.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, handletextpad=.1, columnspacing=.8)
    save(f, "regions-and-phases")


if __name__ == "__main__":
    for draw in (margin_named, reason_direction, report_agreement, effect_payroll, groups_behind_change, people, regions, phases): draw()
