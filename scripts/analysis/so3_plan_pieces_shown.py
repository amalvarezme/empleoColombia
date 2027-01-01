"""Tables and figures of so3_plan_pieces.py for the last section of the supplement. Reads only stored results.

python scripts/analysis/so3_plan_pieces_shown.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so3_restored_figures import BLUE, GREEN, INK, ORANGE, PERIODS, PURPLE, SOFT, Line2D, np, plt, save  # noqa: E402

W = Path(__file__).resolve().parents[2]
RUNS, TABLES = W / "City-Margins/Results/real-2026-r3", W / "output/supplement/tables"
L = lambda name: json.loads((RUNS / f"restored/plan-{name}.json").read_text())
ACCENT = {"Bogota": "Bogotá", "Cucuta": "Cúcuta", "Quibdo": "Quibdó", "Medellin": "Medellín", "Ibague": "Ibagué", "Monteria": "Montería", "Popayan": "Popayán"}
name_of = lambda c: ACCENT.get(c.title(), c.title())
n = lambda x, d=2: ("$-$" if round(x, d) < 0 else "") + f"{abs(x):.{d}f}"
cell = lambda e, lo, hi: f"\\shortstack{{{n(e)}\\\\{{[{n(lo)}, {n(hi)}]}}}}"


def table(name, caption, note, spec, head, body, colsep=None):
    x = [f"% Suggested caption: {caption}", f"% Suggested note: {note}", "% Source: restored/plan-*.json, scripts/analysis/so3_plan_pieces.py"] + ([f"\\setlength{{\\tabcolsep}}{{{colsep}pt}}"] if colsep else [])
    (TABLES / f"{name}.tex").write_text("\n".join([*x, f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]) + "\n")


def shares():
    R = json.loads((RUNS / "readings/readings.json").read_text())["regions"]
    names = {"before the shocks": "2007--12", "payroll cut": "2013--15", "migration": "2016--19", "pandemic": "2020--21", "recent": "2022--26"}
    body = []
    for i, (m, label) in enumerate((("unemployment", "Unemployment"), ("employment margin", "Employment margin"), ("participation margin", "Participation margin"))):
        body += ([] if not i else ["\\midrule"]) + [f"\\multicolumn{{8}}{{l}}{{\\emph{{{label}}}}} \\\\"]
        for k, y in names.items():
            v, z = R[k][m], R[k][m]["noise alone"]
            body.append(f"{y} & " + " & ".join(f"{100 * x:.0f}" for x in (v["common"], z["common"], v["region"], z["region"], v["random groups"], v["city"], z["city"])) + " \\\\")
    table("shares-against-noise", "Shares of the changes from one quarter to the next that are common to the 23 cities, to a survey region and to one city, against those that independent noise alone would give (\\%).",
          "Noise: mean of 9,999 draws of independent normal noise with the spread of each city. Random: mean share of groups of the same sizes formed at random.", "lccccccc",
          ["& \\multicolumn{2}{c}{Country} & \\multicolumn{3}{c}{Region} & \\multicolumn{2}{c}{City} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}", "Period & Data & Noise & Data & Noise & Random & Data & Noise \\\\"], body)


def persons():
    p, w = L("payroll"), L("wage")
    rows = {"Whole change": None, "Behavior of men": "behavior, men", "Behavior of women": "behavior, women", "Behavior, aged 15 to 24": "behavior, 15-24", "Behavior, aged 25 to 54": "behavior, 25-54", "Behavior, aged 55 or more": "behavior, 55+",
            "Behavior, up to upper secondary": "behavior, up to upper secondary", "Behavior, after upper secondary": "behavior, after upper secondary", "Composition, all groups": "composition, all groups"}
    body = []
    for label, k in rows.items():
        a, b = (d["parts"][k] if k else d["persons, whole change"] for d in (p, w))
        cells = [cell(a[m]["estimate"], a[m]["low"], a[m]["high"]) for m in ("employment", "participation")] + [cell(b[m]["estimate"], *b[m]["interval"]) for m in ("employment margin", "participation margin")]
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    table("persons-beside-effects", "Contrasts of the payroll cut and of the minimum wage on what each group of persons adds to a margin, in points of unemployment.",
          "95\\% interval in brackets, without a correction for several tests. Sex, age and education are three divisions of the same behavior: each one, with the composition of all the groups, adds up to the whole change.", "lcccc",
          ["& \\multicolumn{2}{c}{Payroll cut, 2012 to 2015} & \\multicolumn{2}{c}{Minimum wage, 15 yearly rises} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Part & Employment & Participation & Employment & Participation \\\\"], body)


def pandemic():
    d = L("pandemic")
    rows = [("2019 to 2020, two controls", d["effect"]["payroll and migration"]), ("2019 to 2020, no control", d["effect"]["none"]), ("False date, 2018 to 2019", d["false dates"]["false date 2018 to 2019"]), ("False date, 2017 to 2018", d["false dates"]["false date 2017 to 2018"])]
    table("pandemic-by-exposure", "Change of unemployment and of its margins between cities one quartile distance apart in their exposure to the pandemic by sector, in points.",
          "95\\% interval in brackets. The false dates carry the same two controls, the doses of the payroll cut and of migration.", "lccc", ["Change & Unemployment & Employment & Participation \\\\"],
          [f"{k} & " + " & ".join(cell(v[m]["estimate"], v[m]["low"], v[m]["high"]) for m in ("rate", "employment", "participation")) + " \\\\" for k, v in rows])


def plane():
    d = L("plane")
    f, axes = plt.subplots(2, 4, figsize=(6.3, 3.5), sharex=True, sharey=True, constrained_layout=True)
    top = max(np.abs(np.array(d[f"{k}, 1"][s])).max() for k in PERIODS for s in ("observed", "forecast"))
    shown = 8
    for j, (k, label) in enumerate(PERIODS.items()):
        for i, (s, color) in enumerate((("observed", SOFT), ("forecast", BLUE))):
            x, y = np.array(d[f"{k}, 1"][s])
            a, out = axes[i, j], (np.abs(np.array(d[f"{k}, 1"][s])) > shown).any(0)
            a.axhline(0, color=INK, lw=.5), a.axvline(0, color=INK, lw=.5)
            a.plot([-shown, shown], [shown, -shown], color=INK, lw=.6, ls=(0, (4, 3)))
            a.scatter(x[~out], y[~out], s=5, color=color, alpha=.55, lw=0)
            a.set_aspect("equal"), a.set_xlim(-shown, shown), a.set_ylim(-shown, shown), a.set_xticks([-5, 0, 5]), a.set_yticks([-5, 0, 5])
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            if out.any():
                a.text(.97, .97, f"{out.sum()} outside", transform=a.transAxes, ha="right", va="top", fontsize=6.5)
        axes[0, j].set_title(label)
    axes[0, 0].set_ylabel("Observed\nparticipation margin"), axes[1, 0].set_ylabel("Forecast\nparticipation margin")
    f.supxlabel("Employment margin (points)", fontsize=8)
    save(f, "margins-forecast-observed")
    print("largest margin", top)


def attention():
    d = L("attention")
    m = 100 * np.array(d["share by city and group"])
    order = sorted(range(len(m)), key=lambda c: (d["regions"][c], d["cities"][c]))
    f, (a, b) = plt.subplots(1, 2, figsize=(6.3, 4.6), width_ratios=[1.75, 1], constrained_layout=True)
    names = ["Other\nrates", "Local\nstructure", "Permits", "Demand,\nprices", "Taxes", "Graduates"]
    a.imshow(m[order], cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#1c5cab"]), vmin=0, vmax=50, aspect="auto")
    for i, c in enumerate(order):
        for j in range(m.shape[1]):
            a.text(j, i, f"{m[c, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if m[c, j] > 30 else INK)
    a.set_xticks(range(len(names)), names, fontsize=6.8), a.set_yticks(range(len(m)), [name_of(d["cities"][c]) for c in order], fontsize=7), a.tick_params(length=0)
    region = [d["regions"][c] for c in order]
    for i in range(1, len(order)):
        if region[i] != region[i - 1]:
            a.axhline(i - .5, color="white", lw=2.5)
    a.set_title("(a) Attention by city (%)", loc="left")
    o, y = d["input groups only"], np.arange(5)
    b.barh(y - .19, 100 * np.array(o["attention"]), .34, color=BLUE, label="Attention"), b.barh(y + .19, 100 * np.array(o["parts"]), .34, color=ORANGE, label="Parts of the reason")
    for i in y:
        for v, dy in ((o["attention"][i], -.19), (o["parts"][i], .19)):
            b.text(100 * v + 1, i + dy, f"{100 * v:.0f}", va="center", fontsize=6.8)
    b.set_yticks(y, [x.replace("\n", " ") for x in names[1:]]), b.invert_yaxis(), b.set_xlim(0, 62), b.set_xlabel("Share among the\ninput groups (%)")
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(.35, -.16), ncols=1), b.set_title("(b) Attention and reason", loc="left")
    save(f, "attention-by-city")


MARK = {"Bogota": ("*", PURPLE), "Caribbean": ("o", BLUE), "Central": ("s", ORANGE), "Eastern": ("^", GREEN), "Pacific": ("D", INK)}


def spread(a, xy, names, regions, size):
    """Points with their names; each name takes the first place around its point that touches no other name nor point."""
    for (x, y), r in zip(xy, regions):
        a.scatter(x, y, marker=MARK[r][0], color=MARK[r][1], s=size * (2.2 if r == "Bogota" else 1), lw=.6, edgecolor="white", zorder=3)
    a.margins(.13)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def name_points(a, xy, names):
    f, placed = a.figure, []
    f.canvas.draw()
    f.set_layout_engine("none")
    at, dot = a.transData.transform(xy), f.dpi / 72
    ways = [(d * np.cos(w), d * np.sin(w)) for d in (5, 8, 12, 16) for w in np.radians([0, 180, 90, 270, 45, 315, 135, 225])]
    for i in np.argsort(-xy[:, 1]):
        best = None
        for dx, dy in ways:
            ha, va = ("left" if dx > 1 else "right" if dx < -1 else "center"), ("bottom" if dy > 1 else "top" if dy < -1 else "center")
            s = a.annotate(names[i], xy[i], (dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=6.2, arrowprops={"arrowstyle": "-", "lw": .4, "color": SOFT, "shrinkA": 0, "shrinkB": 2} if np.hypot(dx, dy) > 9 else None)
            q = s.get_window_extent()
            bad = sum(q.overlaps(o) for o in placed) + sum(q.x0 - 2.5 * dot < p[0] < q.x1 + 2.5 * dot and q.y0 - 2 * dot < p[1] < q.y1 + 2 * dot for k, p in enumerate(at) if k != i)
            box = a.get_window_extent()
            bad += q.x0 < box.x0 or q.x1 > box.x1 + 4 * dot
            if best is None or bad < best[0]:
                if best:
                    best[1].remove()
                best = (bad, s, q)
            else:
                s.remove()
            if not bad:
                break
        placed.append(best[2])
        if best[0]:
            print("name still touching:", names[i])


def states():
    d = L("states")
    f, (a, b) = plt.subplots(1, 2, figsize=(6.3, 4.1), constrained_layout=True)
    names, codes = [name_of(c) for c in d["cities"]], d["categories"]["category city"]
    spread(a, np.array(d["points"]).mean(0), names, d["regions"], 20), spread(b, np.array(codes["points"]), names, d["regions"], 20)
    for x, v, t in ((a, d["variance of the two components"], "(a) State of each city, 2007 to 2012"), (b, codes["variance of the two components"], "(b) Learned code of each city")):
        x.set_xlabel(f"First component ({100 * v[0]:.0f}% of the variance)"), x.set_ylabel(f"Second component ({100 * v[1]:.0f}%)"), x.set_title(t, loc="left")
    f.legend(handles=[Line2D([], [], marker=m, color=c, ls="", ms=5, label="Bogotá" if r == "Bogota" else r) for r, (m, c) in MARK.items()], loc="outside lower center", ncols=5, frameon=False)
    name_points(a, np.array(d["points"]).mean(0), names), name_points(b, np.array(codes["points"]), names)
    save(f, "city-states")


if __name__ == "__main__":
    for x in (shares, persons, pandemic, plane, attention, states):
        x()
