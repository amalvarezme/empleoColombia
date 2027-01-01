"""Figures of E1: forecasts in four cities, and error of every method one quarter ahead.

Usage: so3_fig_forecasts.py PANEL.csv FOLDER_OF_RUNS SRC_OF_THE_SCORES OUT_FOLDER [ANOTHER_OUT_FOLDER ...]

FOLDER_OF_RUNS holds forecasts.npz, sena.npz and scores.json; SRC_OF_THE_SCORES is the `src` folder with City_Margins_Benchmark/score.py.
AutoETS is not stored, so it is calculated again with the same function, and its error has to match the stored one."""
import json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
panel_file, runs, src, *outs = map(Path, sys.argv[1:])
sys.path.insert(0, str(src))
from City_Margins_Benchmark import score as K
from so3_baselines import statistical
from so3_baselines.panel import absolute_errors, read, scored

INK, SOFT, GRID, BLUE, ORANGE = "#1f1f1e", "#8a8984", "#e6e5e0", "#2a78d6", "#eb6834"
# Drawn at the width of the text (6.3 in, body of 11 pt), so that every size below is the printed one.
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": SOFT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def save(f, name):
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)
        f.savefig(o / f"{name}.pdf"); f.savefig(o / f"{name}.png", dpi=170)


def examples(panel, stored, s):
    """Eight observed quarters, forecasts of one to four quarters and outcome; unemployment and employment."""
    U, E, P = K.U, K.E, K.P
    v = K.versions(panel, stored)
    ets = statistical.forecast(panel, "AutoETS", 2013)
    for k, f in (("reference", v["reference"]), ("free", v["free"]), ("AutoETS", ets)):
        for r, i in (("unemployment", U), ("employment", E)):
            got = np.nanmean(absolute_errors(panel, f)[i, scored(panel), :, 0])
            assert abs(got - s["main"]["E1"]["errors"][k][r]) < 1e-6, (k, r, got)
    # Band: one coherent forecast for each member and repetition; the trees are equal in the five repetitions.
    each = np.stack([K.coherent(panel, stored[m, k]) for m in range(stored.shape[0]) for k in range(stored.shape[1])])
    label = [panel.label(t) for t in range(len(panel.quarters))]
    cities = (("Bogota", "Bogotá"), ("Cucuta", "Cúcuta"), ("Quibdo", "Quibdó"), ("Manizales", "Manizales"))
    f = plt.figure(figsize=(6.3, 6.1))
    axes = np.concatenate([f.add_gridspec(2, 4, left=.085, right=.99, top=top, bottom=top - .385, wspace=.3, hspace=.1).subplots(sharex=True) for top in (.89, .422)])
    numbers = {}
    for row, (origin, i) in enumerate(((o, i) for o in ("2018Q4", "2025Q3") for i in (U, E))):
        o = label.index(origin)
        for col, (key, shown) in enumerate(cities):
            a, c = axes[row, col], panel.cities.index(key)
            seen, ahead, last = np.arange(-7, 1), np.arange(0, 5), panel.rates[i, o, c]
            path = lambda x: np.r_[last, x[i, o, c]]
            a.axvspan(0, 4.35, color="#f5f4f0", lw=0)
            a.fill_between(ahead, np.r_[last, each[:, i, o, c].min(0)], np.r_[last, each[:, i, o, c].max(0)], color=BLUE, alpha=.22, lw=0)
            a.plot(seen, panel.rates[i, o - 7:o + 1, c], color=INK, lw=1.1, marker="o", ms=2.4)
            a.plot(ahead[1:], panel.rates[i, o + 1:o + 5, c], "o", mfc="white", mec=INK, mew=.9, ms=3.6, zorder=5)
            a.plot(ahead, path(ets), color=ORANGE, lw=1.1, ls=(0, (4, 1.5)))
            a.plot(ahead, path(v["reference"]), color=BLUE, lw=1.4)
            if i == E:
                a.plot(ahead, path(v["free"]), color="#0f8a5f", lw=1.1, ls=":")
            a.set_xlim(-7.4, 4.35); a.set_xticks([-7, -3, 1], [label[o - 7], "", label[o + 1]]); a.tick_params(length=2, pad=2, labelsize=7.8)
            a.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True)); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
            if row % 2 == 0:
                a.set_title(shown, fontsize=8.5, loc="left", pad=3)
            if row % 2 == 0:
                a.tick_params(labelbottom=False)
            numbers[f"{key}, {origin}, {K.RATES[i]}"] = {"last observed": round(float(last), 2), "observed": panel.rates[i, o + 1:o + 5, c].round(2).tolist(), "FORCE-Col": v["reference"][i, o, c].round(2).tolist(),
                "free": v["free"][i, o, c].round(2).tolist(), "AutoETS": ets[i, o, c].round(2).tolist(), "band, low": each[:, i, o, c].min(0).round(2).tolist(), "band, high": each[:, i, o, c].max(0).round(2).tolist()}
        axes[row, 0].set_ylabel("Unemployment (%)" if i == U else "Employment (%)", labelpad=3)
    f.align_ylabels(axes[:, 0])
    for row, t in ((0, "(a) Forecasts made in 2018Q4"), (2, "(b) Forecasts made in 2025Q3")):
        f.text(.012, axes[row, 0].get_position().y1 + .028, t, fontsize=9, fontweight="bold")
    L = plt.Line2D
    f.legend(handles=[L([], [], color=INK, lw=1.1, marker="o", ms=2.4, label="Observed before"), L([], [], color=INK, lw=0, marker="o", mfc="white", ms=3.6, label="Observed after"), L([], [], color=BLUE, lw=1.4, label="FORCE-Col"),
                      plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=.22, lw=0, label="Range"), L([], [], color="#0f8a5f", lw=1.1, ls=":", label="Free version"), L([], [], color=ORANGE, lw=1.1, ls=(0, (4, 1.5)), label="AutoETS")],
             loc="upper center", bbox_to_anchor=(.52, 1.003), ncols=6, frameon=False, fontsize=7.6, handlelength=1.5, columnspacing=.9, handletextpad=.4)
    save(f, "forecast-examples")
    return numbers


REFERENCES = (("persistence", "Persistence"), ("seasonal naive", "Seasonal naive"), ("local linear", "Local linear"), ("SARIMA", "SARIMA"), ("pooled ridge", "Pooled ridge"), ("AutoARIMA", "AutoARIMA"), ("AutoETS", "AutoETS"), ("linear panel", "Linear panel"))
MEMBERS = (("without the sign of growth", "Without the sign of growth"), ("attention alone", "Attention network alone"), ("trees alone", "Trees alone"))
INPUTS = (("labor histories", "Labor histories only"), ("labor histories and city records", "Histories and city records"), ("labor histories and national series", "Histories and national series"), ("inputs of version 03", "Without the added series"))
LEARNED = (("TabICLv2", "TabICLv2"), ("TSMixer", "TSMixer"), ("PSANH network", "PSANH network"), ("PSANH network, linear part of LSTNet", "PSANH network, linear part"), ("PSANH", "PSANH"), ("gradient boosting", "Gradient boosting"), ("boosting and SARIMA", "Boosting and SARIMA"),
           ("Chronos-2", "Chronos-2"), ("LSTNet and SARIMA", "LSTNet and SARIMA"), ("LSTNet", "LSTNet"), ("TabPFN-TS", "TabPFN-TS"), ("ridge and SARIMA", "Ridge and SARIMA"))


def errors(s):
    """Error of each method, difference with PTAH as stored, and extra error of employment in both spans."""
    main, wide = s["main"], s["with 2020 and 2021"]
    e1, kinds = main["E1"], main["E1, kinds of source"]
    err = {k: v["unemployment"] for k, v in (e1["errors"] | kinds).items()}
    order = lambda g: sorted(g, key=lambda x: err[x[0]])
    groups = (("FORCE-Col and its versions", (("reference", "FORCE-Col"), *order(MEMBERS))), ("FORCE-Col, fewer inputs", order(INPUTS)), ("Economic and statistical", order(REFERENCES)), ("Other methods", order(LEARNED)))
    f = plt.figure(figsize=(6.3, 7.5))
    a, b, c = f.add_axes([.285, .28, .26, .68]), f.add_axes([.58, .28, .41, .68]), f.add_axes([.285, .055, .46, .13])
    y, ticks = 0, []
    for title, rows in groups:
        a.text(-1.07, y, title, transform=a.get_yaxis_transform(), fontsize=8, fontweight="bold", va="center"); y += 1
        top = y
        for k, shown in rows:
            is_ref = k in dict(REFERENCES)
            color = ORANGE if is_ref else BLUE
            a.plot([.9, err[k]], [y, y], color=GRID, lw=1, zorder=1)
            a.plot(err[k], y, "s" if is_ref else "o", color=color, ms=4.6, mec="white", mew=.6, zorder=3)
            if is_ref:  # stored as PTAH minus the reference; drawn as reference minus PTAH
                t = e1["tests"][f"unemployment against {k}"]; mid, lo, hi = -t["mean"], -t["bound"], -t["other bound"]
                b.plot(-wide["E1"]["tests"][f"unemployment against {k}"]["bound"], y, "D", mfc="white", mec=INK, ms=3.6, mew=.8, zorder=4)
            elif k != "reference":
                t = e1["difference of each method with PTAH"].get(k) or kinds[k]; mid, lo, hi = t["mean"], t["low"], t["high"]
            if k != "reference":
                b.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
                b.plot(mid, y, "s" if is_ref else "o", color=color, ms=4.6, mec="white", mew=.6, zorder=3)
            ticks.append((y, shown)); y += 1
        if rows[0][0] in dict(REFERENCES):
            b.plot([-.1, -.1], [top - .5, y - .5], color=INK, lw=.9, ls=(0, (3, 2))); b.text(-.112, (top + y - 1) / 2, "limit", rotation=90, fontsize=7.8, ha="right", va="center")
        y += .25
    for x in (a, b):
        x.set_ylim(y - .3, -.7); x.grid(axis="x", color=GRID, lw=.5); x.set_axisbelow(True); x.spines[["top", "right", "left"]].set_visible(False); x.tick_params(axis="y", length=0)
    a.set_yticks(*zip(*ticks)); b.set_yticks([]); a.set_xlim(.9, 1.56); b.set_xlim(-.17, .92)
    a.axvline(err["reference"], color=BLUE, lw=.8, ls=":", zorder=0); b.axvline(0, color=INK, lw=.7)
    a.set_xlabel("Mean absolute error (points)", labelpad=2); b.set_xlabel("Method minus FORCE-Col (points)", labelpad=2)
    a.set_title("(a) Unemployment, 47 quarters", fontsize=8.5, loc="left", x=-.12); b.set_title("(b) Difference with FORCE-Col", fontsize=8.5, loc="left")
    L = plt.Line2D
    b.legend(handles=[L([], [], color=BLUE, marker="o", ms=4.6, mec="white", lw=1.6, label="Two-sided 95% interval"), L([], [], color=ORANGE, marker="s", ms=4.6, mec="white", lw=1.6, label="Two one-sided 95% bounds"),
                      L([], [], color=INK, marker="D", mfc="white", ms=3.6, lw=0, label="Tested bound, 55 quarters")], frameon=False, fontsize=7.8, loc="upper right", bbox_to_anchor=(1.01, 1.0), handlelength=1.8)
    rows = [(r, e, n, ahead) for e, ahead in (("E1", "one quarter"), ("E1, 4 quarters", "four quarters")) for r, n in ((main, 47), (wide, 55))]
    for i, (r, e, n, ahead) in enumerate(rows):
        t, holm = r[e]["tests"]["employment against free"], r["verdicts"]["Holm"]["H1"]
        if e == "E1":  # H1 enters the correction with its largest probability, which is the one of this condition
            assert r[e]["p"] == t["p"]
        c.plot([t["other bound"], t["bound"]], [i, i], color=BLUE, lw=1.6, solid_capstyle="round"); c.plot(t["mean"], i, "o", color=BLUE, ms=4.6, mec="white", mew=.6)
        c.text(1.02, i, f"$p$-value {holm:.4f} (Holm)" if holm < .01 else f"$p$-value {holm:.2f} (Holm)", transform=c.get_yaxis_transform(), va="center", fontsize=8) if e == "E1" else c.text(1.02, i, f"$p$-value {t['p']:.2f}", transform=c.get_yaxis_transform(), va="center", fontsize=8)
    c.set_yticks(range(4), [f"{ahead.split()[0].capitalize()} ahead, {n} quarters" for _, _, n, ahead in rows]); c.set_ylim(3.6, -.6); c.set_xlim(-.05, .19); c.axvline(0, color=INK, lw=.7); c.axvline(.03, color=INK, lw=.9, ls=(0, (3, 2))); c.text(.033, -.35, "limit", fontsize=7.8, va="center")
    c.grid(axis="x", color=GRID, lw=.5); c.set_axisbelow(True); c.spines[["top", "right", "left"]].set_visible(False); c.tick_params(axis="y", length=0)
    c.set_title("(c) Employment: error with the identity minus error without it", fontsize=8.5, loc="left", x=-.02); c.set_xlabel("Points, with two one-sided 95% bounds", labelpad=2)
    save(f, "forecast-error")


def table(panel, s, runs):
    """Values of the table of errors: unemployment, in points."""
    spans = {k: s[k] for k in ("main", "2013 to 2019", "2022 to 2026")}
    m = s["main"]
    rows = {}
    for k, v in m["E1"]["errors"].items():
        less = m["E1, without the added series"].get(k, {}).get("unemployment")
        d = m["E1"]["difference of each method with PTAH"].get(k)
        rows[k] = [v["unemployment"], m["E1, 4 quarters"]["errors"][k]["unemployment"], m["E1, path"]["errors"][k]["unemployment"], *(spans[p]["E1"]["errors"][k]["unemployment"] for p in ("2013 to 2019", "2022 to 2026")), less, d and d["p, Holm"]]
    sources, sena = np.load(runs / "sources.npz"), np.load(runs.parent / "real-2026-r2/sena.npz")
    extra = {k: K.coherent(panel, x.mean(1).mean(0)) for k, x in zip(sources["names"].tolist(), sources["changes"])}
    extra |= {"PTAH, SENA": K.coherent(panel, sena["changes"].mean(1).mean(0)), "PSANH network, SENA": K.coherent(panel, sena["network"].mean(0))}
    main = scored(panel); masks = (main, main & (panel.quarters < 2020 * 4), main & (panel.quarters >= 2022 * 4))
    for k, x in extra.items():
        e = absolute_errors(panel, x)[K.U]
        with np.errstate(all="ignore"):
            rows[k] = [*(float(np.nanmean(K.pick(e, h)[main])) for h in (1, 4, K.PATH)), *(float(np.nanmean(K.pick(e, 1)[w])) for w in masks[1:]), None, m["E1, kinds of source"].get(k, {}).get("p, Holm")]
    return {k: [None if x is None else round(x, 8) for x in v] for k, v in rows.items()}


if __name__ == "__main__":
    panel, s = read(panel_file), json.loads((runs / "scores.json").read_text())
    if "SO3_EXAMPLES_ONLY" in os.environ:  # the figure of errors waits for the sources
        print(json.dumps(examples(panel, np.load(runs / "forecasts.npz")["changes"], s), ensure_ascii=False)); sys.exit()
    errors(s)
    out = {"examples": examples(panel, np.load(runs / "forecasts.npz")["changes"], s), "table: 1 quarter, 4 quarters, path, 2013 to 2019, 2022 to 2026, fewer inputs, p Holm": table(panel, s, runs)}
    (outs[0] / "forecast-figures.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
