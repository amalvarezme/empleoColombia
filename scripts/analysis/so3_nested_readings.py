"""Readings of the reasons divided among series, pieces of time and quarters (nested_reasons.npz).

1. size and confirmation of each series; 2. level, last year and older changes of the two labor histories, and their quarters;
3. the relative minimum wage apart from informality, and its reason beside its estimated effect (r11, 'Reason and effect of the
same input'); 4. agreement of the reasons with the signed arrows of the causal graph (r11, Eq. 26).

Run from the root of the workspace: so3_nested_readings.py [RESULTS_DIR NULL_DIR OUT_DIR TEX_DIR]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so3_causal_evidence import E, RESULTS, ROOT, SIGNED, agreement  # noqa: E402
from City_Margins.effects import past_origins  # noqa: E402
from City_Margins.reasons import BLOCKS  # noqa: E402
from so3_baselines.panel import read  # noqa: E402

MARGINS, PIECES = ("employment", "participation"), ("level", "last year", "older")
NAMES = {"employment history": "Employment history", "participation history": "Participation history", "permits_growth": "Building permits, growth",
         "activity_growth": "National activity, growth", "department_growth": "Department production, growth", "relative_inflation": "Relative inflation",
         "expected_growth": "Expected growth", "policy_rate": "Policy rate", "income_tax_growth": "Income tax, growth", "vat_growth": "Value added tax, growth",
         "informality": "Informality", "relative_minimum_wage": "Relative minimum wage", "graduates_technical": "Graduates, technical",
         "graduates_university": "Graduates, university", "graduates_postgraduate": "Graduates, postgraduate", "sena_enrolled_growth": "SENA enrolment, growth",
         "private_university": "Private share, university", "private_technical": "Private share, technical", "distance_programs": "Distance programs"}


def load(folder):
    z = np.load(Path(folder) / "nested_reasons.npz")
    at = sorted({int(k.split()[0]) for k in z.files if k.endswith(" phi")})
    return {k: np.stack([z[f"{o} {k}"] for o in at]) for k in ("phi", "pieces", "dated", "confirmed", "confirmed_whole", "error")} | {
        "origins": at, "series": [str(s) for s in z["series"]], "group": [str(g) for g in z["group"]], "cities": [str(c) for c in z["cities"]]}


def deltas(panel, got):
    """Change of each input series from the mean of its past origins; the two histories are left missing."""
    out = np.full((len(got["origins"]), len(got["cities"]), len(got["series"])), np.nan)
    for j, s in enumerate(got["series"]):
        if s in panel.input_names:
            x = panel.inputs[panel.input_names.index(s)]
            for i, o in enumerate(got["origins"]):
                out[i, :, j] = x[o] - x[past_origins(panel, o)].mean(0)
    return out


def per_margin(v):
    return dict(zip(MARGINS, np.asarray(v).tolist()))


def main(results=RESULTS / "real-2026-r3", null=RESULTS / "synthetic-v04-r3/none", out=None, tex=None):
    out, tex = Path(out or Path(results) / "restored"), Path(tex or ROOT / "output/supplement/tables")
    panel, got, zero = read(ROOT / "datasets/so3-city-panel/panel-2007-2026.csv"), load(results), load(null)
    assert got["cities"] == list(panel.cities)
    phi, sure, series = got["phi"][:, 0], got["confirmed"], got["series"]
    limit = np.array([np.quantile(np.abs(zero["phi"][:, 0, :, zero["series"].index(s)]), .95, axis=(0, 1)) if s in zero["series"] else [np.nan] * 2 for s in series])
    # groups with one series: the limit over the 47 quarters of the stored run without signal, the one of contrast-permits.json
    stored = np.load(Path(null) / "reasons.npz") if (Path(null) / "reasons.npz").exists() else None
    if stored is not None:
        every = np.stack([stored[k][0] for k in stored.files if k.endswith(" phi") and int(k.split()[0]) in got["origins"]])  # quarter, city, group, margin
        for g, s in {"employment history": "employment history", "participation history": "participation history", "permits": "permits_growth"}.items():
            limit[series.index(s)] = np.quantile(np.abs(every[:, :, list(BLOCKS).index(g)]), .95, axis=(0, 1))
    size, strong = np.abs(phi).mean((0, 1)), sure & (np.abs(phi) > limit)
    group = np.array(got["group"])
    read_ = {"cases": int(np.prod(phi.shape[:2])), "origins": [panel.label(got["origins"][0]), panel.label(got["origins"][-1]), len(got["origins"])],
             "origins without signal": len(zero["origins"]), "origins without signal, groups with one series": None if stored is None else len(every), "largest standard error of a sampled part": float(got["error"].max())}
    read_["series"] = {s: {"group": group[j], "mean size, points": per_margin(size[j]), "confirmed": per_margin(sure[:, :, j].mean((0, 1))),
                           "limit without signal": per_margin(limit[j]), "confirmed and above the limit": per_margin(strong[:, :, j].mean((0, 1)))}
                       for j, s in enumerate(series)}
    # 2. pieces and quarters of the two histories
    pieces, dated = np.abs(got["pieces"][:, 0]).mean((0, 1)), np.abs(got["dated"][:, 0]).mean((0, 1))
    read_["pieces"] = {h: {p: per_margin(pieces[i, k]) for k, p in enumerate(PIECES)} for i, h in enumerate(series[:2])}
    read_["quarters, oldest first"] = {h: [per_margin(dated[i, k]) for k in range(4)] for i, h in enumerate(series[:2])}
    read_["largest gap, pieces against the series"] = float(np.abs(got["pieces"].sum(4) - got["phi"][:, :, :, :2]).max())
    read_["largest gap, quarters against the last year"] = float(np.abs(got["dated"].sum(4) - got["pieces"][:, :, :, :, 1]).max())
    biggest = np.abs(got["pieces"][:, 0]).argmax(3)  # origin, city, history, margin
    read_["largest piece, share of cases"] = {h: {p: per_margin((biggest[:, :, i] == k).mean((0, 1))) for k, p in enumerate(PIECES)} for i, h in enumerate(series[:2])}
    # 3. minimum wage apart from informality, and beside its effect
    delta, w, n = deltas(panel, got), series.index("relative_minimum_wage"), series.index("informality")
    a, b = phi[:, :, w], phi[:, :, n]
    effect = json.loads((Path(RESULTS) / "real-2026-r3/wage/effect.json").read_text())["main"]
    years = panel.quarters[np.array(got["origins"])] // 4
    sign = np.sign(a) * np.sign(delta[:, :, w])[..., None]
    wage = {"mean size, points": per_margin(np.abs(a).mean((0, 1))), "informality, mean size": per_margin(np.abs(b).mean((0, 1))),
            "opposite signs, share of cases": per_margin(((a * b) < 0).mean((0, 1))), "correlation of the two parts": per_margin([np.corrcoef(a[..., q].ravel(), b[..., q].ravel())[0, 1] for q in (0, 1)]),
            "years": sorted({int(y) for y in years})}
    for q, m in enumerate(MARGINS):
        for name, use in (("confirmed and above the limit", strong[:, :, w, q]), ("confirmed", sure[:, :, w, q]), ("all", np.ones(a.shape[:2], bool))):
            use = use & (sign[..., q] != 0) & ~np.isnan(sign[..., q])
            e = effect[f"{m} margin"]
            share = float((sign[..., q][use] == np.sign(e["estimate"])).mean()) if use.any() else None
            wage.setdefault(m, {"effect": [e["estimate"], *e["interval"]], "effect named": e["named"], "zero inside": e["zero inside"]})[name] = {
                "reasons": int(use.sum()), "sign of the effect, share": share, "cities": int(use.any(0).sum()), "quarters": int(use.any(1).sum())}
        wage[m]["causally supported"] = bool(e["named"] and not e["zero inside"] and (wage[m]["confirmed and above the limit"]["sign of the effect, share"] or 0) > .5)
    read_["minimum wage"] = wage
    # 4. agreement with the graph
    keep = [series.index(s) for s in E.ARROWS if s in series]
    names = [series[j] for j in keep]
    graph = agreement(phi[:, :, keep], sure[:, :, keep], delta[:, :, keep], np.nan_to_num(limit[keep], nan=np.inf), names)
    at = {s: j for j, s in enumerate(series)}
    for s, m in SIGNED:
        use = strong[:, :, at[s], MARGINS.index(m)]
        graph["cards"][f"{s}, {m}"]["quarters"] = int(use.any(1).sum())
    free = [i for i, s in enumerate(names) if s not in ("activity_growth", "department_growth", "expected_growth")]  # the forecaster imposes the sign of these three
    six = agreement(phi[:, :, keep][:, :, free], sure[:, :, keep][:, :, free], delta[:, :, keep][:, :, free], np.nan_to_num(limit[keep][free], nan=np.inf), [names[i] for i in free])
    graph["without the growth arrows"] = {"A": six["A"], "p": six["p"], "arrows": len(six["cards"]), "agree": sum(c["reading"] == "agrees" for c in six["cards"].values())}
    graph["limits scaled"] = {str(k): {x: v for x, v in agreement(phi[:, :, keep], sure[:, :, keep], delta[:, :, keep], np.nan_to_num(k * limit[keep], nan=np.inf), names).items() if x in ("A", "p")} | {
        "agree": sum(c["reading"] == "agrees" for c in agreement(phi[:, :, keep], sure[:, :, keep], delta[:, :, keep], np.nan_to_num(k * limit[keep], nan=np.inf), names)["cards"].values())} for k in (0, .5, 1.5, 2)}
    graph["not in the panel without signal"] = [s for s in names if s not in zero["series"]]
    graph["signed arrows"] = [f"{s}, {m}" for s, m in SIGNED]
    signs = [E.sigma(s, m) for s, m in SIGNED]
    from math import comb
    graph["different deals of the signs"] = comb(len(signs), sum(x > 0 for x in signs))
    read_["graph"] = graph
    out.mkdir(parents=True, exist_ok=True)
    (out / "nested.json").write_text(json.dumps(E.plain(read_), indent=1, ensure_ascii=False) + "\n")
    tables(read_, got, size, sure, strong, tex)
    return read_


def write(path, caption, note, spec, head, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"% Suggested caption: {caption}\n% Suggested note: {note}\n% Generated by scripts/analysis/so3_nested_readings.py\n\\setlength{{\\tabcolsep}}{{5pt}}\n\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n"
                    + "\n".join(head) + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tables(r, got, size, sure, strong, tex):
    rows, last, pct = [], None, lambda v: f"{100 * v:.0f}"
    shares = [j for j, s in enumerate(got["series"]) if s.startswith("share_")]
    for j, s in enumerate(got["series"]):
        if j in shares[1:]:
            continue
        g = got["group"][j]
        if g != last and last is not None:
            rows.append("\\addlinespace[2pt]")
        last = g
        if j == shares[0]:  # six shares by field, added: one row
            v = np.abs(got["phi"][:, 0][:, :, shares].sum(2)).mean((0, 1))
            rows.append(f"Shares by field of study, six added & {v[0]:.3f} & {v[1]:.3f} & -- & -- & -- & -- \\\\")
            continue
        c, t = sure[:, :, j].mean((0, 1)), strong[:, :, j].mean((0, 1))
        t = [pct(x) if not np.isnan(r["series"][s]["limit without signal"]["employment"]) else "--" for x in t]
        rows.append(f"{NAMES[s]} & {size[j, 0]:.3f} & {size[j, 1]:.3f} & {pct(c[0])} & {pct(c[1])} & {t[0]} & {t[1]} \\\\")
    write(tex / "reasons-by-series.tex", "Reasons one quarter ahead divided among the series of each input group.",
          f"{r['cases']:,} cases, without 2020 and 2021. Size: mean absolute part, in points of unemployment. Emp., part.: employment and participation margins. Confirmed: share of cases with four equal "
          "signs. Above: confirmed and larger than the 95th percentile of the parts in the synthetic panel without signal. Dash: not computed for the sum of shares, or series absent from that panel. "
          "Parts of graduates come from 8 sampled orders and their reverses.", "lcccccc",
          ["& \\multicolumn{2}{c}{Size} & \\multicolumn{2}{c}{Confirmed (\\%)} & \\multicolumn{2}{c}{Above (\\%)} \\\\", "Series & Emp. & Part. & Emp. & Part. & Emp. & Part. \\\\"], rows)
    rows = []
    for h in got["series"][:2]:
        rows.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{NAMES[h]}}}}} \\\\")
        rows += [f"{ {'level': 'Level', 'last year': 'Changes of the last year', 'older': 'Older changes'}[p]} & {r['pieces'][h][p]['employment']:.3f} & {r['pieces'][h][p]['participation']:.3f} \\\\" for p in PIECES]
        rows += [f"\\quad {['Oldest quarter', 'Second', 'Third', 'Latest quarter'][k]} & {q['employment']:.3f} & {q['participation']:.3f} \\\\" for k, q in enumerate(r["quarters, oldest first"][h])]
    write(tex / "reasons-by-date.tex", "Reasons of the two labor histories divided by date, one quarter ahead.",
          f"Mean absolute part in points of unemployment, {r['cases']:,} cases, so pieces do not add up in this table although they do in every case. The indented rows divide the changes of the last year among its four quarters, an "
          "approximation made with path parts. No other input has a date inside the last year, because each enters with one value. "
          f"The changes of the last year are the largest piece of the employment history in {pct(r['largest piece, share of cases']['employment history']['last year']['employment'])}\\% of the cases in the employment margin, and of the participation "
          f"history in {pct(r['largest piece, share of cases']['participation history']['last year']['participation'])}\\% in the participation margin.", "lcc", ["Piece & Employment margin & Participation margin \\\\"], rows)
    rows, g, w = [], r["graph"], r["minimum wage"]
    for name in g["signed arrows"]:
        s, m = name.split(", ")
        c = g["cards"][name]
        share = "--" if c["share"] is None else pct(c["share"])
        e = r["minimum wage"][m]["effect"] if s == "relative_minimum_wage" else None
        rows.append(f"{NAMES[s]} & {m} & {'$+$' if c['expected'] > 0 else '$-$'} & {c['reasons']} & {c['quarters']} & {share} & {c['reading']} & " + ("none" if e is None else f"{e[0]:.2f} [${e[1]:.2f}$, {e[2]:.2f}]") + " \\\\")
    write(tex / "reasons-against-graph.tex", "Reasons set against the arrows of the causal graph that carry a sign.",
          "Sign: expected for the margin, in points of unemployment, when the series rises. Reasons: confirmed and above the limit without signal; quarters: those that hold them. Share: reasons with the expected sign. Effect: estimated for a shock that moves the "
          f"series; the one of the minimum wage is not named. Mean share over arrows {100 * g['A']:.1f}\\%; probability {g['p']:.2f} when the signs are dealt again among the arrows. "
          f"Relative minimum wage in participation, an arrow without a sign: {w['participation']['confirmed and above the limit']['reasons']} reasons in {w['participation']['confirmed and above the limit']['quarters']} quarters, {pct(w['participation']['confirmed and above the limit']['sign of the effect, share'])}\\% "
          f"of them lower unemployment when it rises. Its parts and those of informality have opposite signs in {pct(w['opposite signs, share of cases']['employment'])}\\% (employment) and {pct(w['opposite signs, share of cases']['participation'])}\\% (participation) of the cases.", "llcccccl",
          ["Series & Margin & Sign & Reasons & Quarters & Share (\\%) & Reading & Effect \\\\"], rows)


if __name__ == "__main__":
    r = main(*sys.argv[1:])
    print(json.dumps(E.plain({k: r[k] for k in r if k not in ("series",)}), indent=1, ensure_ascii=False)[:6000])
