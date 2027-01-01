"""Writes the rows of three tables of the supplement (further errors, interval, direction) and the note of the first from the stored results. python3 scripts/analysis/so3_sup_error_tables.py"""
import json
from pathlib import Path

W = Path(__file__).resolve().parents[2]
R, S = W / "City-Margins/Results/real-2026-r3", W / "output/supplement"
read = lambda f: json.loads((R / f).read_text())
s = read("scores.json"); M = s["main"]; r8 = read("restored/round8-checks.json"); d = read("restored/round9-direction.json")
name = lambda k: {"PSANH network, linear part of LSTNet": "PSANH network, linear part", "free, corrected": "Free version, corrected", "reference": "FORCE-Col", "PTAH": "FORCE-Col",
                  "attention alone": "Attention network alone", "without the sign of growth": "Without the sign of growth (PTAH)"}.get(k, k[0].upper() + k[1:])
CITY = {"Bogota": "Bogot\\'a", "Cucuta": "C\\'ucuta", "Ibague": "Ibagu\\'e", "Quibdo": "Quibd\\'o", "Medellin": "Medell\\'in", "Monteria": "Monter\\'ia"}


def put(path, label, body, note=None):
    t = path.read_text(); i = t.index("\\label{" + label + "}"); a = t.index("\\midrule\n", i) + 9; b = t.index("\\bottomrule", a)
    t = t[:a] + body.strip() + "\n" + t[b:]
    if note:
        a = t.index("{\\footnotesize ", t.index("\\bottomrule", i)); b = t.index("\n\\end{table}", a); t = t[:a] + note + t[b:]
    path.write_text(t)


# further errors
def rates(k):
    e = M["E1"]["errors"][k]; less = M["E1, without the added series"].get(k, {}).get("unemployment") if k != "reference" else (M.get("E1, kinds of source", {}).get("inputs of version 03") or {}).get("unemployment")
    return f"{name(k)} & {e['employment']:.3f} & {e['participation']:.3f} & {e['root mean square, unemployment']:.3f} & {'--' if less is None else f'{less:.3f}'} & {M['E1, after the weights of Chronos-2']['errors'][k]:.3f} \\\\"
blocks = (("reference", "without the sign of growth", "attention alone", "trees alone", "free, corrected"), ("AutoETS", "local linear", "pooled ridge", "SARIMA", "AutoARIMA", "linear panel", "persistence", "seasonal naive"),
          ("TabICLv2", "TSMixer", "PSANH network", "PSANH network, linear part of LSTNet", "PSANH", "gradient boosting", "boosting and SARIMA", "LSTNet and SARIMA", "LSTNet", "ridge and SARIMA", "Chronos-2", "TabPFN-TS"))
four, one = M["E1, 4 quarters"]["tests"], M["E1"]["tests"]; ref = [k for k in one if k.startswith("unemployment")]
sign = lambda x: f"$-{abs(x):.3f}$" if x < 0 else f"{x:.3f}"
gap = r8["identity"]["gap of the free margins, points"]["mean"]
note = ("{\\footnotesize Mean absolute error, except the root mean square error (RMSE) of unemployment. Fewer inputs: without departmental production, relative inflation, expected growth, local structure and enrolment at SENA. Dash: no such inputs, or not run. "
        f"Upper bound of the difference between FORCE-Col and a reference four quarters ahead: {sign(four['unemployment against persistence']['bound'])} points for persistence and the seasonal naive forecast, {sign(four['unemployment against AutoETS']['bound'])} for AutoETS. "
        f"Three rates fitted apart, one quarter ahead: unemployment {gap:.2f} points on average from the value implied by the other two, above 0.05 in 90\\% of 1,081 cases. "
        f"With blocks of two years, one quarter ahead, upper bounds of {sign(one['employment against free']['blocks of two years']['bound'])} points for the cost of the identity and of at most {sign(max(one[k]['blocks of two years']['bound'] for k in ref))} against the references.}}")
put(S / "s-further.tex", "sup:tab:rates", "\n\\midrule\n".join("\n".join(map(rates, b)) for b in blocks), note)

# interval
L = []
for h in range(1, 5):
    v = r8["interval of 90%"][f"{h} quarters ahead"]; a, w = v["without 2020 and 2021"], v["with them"]; y = min(a["by year"].items(), key=lambda x: x[1]); c, low = a["by city, lowest"]
    L.append(f"{h} & {a['cases']} & {100 * a['coverage']:.1f} & {a['mean half width']:.1f} & {100 * low:.0f} ({CITY.get(c, c)}) & {100 * a['by city, highest'][1]:.0f} & {100 * y[1]:.0f} ({y[0]}) & {100 * w['pandemic']:.1f} \\\\")
put(S / "s-assessment.tex", "sup:tab:interval", "\n".join(L))

# direction
K = ("one quarter ahead", "one quarter ahead, one point or more", "four quarters ahead")
def direction(k):
    out = []
    for q in K:
        x, t = d[q]["right, %"].get(k), d[q]["PTAH minus reference by year"].get(k)
        out += ["--" if x is None else f"{x:.1f}", f"{t['points']:.1f} ({t['p, Holm']:.3f})" if t else "--"]
    return f"{name(k)} & " + " & ".join(out) + " \\\\"
tested = ["seasonal naive", "local linear", "SARIMA", "pooled ridge", "AutoARIMA", "AutoETS", "linear panel", "same quarter, one year before", "mean of that quarter"]
rest = [k for k in d[K[0]]["right, %"] if k not in tested and k != "PTAH"]
put(S / "s-assessment.tex", "sup:tab:direction", "\n\\midrule\n".join("\n".join(map(direction, b)) for b in (["PTAH"], tested, rest)))
print(*L, note, direction("PTAH"), sep="\n")
rank = read("restored/rank-tests.json"); print({k: (min(v["rows"], key=lambda m: v["rows"][m]["rank"]), sum(1 for x in v["rows"].values() if x["holm"] is not None and x["holm"] < .05)) for k, v in rank.items() if isinstance(v, dict) and "rows" in v})
