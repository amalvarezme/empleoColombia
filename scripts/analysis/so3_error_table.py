"""Rows of the error table of the article (tab:error) and the numbers its text needs, from scores.json and restored/rank-tests.json. python3 so3_error_table.py [FOLDER]"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else "City-Margins/Results/real-2026-r3")
s = json.loads((R / "scores.json").read_text())
rank = json.loads((R / "restored/rank-tests.json").read_text())["one quarter, by city"]["rows"]
M = s["main"]
ahead = json.loads((R / "restored/source-horizons.json").read_text())  # so3_source_horizons.py: kinds of source four quarters ahead and over the path
SENA = (0.938, 1.449, 1.226, 0.862, 1.049)  # row of the run with the graduates of SENA, without the sign of growth; written by hand in the table
num = lambda x: "--" if x is None else f"{x:.3f}"
sig = lambda p: "--" if p is None else "$<$0.001" if p < .001 else f"{p:.3f}"
GROUPS = (("FORCE-Col, its members and its variants", (("reference", "FORCE-Col"), ("without the sign of growth", "Without the sign of growth (PTAH)"), ("attention alone", "Attention network alone"), ("trees alone", "Trees alone"),
                                                  ("free, corrected", "Free version, corrected"), ("city by city", "Fitted city by city"))),
          ("FORCE-Col with other inputs", (("labor histories and national series", "Histories and national series"), ("labor histories", "Labor histories only"), ("inputs of version 03", "Without the added series"),
                                      ("labor histories and city records", "Histories and city records"))),
          ("Economic and statistical references", [(k, k[0].upper() + k[1:]) for k in ("AutoETS", "local linear", "pooled ridge", "SARIMA", "AutoARIMA", "linear panel", "persistence", "seasonal naive")]),
          ("Other learned and hybrid methods", [(k, "PSANH network, linear part" if "linear part" in k else k[0].upper() + k[1:]) for k in
           ("TabICLv2", "TSMixer", "PSANH network", "PSANH network, linear part of LSTNet", "PSANH", "gradient boosting", "boosting and SARIMA", "Chronos-2", "LSTNet and SARIMA", "LSTNet", "TabPFN-TS", "ridge and SARIMA")]))


def value(span, e, k):
    r = s[span].get(e, {}).get("errors", {}).get(k)
    if not r and span == "main" and k in ahead.get(e, {}):
        r = ahead[e][k]
    return r["unemployment"] if r else (s[span].get("E1, kinds of source", {}).get(k, {}).get("unemployment") if e == "E1" else None)


def p_year(k):
    t = M["E1"]["tests"].get(f"unemployment against {k}")
    d = M["E1"]["difference of each method with PTAH"].get(k) or M.get("E1, kinds of source", {}).get(k)
    return t["p"] if t else d.get("p, Holm") if d else None


cells = {k: [value("main", "E1", k), value("main", "E1, 4 quarters", k), value("main", "E1, path", k), value("2013 to 2019", "E1", k), value("2022 to 2026", "E1", k)] for _, g in GROUPS for k, _ in g}
low = [min(round(v[i], 3) for v in (*cells.values(), SENA) if v[i] is not None) for i in range(5)]
for title, g in GROUPS:
    print("\\midrule\n\\multicolumn{9}{l}{\\textit{" + title + "}} \\\\")
    for k, shown in g:
        r = rank.get("FORCE-Col" if k == "reference" else k, {})
        c = ["\\textbf{" + num(v) + "}" if v is not None and round(v, 3) == low[i] else num(v) for i, v in enumerate(cells[k])]
        mean = f"{r['rank']:.2f}" if r else "--"
        p = p_year(k)
        print(f"{shown} & " + " & ".join(c) + f" & {mean} & {sig(r.get('holm'))} & {'0.0002' if p is not None and round(p, 4) == .0002 else sig(p)} \\\\")
print("\nroot mean square:", {k: round(v["root mean square, unemployment"], 3) for k, v in M["E1"]["errors"].items() if v["root mean square, unemployment"] < 1.3})
for span in ("main", "with 2020 and 2021"):
    for e in ("E1", "E1, 4 quarters"):
        t = s[span][e]["tests"]
        print(span, e, {k.replace("unemployment against ", ""): [round(v["mean"], 3), round(v["bound"], 3), round(v["p"], 4), round(v.get("p, Holm", -1), 4)] for k, v in t.items()})
c = M["E1, by city"]
print(json.dumps(c)[:300])
