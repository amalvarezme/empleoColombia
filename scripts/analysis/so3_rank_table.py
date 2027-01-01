"""Table of ranks for the supplement, from the stored result of so3_rank_tests.py. Run from the workspace root: python3 scripts/analysis/so3_rank_table.py"""
import json
from pathlib import Path
W = Path(__file__).resolve().parents[2]
d = json.loads((W / "City-Margins/Results/real-2026-r3/restored/rank-tests.json").read_text())
SHOWN = {"PSANH network, linear part of LSTNet": "PSANH network, linear part"}
K = ["one quarter, by city", "one quarter, by year", "mean of one to four, by city", "mean of one to four, by year", "four quarters, by city", "four quarters, by year"]
rows = sorted(d[K[0]]["rows"], key=lambda m: d[K[0]]["rows"][m]["rank"])
def p(x): return "--" if x is None else "$<$0.001" if x < .001 else f"{x:.3f}"
L = ["% Suggested caption: Mean rank of 21 methods by the error of unemployment, over 23 cities and over 12 years, with the \\emph{p-value} of FORCE-Col against each one.",
     "% Suggested note: Rank 1 is the lowest error. \\emph{p-value}: Wilcoxon signed-rank test of FORCE-Col against the row, two-sided, with the Holm correction over 20 methods, significant below 0.05. The Friedman test over the 21 methods gives $p$-values below 0.001 in the six columns of ranks. Cities share shocks, so the tests by city overstate the evidence. One quarter ahead FORCE-Col has the lower error in 15 cities against TabICLv2 and in 15 against TSMixer. Its members and versions are not ranked.",
     "% Source: restored/rank-tests.json, scripts/analysis/so3_rank_tests.py", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{l" + "c" * 12 + "}", "\\toprule",
     " & \\multicolumn{4}{c}{One quarter ahead} & \\multicolumn{4}{c}{Mean of one to four} & \\multicolumn{4}{c}{Four quarters ahead} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
     " & " + " & ".join(["\\multicolumn{2}{c}{Cities} & \\multicolumn{2}{c}{Years}"] * 3) + " \\\\", "Method & " + " & ".join(["Rank & \\emph{p}"] * 6) + " \\\\", "\\midrule"]
for m in rows:
    n = SHOWN.get(m, m); n = n[0].upper() + n[1:] if n[:2].islower() else n
    L.append(n.replace(" and ", " and ") + " & " + " & ".join(f"{d[k]['rows'][m]['rank']:.2f} & {p(d[k]['rows'][m]['holm'])}" for k in K) + " \\\\")
assert all(d[k]["p"] < .001 for k in K)
(W / "output/supplement/tables/ranks-by-city-and-year.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}", ""]))
