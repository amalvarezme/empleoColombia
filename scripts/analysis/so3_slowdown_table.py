"""Supplement table of the slowdown exercise (growth and expected growth 2 points lower), with and without the sign of growth. From so3_signed_growth_scores.json. python3 scripts/analysis/so3_slowdown_table.py"""
import json
from pathlib import Path
W = Path(__file__).resolve().parents[2]
d = json.loads((W / "scripts/analysis/so3_signed_growth_scores.json").read_text())
new, old = d["response"]["B signed (u, p)"]["2 all"], d["response"]["article, one repetition"]["2 all"]
e, f = d["errors"]["main"]["B signed (u, p)"]["unemployment"], d["errors"]["main"]["article"]["unemployment"]
n = lambda x, k=2: f"{x:.{k}f}".replace("-", "$-$") if round(x, k) else f"{0:.{k}f}"
t = ["% Suggested caption: Answer of the forecasts to past and expected growth 2 points lower, with the sign of growth (FORCE-Col) and without it, and extra error of the sign.",
     "% Suggested note: Points of unemployment, mean over the cities and the scored quarters, everything else as it was. Without the sign, one repetition. Wrong way: forecasts that lower unemployment, or raise employment, by more than 0.05 points, over all cities, quarters and horizons. Extra error: mean absolute error of FORCE-Col minus that of PTAH, both with five repetitions. The sign is imposed, so the table describes the forecaster and not the economy.",
     "% Source: scripts/analysis/so3_slowdown_table.py", r"\begin{tabular}{lccccccc}", r"\toprule",
     r" & \multicolumn{2}{c}{Unemployment} & \multicolumn{2}{c}{Employment margin} & \multicolumn{2}{c}{Participation margin} & Extra \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Quarters ahead & With sign & Without & With sign & Without & With sign & Without & error \\", r"\midrule"]
for h in range(4):
    t.append(" & ".join([str(h + 1)] + [n(x[k][h]) for k in ("unemployment", "employment margin", "participation margin") for x in (new, old)] + [n(e[h] - f[h], 3)]) + r" \\")
t += [r"\midrule", rf"Wrong way, unemployment (\%) & {100 * new['wrong, unemployment']:.1f} & {100 * old['wrong, unemployment']:.1f} & -- & -- & -- & -- & -- \\",
      rf"Wrong way, employment (\%) & -- & -- & {100 * new['wrong, employment']:.1f} & {100 * old['wrong, employment']:.1f} & -- & -- & -- \\",
      rf"Largest wrong movement (points) & {n(new['largest wrong'][0], 3)} & {n(old['largest wrong'][0], 3)} & {n(new['largest wrong'][1], 3)} & {n(old['largest wrong'][1], 3)} & -- & -- & -- \\", r"\bottomrule", r"\end{tabular}"]
(W / "output/supplement/tables/answer-to-slowdown.tex").write_text("\n".join(t) + "\n"); print("\n".join(t[8:]))
