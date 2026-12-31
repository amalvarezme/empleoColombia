"""Table of the supplement: graduates of each city by field and by private institution (SNIES), from the inputs of the panel in its last quarter."""
import csv, json
from pathlib import Path
R = Path(__file__).resolve().parents[2]; P = R / "datasets/so3-city-panel/panel-2007-2026.csv"
rows = list(csv.DictReader(P.open())); q = max(r["quarter"] for r in rows); rows = sorted((r for r in rows if r["quarter"] == q), key=lambda r: r["city"])
F = ["share_engineering", "share_health", "share_education", "share_business", "share_social", "private_university", "private_technical"]
A = {"Bogota": "Bogot\\'a", "Medellin": "Medell\\'in", "Cucuta": "C\\'ucuta", "Ibague": "Ibagu\\'e", "Monteria": "Monter\\'ia", "Popayan": "Popay\\'an", "Quibdo": "Quibd\\'o"}
scale = 100 if max(float(r[F[0]]) for r in rows) <= 1 else 1
out = {r["city"]: {f: float(r[f]) * scale for f in F} for r in rows}
J = R / "City-Margins/Results/real-2026-r2/restored/city-graduates.json"
J.write_text(json.dumps({"quarter": q, "unit": "percent of the graduates two years before", "cities": out}, indent=1, ensure_ascii=False))
med = [sorted(v[f] for v in out.values())[len(out) // 2] for f in F]
L = ["% Suggested caption: Graduates of each city by field of study and share of private institutions (\\%).",
     f"% Suggested note: Graduates two years before the last quarter of the panel, the values that the forecaster reads there. In-person programs, by place of the program, without the national training service SENA. Business: economics, administration and accounting. Fields outside the five are left out, and a city without technical graduates shows 0. The survey does not say where a worker studied, so these shares describe who is trained in a city and not its unemployed. Source: Ministry of Education (SNIES).",
     "% Source: restored/city-graduates.json, scripts/analysis/so3_city_people_table.py", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lccccccc}", "\\toprule",
     " & \\multicolumn{5}{c}{Field of study} & \\multicolumn{2}{c}{Private institution} \\\\", "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}",
     "City & Engineering & Health & Education & Business & Social & University & Technical \\\\", "\\midrule"]
L += [A.get(c, c) + " & " + " & ".join(f"{v[f]:.0f}" for f in F) + " \\\\" for c, v in out.items()]
L += ["\\midrule", "Median city & " + " & ".join(f"{m:.0f}" for m in med) + " \\\\", "\\bottomrule", "\\end{tabular}"]
(R / "output/supplement/tables/city-graduates.tex").write_text("\n".join(L) + "\n"); print(q, len(out)); print("\n".join(L[9:]))
