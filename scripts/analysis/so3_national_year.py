"""National series by year for E8: legal minimum wage, inflation of December and growth of the activity index (ISE, mean of the year, original series).
Same files and readers as the panel. Usage: python so3_national_year.py <out.csv>"""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "datasets/so3-city-panel")); import make_panel as m
m.LAST = 2026; raw = Path.home() / ".cache/so3-sources"; c = m.prices(raw)
i = m.monthly(raw / "anex-ISE-9actividades-oct2026.xlsx", "Cuadro 1", "indicadordeseguimiento"); g = i.groupby([k // 12 for k in i.index]).agg(["mean", "size"])
with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["year", "minimum_wage", "december_inflation", "activity_growth"])
    for y, v in m.MINIMUM_WAGE.items():
        d, full = (y * 12 + 11, y * 12 - 1), y in g.index and y - 1 in g.index and g["size"][y] == 12
        w.writerow([y, v, round(float(100 * (c[d[0]] / c[d[1]] - 1)), 4) if all(k in c.index for k in d) else "", round(float(100 * (g["mean"][y] / g["mean"][y - 1] - 1)), 4) if full else ""])
