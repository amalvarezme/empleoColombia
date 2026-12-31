"""City by year figures from the household survey, urban part of the 23 cities, persons of 15 or more:
public employment (position "employee of the government", P6430 = 2), size of firms (P6870), schooling and age.

The files are read with the readers of E6 (City_Margins_Benchmark.people). Only city by year
aggregates are written; no row of a person leaves the memory of the process.

Usage: python so3_public_employment.py <out.csv>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from City_Margins_Benchmark import people as P  # noqa: E402

YEARS = (2007, 2008, 2009, 2010, 2011, 2012, 2015)


def month(y, m):
    """Sums of weights of one month by city; same reading and weights as people.read_month."""
    z, folder = P.month_zip(P.SOURCES, y, m)
    key = list(P.EARLY.KEY)
    weights = ["FEX_C18", "FEX_C"] if y >= 2013 else ["FEX_C_2011", "FEX_C"]
    p = P.csv_table(z, y, m, lambda b: "caract" in b, [*key, "AREA", "CLASE", *weights, "P6040", "P6210"])
    o = P.csv_table(z, y, m, lambda b: b.startswith("ocupados"), [*key, "P6430", "P6870"])
    if y < 2010:
        P.EARLY.D = str(folder)
        P.EARLY.weights.cache_clear()
        f = P.EARLY.weights(y)
        p = p.drop(columns=[c for c in weights if c in p]).merge(f[f.MES == m][[*key, "FEX_C"]], on=key, how="left")
    p["w"] = p[[c for c in weights if c in p]].bfill(axis=1).iloc[:, 0]
    p = p[p.AREA.isin(P.EARLY.CITY) & (p.CLASE.fillna(1) == 1 if "CLASE" in p else True) & (p.P6040 >= 15)]
    assert p.w.isna().mean() < .001, (y, m, p.w.isna().mean())
    p = p[p.w.notna()].merge(o.drop_duplicates(key).assign(employed=1), on=key, how="left")
    w = p.w
    sums = pd.DataFrame({
        "city": p.AREA.map(P.EARLY.CITY), "n": 1, "population": w, "age": w * p.P6040, "higher": w * (p.P6210 == 6),
        "schooling_known": w * p.P6210.notna(), "employed": w * (p.employed == 1), "public": w * (p.P6430 == 2),
        "n_public": (p.P6430 == 2).astype(int), "position_known": w * p.P6430.notna(),
        "small_firm": w * p.P6870.isin([1, 2, 3]), "size_known": w * p.P6870.isin(range(1, 10))}).groupby("city").sum()
    return sums.assign(y=y, months=1)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    jobs = [(y, m) for y in YEARS for m in range(1, 13)]
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(month, *zip(*jobs)))
    s = pd.concat(got).groupby(["y", "city"]).sum()
    assert (s.months == 12).all() and len(s) == 23 * len(YEARS)
    r = pd.DataFrame({
        "respondents": s.n, "respondents_public": s.n_public,
        "working_age_thousands": s.population / 12 / 1000,
        "employment_rate": 100 * s.employed / s.population,
        "public_per_working_age": 100 * s["public"] / s.population,
        "public_share_of_employed": 100 * s["public"] / s.employed,
        "small_firm_share": 100 * s.small_firm / s.size_known,
        "higher_education_share": 100 * s.higher / s.schooling_known,
        "mean_age": s.age / s.population,
        "position_unknown_share": 100 * (1 - s.position_known / s.employed),
        "size_unknown_share": 100 * (1 - s.size_known / s.employed)})
    r.reset_index().to_csv(out, index=False)
    print(r.groupby("y").median().round(2).T.to_string())
