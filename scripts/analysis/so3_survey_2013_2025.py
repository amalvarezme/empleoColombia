"""City figures from the household survey, 2013 to 2025: share of the employed who pay no pension contribution and 70th percentile of wages, as in so3_survey_2007_2012.py.
Spliced files of 2013 to 2020 and files of the 2018 frame from 2021. Urban part only: in 2020 and up to June 2021 the area code also covers rural rows; without them the employed of every city equal those of the published annex. March and April of 2020 are left out of that share: the question reached 12 in 100 and those who answered differ. Code 9, only in June 2015, is no answer.
Data source: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co.
Usage: python -I so3_survey_2013_2025.py <folder with E2013.zip ... 2025-12.zip> <out.csv>"""
import importlib.util, io, re, sys, unicodedata, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
_s = importlib.util.spec_from_file_location("early", Path(__file__).with_name("so3_survey_2007_2012.py")); early = importlib.util.module_from_spec(_s); _s.loader.exec_module(early)
D, OUT, CITY, M = Path(sys.argv[1]), sys.argv[2], early.CITY, [m.lower() for m in early.M]
def flat(s): return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
def month(y, m):
    f = D / (f"E{y}.zip" if y < 2021 else f"2021-S{1 if m < 7 else 2}.zip" if y == 2021 else f"{y}-{m:02d}.zip"); z = zipfile.ZipFile(f)
    if y < 2021:
        n = [i for i in z.namelist() if i.endswith(".zip") and M[m - 1] in flat(i)]; assert len(n) == 1, (y, m, n); z = zipfile.ZipFile(io.BytesIO(z.read(n[0])))
    if y > 2021 and len(k := [i for i in z.namelist() if re.fullmatch(r"csv.*\.zip", flat(i.split("/")[-1]))]) == 1: z = zipfile.ZipFile(io.BytesIO(z.read(k[0])))
    n = [i for i in z.namelist() if re.fullmatch(r"ocupados.*\.csv", flat(i.split("/")[-1])) and (y != 2021 or re.search(rf"(?:^|[/ _-])({M[m - 1]}|{M[m - 1][:3]})[ _]", flat(i.split("/", 1)[1])))]; assert len(n) == 1, (y, m, n)
    b = z.read(n[0]); h = b.split(b"\n", 1)[0].decode("latin-1"); s = max(";,\t", key=h.count); names = [c.replace("ï»¿", "").strip().strip('"').upper() for c in h.strip().split(s)]
    want = ["CLASE", "AREA", "MES", "FEX_C18", "FEX_C", "P6920", "P6430", "P6500"]; d = pd.read_csv(io.BytesIO(b), sep=s, encoding="latin-1", dtype=str, header=0, names=names, usecols=[c for c in want if c in names], on_bad_lines="skip")
    # September 2021 writes thousands with commas ("900,000"): outside the weights, which have decimals, those commas are dropped.
    for c in d: v = d[c].str.strip(); d[c] = pd.to_numeric((v if c.startswith("FEX") else v.where(~v.str.fullmatch(r"\d{1,3}(,\d{3})+", na=False), v.str.replace(",", ""))).str.replace(",", "."), errors="coerce")
    assert set(d.MES.dropna().unique()) == {m}, (y, m, d.MES.unique()); d = d.reindex(columns=want); d["w"] = d.FEX_C18.fillna(d.FEX_C); d = d[d.AREA.isin(CITY) & (d.CLASE == 1)]; assert d.w.isna().mean() < .001, (y, m)
    d["city"], d["y"], d["m"] = d.AREA.map(CITY), y, m; return d[["y", "m", "city", "w", "P6920", "P6430", "P6500"]]
if __name__ == "__main__":
    jobs = [(y, m) for y in range(2013, 2026) for m in range(1, 13)]
    with ProcessPoolExecutor(6) as ex: o = pd.concat(ex.map(month, *zip(*jobs)))
    o.loc[(o.P6920 == 9) | ((o.y == 2020) & o.m.isin([3, 4])), "P6920"] = np.nan
    a = o.P6920.isna().groupby([o.y, o.m]).mean(); print("months with 5% or more unanswered", {k: round(v, 3) for k, v in a[a >= .05].items()}, "largest elsewhere", round(a[a < .05].max(), 4)); print("codes", sorted(o.P6920.dropna().unique()))
    rows = []
    for (y, c), g in o.groupby(["y", "city"]):
        k = g[g.P6920.notna()]; s = g[g.P6430.isin([1, 2]) & (g.P6500 > 99)]; rows.append((y, c, len(g), 100 * k.w[k.P6920 == 2].sum() / k.w.sum(), early.pct(s.P6500, s.w, .7), len(s), g.m.nunique(), g.w.sum() / g.m.nunique() / 1000, k.m.nunique(), s.m.nunique()))
    r = pd.DataFrame(rows, columns=["y", "city", "n", "no_pension", "wage70", "n_wage", "months", "employed_thousands", "months_pension", "months_wage"]); r.to_csv(OUT, index=False); assert len(r) == 13 * 23
    print(r.groupby("y")[["n", "no_pension", "wage70", "n_wage", "months", "months_pension", "months_wage"]].median().round(2).to_string())
