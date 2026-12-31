"""Real panel of the 23 cities, 2007Q1 to 2012Q4, for the proof of concept. One row for each city and quarter, in the format read by `so3_baselines.panel.read`.

python -I make_panel.py <raw folder> <survey.csv>          writes panel-2007-2012.csv; city prices, policy rate and SENA enrolment come from ../../scripts/analysis
python -I make_panel.py <raw folder> <survey.csv> check    builds it again and compares it with the file

<raw folder> holds the files as downloaded (sources in DATA.md); <survey.csv> is written by scripts/analysis/so3_survey_2007_2012.py.
--last 2026 writes panel-2007-2026.csv, to 2026Q3 (--last 2025, to 2025Q4); without it LAST is 2012.
Each input is dated as usable at the origin of the quarter, the day DANE publishes its last month."""
import io, re, sys, unicodedata
from pathlib import Path
import numpy as np, openpyxl, pandas as pd

HERE = Path(__file__).resolve().parent; PROBES = HERE.parents[1] / "scripts/analysis"; FIRST = 2007; LAST = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 2012
AREA = {'Medellin':'05001 05088 05360 05266 05631 05380 05129 05212 05308 05079','Barranquilla':'08001 08758','Bogota':'11001','Cartagena':'13001','Tunja':'15001','Manizales':'17001 17873','Florencia':'18001','Popayan':'19001','Valledupar':'20001','Monteria':'23001','Quibdo':'27001','Neiva':'41001','Riohacha':'44001','Santa Marta':'47001','Villavicencio':'50001','Pasto':'52001','Cucuta':'54001 54874 54405 54261','Armenia':'63001','Pereira':'66001 66170 66400','Bucaramanga':'68001 68276 68307 68547','Sincelejo':'70001','Ibague':'73001','Cali':'76001 76892'}
CITY = list(AREA); QUARTERS = [(y, q) for y in range(FIRST, LAST + 1) for q in range(1, 5) if (y, q) <= (2026, 3)]  # last quarter with every source
REGION = {"Caribbean": "Barranquilla Cartagena Santa_Marta Monteria Sincelejo Valledupar Riohacha", "Eastern": "Bucaramanga Cucuta Tunja Villavicencio", "Central": "Medellin Manizales Pereira Armenia Ibague Neiva Florencia", "Pacific": "Cali Popayan Pasto Quibdo", "Bogota": "Bogota"}
REGION = {c.replace("_", " "): r for r, v in REGION.items() for c in v.split()}
DEPARTMENT = dict(zip(CITY, "Antioquia Atlantico Bogota Bolivar Boyaca Caldas Caqueta Cauca Cesar Cordoba Choco Huila La_Guajira Magdalena Meta Narino Norte_de_Santander Quindio Risaralda Santander Sucre Tolima Valle_del_Cauca".replace("_", "").split()))
MINIMUM_WAGE = {2007: 433700, 2008: 461500, 2009: 496900, 2010: 515000, 2011: 535600, 2012: 566700, 2013: 589500, 2014: 616000, 2015: 644350, 2016: 689455, 2017: 737717, 2018: 781242, 2019: 828116, 2020: 877803, 2021: 908526, 2022: 1000000, 2023: 1160000, 2024: 1300000, 2025: 1423500, 2026: 1750905}  # pesos a month; to 2025 each one is the most common wage of that year in the survey (in 2016, one peso away); 2026 is Decree 1469 of 2025
FIELDS = {"engineering": "INGENIERIA", "health": "CIENCIAS DE LA SALUD", "education": "CIENCIAS DE LA EDUCACION", "business": "ECONOMIA", "social": "CIENCIAS SOCIALES"}
COLUMNS = ["permits_growth", "activity_growth", "department_growth", "relative_inflation", "expected_growth", "policy_rate", "income_tax_growth", "vat_growth", "informality", "relative_minimum_wage",
           "graduates_technical", "graduates_university", "graduates_postgraduate", *[f"share_{k}" for k in (*FIELDS, "other")], "private_university", "private_technical", "distance_programs", "sena_enrolled_growth"]
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()


def plain(s): return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower())


KEY = {plain(c): c for c in CITY}; FRAME = 2021  # first year of the sample frame of the 2018 census


def city_of(name): return KEY.get(re.sub(r"(am|dc)$", "", plain(name)))


def sheet(path, name=None):
    w = openpyxl.load_workbook(path, read_only=True); return list((w[name] if name else w.worksheets[0]).iter_rows(values_only=True))


def month(y, q, k=3): return y * 12 + 3 * (q - 1) + k - 1  # k-th month of the quarter, as one count of months


def wide(v): return pd.DataFrame({c: v for c in CITY})


def rates(raw):
    """Employment, participation and labor force of each quarter, from the annex of the survey; later quarters are dropped as they are read."""
    years = quarters = city = None; out = {}
    for r in sheet(raw / "anex-GEIH-oct2026.xlsx", "Total 23 ciudades A.M. Trim"):
        q = [str(x or "").upper().replace(" ", "").strip().rstrip("*") for x in r]; y = [int(m[0]) if (m := re.match(r"20\d\d", str(x or "").strip())) and len(str(x).strip()) < 9 else None for x in r]
        if sum(v is not None for v in y) >= 5: years = pd.Series(y, dtype="float").ffill().tolist(); continue
        if sum(x.startswith("ENE-MAR") for x in q) >= 5: quarters = q; continue
        f = str(r[0] or "").strip()
        if not f or years is None or f.startswith(("%", "Población fuera", "Serie")): continue
        k = next((v for a, v in (("(TGP)", "participation"), ("(TO)", "employment"), ("(TD)", "published"), ("(PET)", "people"), ("FUERZA DE TRABAJO", "labor_force")) if f.upper().endswith(a)), None)
        if k is None:
            if all(x in (None, "") for x in r[1:6]): city = city_of(f)
            continue
        for j, v in enumerate(r):
            if city and j and quarters[j] in ("ENE-MAR", "ABR-JUN", "JUL-SEP", "OCT-DIC") and years[j] <= LAST and isinstance(v, (int, float)):
                out[k, city, (int(years[j]), ("ENE-MAR", "ABR-JUN", "JUL-SEP", "OCT-DIC").index(quarters[j]) + 1)] = float(v)
    s = pd.Series(out); return {k: s[k].unstack(0).loc[QUARTERS, CITY] for k in ("employment", "participation", "published", "people", "labor_force")}


def permits(raw):
    """Growth, in logs, of the area approved in the 12 months to the second month of the quarter, over the 12 before."""
    of = {m: c for c, v in AREA.items() for m in v.split()}; out = {}
    for r in sheet(raw / "anex-ELIC-SerieTipoBaseMun-oct2026.xlsx", "elic")[1:]:
        c = of.get(f"{int(r[2]):02d}{int(r[3]):03d}") if str(r[0] or "").isdigit() and int(r[0]) <= LAST else None
        if c: k = c, int(r[0]) * 12 + int(r[1]) - 1; out[k] = out.get(k, 0.) + float(r[11] or 0)
    m = pd.Series(out).unstack(0)[CITY]; m = m.reindex(range(m.index.min(), m.index.max() + 1)).fillna(0.).rolling(12).sum()
    assert (m.dropna() > 0).all().all(); g = np.log(m).diff(12); return pd.DataFrame([g.loc[month(*t, 2)] for t in QUARTERS], index=QUARTERS)


def monthly(path, name, label):
    """A row of the activity file, as {month: value}."""
    rows = sheet(path, name); i = next(i for i, r in enumerate(rows) if r and plain(r[0]) == "concepto"); y = pd.Series([int(m[0]) if (m := re.match(r"20\d\d", str(x or ""))) else None for x in rows[i]], dtype="float").ffill()
    h = next(r for r in rows[i:i + 4] if "enero" in [plain(x) for x in r]); v = next(r for r in rows[i:] if plain(r[0]).startswith(label)); return pd.Series({int(y[j]) * 12 + MONTHS.index(plain(h[j])): float(v[j]) for j in range(len(h)) if plain(h[j]) in MONTHS and y[j] <= LAST}).sort_index()


def prices(raw):
    rows = sheet(raw / "anex-IPC-Indices-nov2026.xlsx"); h = next(r for r in rows if plain(r[0]) == "mes"); return pd.Series({int(h[j]) * 12 + MONTHS.index(plain(r[0])): float(r[j]) for r in rows if plain(r[0]) in MONTHS for j in range(1, len(h)) if h[j] and int(h[j]) <= LAST and r[j] is not None}).sort_index()


def taxes(raw, deflator):
    """Yearly growth of the real sum of the 12 months to the second month of the quarter. Value-added tax: inside the country and at customs."""
    rows = sheet(raw / "dian/Recaudo-mensual-por-tipo-de-impuesto-2000-2026.xlsx"); h = next(r for r in rows if plain(r[0]) == "ano"); at = lambda k: next(j for j, x in enumerate(h) if plain(x).startswith(k))  # noqa: E731
    v = pd.DataFrame({int(r[0]) * 12 + MONTHS.index(plain(r[1])): (float(r[at("renta")]), float(r[at("ivainterno")]) + float(r[at("ivaexterno")])) for r in rows if str(r[0] or "").isdigit() and plain(r[1]) in MONTHS and int(r[0]) <= LAST}, index=["income", "vat"]).T
    s = v.div(deflator, axis=0).dropna().sort_index().rolling(12).sum(); return 100 * (s / s.shift(12) - 1)


def department(raw):
    """Yearly growth of the value added without mining: total growth less the part of mining, with the shares in current prices of the year before (chained volumes do not add up)."""
    def blocks(name):
        dep = years = None; out = {}
        for r in sheet(raw / "anex-PIBDep-RetropoDepart-2025pr.xlsx", name):
            f = str(r[0] or r[1] or "").strip()
            if ": valor agregado" in f: dep = re.sub(r"dc$", "", plain(f.split(":")[0])); continue
            if plain(f).startswith("actividadeseconomicas"): years = {int(str(x)[:4]): j for j, x in reversed(list(enumerate(r))) if re.match(r"(19|20)\d\d", str(x or ""))}; continue
            k = "mining" if plain(f).startswith("explotaciondeminas") else "all" if plain(f) == "valoragregadobruto" else None
            if k and dep and years: out.update({(dep, k, y): float(r[j]) for y, j in years.items() if y <= LAST})
        return pd.Series(out).unstack(2)
    now, vol = blocks("Cuadro 5"), blocks("Cuadro 6"); g = vol / vol.shift(1, axis=1) - 1; s = (now.xs("mining", level=1) / now.xs("all", level=1)).shift(1, axis=1)
    out = 100 * (g.xs("all", level=1) - s * g.xs("mining", level=1)) / (1 - s); return pd.DataFrame({c: out.loc[plain(d)] for c, d in DEPARTMENT.items()})


def expected(raw):
    """Growth the IMF expected for the four quarters after the origin, from its last release by the end of the quarter (April: second quarter; September or October: fourth)."""
    rows = sheet(raw / "WEOhistorical.xlsx", "ngdp_rpch"); h = [str(x) for x in rows[0]]; v = {}
    for r in rows[1:]:
        if r[0] == "Colombia":
            for j, k in enumerate(h[4:], 4):
                if isinstance(r[j], (int, float)): v[int(k[1:5]) * 4 + (1 if k[0] == "S" else 3), int(r[3])] = float(r[j])
    later = pd.read_csv(PROBES / "so3_imf_colombia.csv"); known = {(int(a[:4]) * 4 + (1 if a[5:] == "04" else 3), int(b)): c for a, b, c in zip(later.release, later.year, later.growth)}
    both = [abs(v[k] - x) for k, x in known.items() if k in v and k[1] >= k[0] // 4]; assert len(both) > 5 and max(both) < .011, both  # the two sources agree where they overlap
    v = known | v; out = []
    for y, q in QUARTERS:
        t = max(t for t, _ in v if t <= y * 4 + q - 1); assert y * 4 + q - 1 - t < 3; out.append(((4 - q) * v[t, y] + q * v[t, y + 1]) / 4)
    return pd.Series(out, QUARTERS)


def graduates(raw, people):
    """Graduates of year Y from the first quarter of Y+2, by place of the program. SENA, the public training service, is left out: it reported nobody in 2005 to 2010 and 45,000 a year from 2011, so its start would look like a jump of technical graduates in 2013; its enrolment enters apart (`enrolled`).
    A city without technical graduates in a year has a private share of 0 beside a count of 0. Virtual and distance programs are left out of the counts and enter as their share of all graduates."""
    d = pd.read_csv(raw / "snies-graduates-2001-2017.csv", dtype=str, usecols=lambda c: plain(c) in ("sectories", "nivelacademico", "niveldeformacion", "metodologia", "areadeconocimiento", "codigodelmunicipioprograma", "ano", "graduados", "instituciondeeducacionsuperiories")); d.columns = [plain(c) for c in d]; d = d.rename(columns={"instituciondeeducacionsuperiories": "institucion"})
    if LAST > 2019:
        e = pd.read_csv(raw / "snies-graduates-2018-2024.csv", dtype=str).replace({"UNIVERSITARIO": "UNIVERSITARIA", "PRIVADO": "PRIVADA"}); d = pd.concat([d, e]); assert (e.institucion.str.contains("APRENDIZAJE")).any()
    of = {m: c for c, v in AREA.items() for m in v.split()}; d["c"] = d.codigodelmunicipioprograma.str.zfill(5).map(of); d["y"], d["n"] = d.ano.astype(int), pd.to_numeric(d.graduados); d = d[d.c.notna() & (d.y <= LAST - 2) & ~d.institucion.str.contains("APRENDIZAJE")]
    level = np.where(d.nivelacademico == "POSGRADO", "postgraduate", np.where(d.niveldeformacion == "UNIVERSITARIA", "university", "technical")); d["level"] = level
    d["field"] = d.areadeconocimiento.map(lambda a: next((k for k, v in FIELDS.items() if a.startswith(v)), "other")); far = d.metodologia != "PRESENCIAL"; near = d[~far]; private = near.sectories == "PRIVADA"
    total = lambda x, *k: x.groupby(["y", "c", *k])["n"].sum()  # noqa: E731
    cells = pd.MultiIndex.from_product([range(FIRST - 2, LAST - 1), CITY]); lev, fld = (total(near, k).unstack().reindex(cells).fillna(0.) for k in ("level", "field")); pri = total(near[private], "level").unstack().reindex(cells).fillna(0.); al, dist = total(d).reindex(cells), total(d[far]).reindex(cells).fillna(0.)
    year = {f"share_{k}": fld[k] / fld.sum(axis=1) for k in (*FIELDS, "other")} | {"private_university": pri.university / lev.university, "private_technical": (pri.technical / lev.technical).where(lev.technical > 0, 0.), "distance_programs": dist / al}
    late = lambda s: pd.DataFrame([s.unstack()[CITY].loc[y - 2] for y, _ in QUARTERS], index=QUARTERS)  # noqa: E731
    return {f"graduates_{k}": late(lev[k]) / people for k in ("technical", "university", "postgraduate")} | {k: late(v) for k, v in year.items()}


def enrolled():
    """Growth, in logs, of the students enrolled in person at SENA in the area, year Y over Y-1, from the first quarter of Y+2."""
    d = pd.read_csv(PROBES / "so3_sena_city.csv"); d = d[d.year <= LAST - 2]; n = d.pivot(index="year", columns="city", values="enrolled_in_person")[CITY]; assert (n.loc[FIRST - 3:] > 0).all().all()
    g = np.log(n).diff(); return pd.DataFrame([g.loc[y - 2] for y, _ in QUARTERS], index=QUARTERS)


def build(raw, survey):
    r = rates(raw); cpi = prices(raw); ise = monthly(raw / "anex-ISE-9actividades-oct2026.xlsx", "Cuadro 1", "indicadordeseguimiento").rolling(3).mean(); tax = taxes(raw, cpi); dep = department(raw)
    unemployment = 100 * (1 - r["employment"] / r["participation"]); assert (unemployment - r["published"]).abs().max().max() < .002  # points; the spliced series are not exact
    at = lambda s, k: pd.Series([s.loc[month(*t, k)] for t in QUARTERS], QUARTERS)  # noqa: E731
    local = pd.read_csv(PROBES / "so3_cpi_city.csv", index_col=0).rename(columns=lambda c: {"bogotadc": "Bogota"}.get(c, KEY.get(c, c))); local = local.loc[[f"{y}-{3 * q:02d}" for y, q in QUARTERS]]; local.index = QUARTERS
    rate = pd.read_csv(PROBES / "so3_policy_rate.csv", index_col=0).policy_rate.loc[[f"{y}-{3 * q:02d}" for y, q in QUARTERS]]; rate.index = QUARTERS
    own = pd.read_csv(survey); own = pd.concat([own, (e := pd.read_csv(raw / "survey-2013-2025.csv"))[e.y <= LAST]]) if LAST > 2012 else own; own["c"] = own.city.map(city_of); assert own.c.notna().all() and own.y.max() <= LAST; own = own.set_index(["y", "c"])
    before = lambda k, f=lambda v, y: v: pd.DataFrame([f(own[k].unstack()[CITY].loc[y - 1], y) if y > FIRST else pd.Series(np.nan, CITY) for y, _ in QUARTERS], index=QUARTERS)  # noqa: E731
    x = {"permits_growth": permits(raw), "activity_growth": wide(at(100 * (ise / ise.shift(12) - 1), 2)), "department_growth": pd.DataFrame([dep.loc[y - (1 if q > 1 else 2)] for y, q in QUARTERS], index=QUARTERS), "relative_inflation": local[CITY].sub(at(100 * (cpi / cpi.shift(12) - 1), 3), axis=0),
         "expected_growth": wide(expected(raw)), "policy_rate": wide(rate), "income_tax_growth": wide(at(tax.income, 2)), "vat_growth": wide(at(tax.vat, 2)), "informality": before("no_pension"), "relative_minimum_wage": before("wage70", lambda v, y: MINIMUM_WAGE[y] / v)} | graduates(raw, r["people"]) | {"sena_enrolled_growth": enrolled()}
    national = local.nacional - at(100 * (cpi / cpi.shift(12) - 1), 3); assert national.abs().max() < .06, national.abs().max()
    base = {"employment": r["employment"], "participation": r["participation"], "unemployment": unemployment, "labor_force": r["labor_force"]}; return base, {k: x[k][CITY] for k in COLUMNS}


def text(base, x):
    f = io.StringIO(); f.write(",".join(["city", "region", "quarter", "pandemic", "new_frame", *base, *x]) + "\n")
    for c in sorted(CITY):
        for t in QUARTERS: f.write(",".join([c, REGION[c], f"{t[0]}Q{t[1]}", str(int(t[0] in (2020, 2021))), str(int(t[0] >= FRAME)), *[f"{v[c].loc[[t]].iloc[0]:.6f}" for v in base.values()], *["" if np.isnan(z := v[c].loc[[t]].iloc[0]) else f"{z:.6f}" for v in x.values()]]) + "\n")
    return f.getvalue()


if __name__ == "__main__":
    base, x = build(Path(sys.argv[1]), sys.argv[2]); got = text(base, x); out = HERE / f"panel-2007-{LAST}.csv"
    if "check" in sys.argv[3:]: print("file equal to a new build:", out.read_text() == got)
    else: out.write_text(got)
    print("empty cells:", {k: int(v.isna().sum().sum()) for k, v in x.items() if v.isna().any().any()})
    print(pd.DataFrame({k: {"min": np.nanmin(v), "median": np.nanmedian(v), "max": np.nanmax(v)} for k, v in x.items()}).T.round(3).to_string())
