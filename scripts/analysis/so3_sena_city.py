"""SENA by city area and year: students enrolled in person, 2003 to 2025 (mean of the two semesters), and graduates in person, from 2011.
Source: Ministry of Education, SNIES, consolidated files (https://snies.mineducacion.gov.co/portal/ESTADISTICAS/Bases-consolidadas/), no labor data.
Usage: python -I so3_sena_city.py <raw folder> <out.csv>. <raw folder> holds snies-graduates-2001-2017.csv, snies/graduados-YYYY.xlsx (2018 on), snies/matriculados-YYYY.xlsx (2014 on)
and snies/matriculados-hasta-2013.csv, the sheet of the .xlsb file saved as text by LibreOffice."""
import ast, csv, re, sys, unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import openpyxl, pandas as pd
RAW = Path(sys.argv[1]); PANEL = Path(__file__).resolve().parents[2] / "datasets/so3-city-panel/make_panel.py"
AREA = next(ast.literal_eval(s.value) for s in ast.parse(PANEL.read_text()).body if isinstance(s, ast.Assign) and any(getattr(t, "id", "") == "AREA" for t in s.targets))
OF = {m: c for c, v in AREA.items() for m in v.split()}


def plain(s): return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(s or "").lower()).encode("ascii", "ignore").decode())


def yearly(path):
    """People of SENA in person in one yearly file, by city."""
    out = {}
    for ws in openpyxl.load_workbook(path, read_only=True).worksheets:
        at = None
        for i, r in enumerate(ws.iter_rows(values_only=True)):
            if at is None:
                h = [plain(x) for x in r]; find = lambda *k: next((j for j, x in enumerate(h) if x.startswith(k)), None)  # noqa: E731
                got = find("instituciondeeducacionsuperior"), find("metodologia", "modalidad"), find("codigodelmunicipioprograma", "cdigodelmunicipioprograma"), find("graduados", "matriculados")
                if None not in got: at = got
                elif i > 40: break
                continue
            if "APRENDIZAJE" in str(r[at[0]]).upper() and plain(r[at[1]]) == "presencial" and (c := OF.get(str(r[at[2]]).split(".")[0].zfill(5))): out[c] = out.get(c, 0.) + float(r[at[3]] or 0)
    return out


def before_2014():
    """The file up to 2013 has one row by program and men, women and total by semester from 2000; SENA is in person only."""
    rows = list(csv.reader(open(RAW / "snies/matriculados-hasta-2013.csv", newline=""))); h = next(r for r in rows if r and r[0].startswith("Código")); at = {k.split()[1]: j for j, k in enumerate(" ".join(x.split()) for x in h) if k.startswith("Total ")}; out = {}
    for r in rows:
        if len(r) > 19 and "SERVICIO NACIONAL DE APRENDIZAJE" in r[1].upper() and (c := OF.get(r[17].zfill(5))):
            assert r[12] == "PRESENCIAL"
            for k, j in at.items(): y = int(k[:4]); out[c, y] = out.get((c, y), 0.) + float(r[j].replace(",", "") or 0) / 2
    return {k: v for k, v in out.items() if k[1] >= 2003}


if __name__ == "__main__":
    files = sorted((RAW / "snies").glob("*-20??.xlsx"))
    with ProcessPoolExecutor(8) as pool: got = dict(zip([f.stem for f in files], pool.map(yearly, files)))
    enrolled = before_2014() | {(c, int(f[-4:])): n / 2 for f, v in got.items() if f.startswith("matriculados") for c, n in v.items()}
    d = pd.read_csv(RAW / "snies-graduates-2001-2017.csv", dtype=str); d.columns = [plain(c) for c in d]; d = d[d.instituciondeeducacionsuperiories.str.contains("APRENDIZAJE") & (d.metodologia == "PRESENCIAL") & (d.ano.astype(int) >= 2011)]
    d["c"] = d.codigodelmunicipioprograma.str.zfill(5).map(OF); graduates = d.assign(n=d.graduados.astype(float), y=d.ano.astype(int)).groupby(["c", "y"]).n.sum().to_dict() | {(c, int(f[-4:])): n for f, v in got.items() if f.startswith("graduados") for c, n in v.items()}
    out = pd.DataFrame({"enrolled_in_person": enrolled, "graduates_in_person": graduates}).rename_axis(["city", "year"]).sort_index().round(1); assert len(out) == 23 * 23 and out.enrolled_in_person.notna().all()
    out.to_csv(sys.argv[2]); print(out.groupby("year").sum().T.to_string())
