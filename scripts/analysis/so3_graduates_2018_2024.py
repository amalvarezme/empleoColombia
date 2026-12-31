"""Graduates of 2018 to 2024, from the yearly files of the Ministry of Education (SNIES), as one file with the columns and words of the 2001 to 2017 file: capitals, no accents.
Usage: python -I so3_graduates_2018_2024.py <folder with graduados-2018.xlsx ... graduados-2024.xlsx> <out.csv>"""
import re, sys, unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import openpyxl, pandas as pd
WANT = {"instituciondeeducacionsuperiories": "institucion", "sectories": "sectories", "nivelacademico": "nivelacademico", "niveldeformacion": "niveldeformacion", "metodologia": "metodologia", "modalidad": "metodologia",
        "areadeconocimiento": "areadeconocimiento", "codigodelmunicipioprograma": "codigodelmunicipioprograma", "cdigodelmunicipioprograma": "codigodelmunicipioprograma", "ano": "ano", "graduados": "graduados"}
def bare(s): return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
def plain(s): return re.sub("[^a-z]", "", bare(s).lower())
def year(y):
    for s in openpyxl.load_workbook(Path(sys.argv[1]) / f"graduados-{y}.xlsx", read_only=True).worksheets:
        head, out = None, []
        for i, r in enumerate(s.iter_rows(values_only=True)):
            if head is None:
                if i > 20: break
                p = [plain(x) for x in r]
                if "graduados" in p and "ano" in p: head = {WANT[k]: j for j, k in enumerate(p) if k in WANT}
                continue
            if r[head["graduados"]] is not None and str(r[head["ano"]]).split(".")[0] == str(y): out.append([re.sub(r"\s+", " ", bare(r[j])).strip().upper() for j in head.values()])
        if head: assert len(head) == 9, (y, head); return pd.DataFrame(out, columns=list(head))
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(year, range(2018, 2025)))
    for c in ("ano", "graduados", "codigodelmunicipioprograma"): d[c] = pd.to_numeric(d[c]).astype("Int64")
    d = d.groupby([c for c in d if c != "graduados"], dropna=False, as_index=False).graduados.sum(); d.to_csv(sys.argv[2], index=False)
    print(d.groupby("ano").graduados.sum().to_dict())
    for c in ("sectories", "nivelacademico", "niveldeformacion", "metodologia", "areadeconocimiento"): print(c, d.groupby(c, dropna=False).graduados.sum().to_dict())
