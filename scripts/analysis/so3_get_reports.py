"""Files of E4 and E6 that were missing on 29 December 2026: city reports of DANE (ICER, 2013 to 2015) and the survey months of January to September 2026.

python -I so3_get_reports.py survey|reports        one request at a time, with pauses; the site answers 429 when asked quickly.
Names of the reports change by year: those of 2013 are the ones linked in the page of the ICER; for 2014 and 2015 the spellings below are tried.
Data source: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co. The files stay on this computer."""
import re, subprocess, sys, time, zipfile
from pathlib import Path
OUT, SITE = Path.home() / ".cache/so3-sources", "https://www.dane.gov.co"
SURVEY = {1: 24530, 2: 24594, 3: 24674, 4: 24703, 5: 24731, 6: 24760, 7: 24791, 8: 24811, 9: 24884}
NAMES = {"antioquia": "Antioquia", "atlantico": "Atlantico", "bogota": "Bogota_Cundinamarca Bogota Bogota_Cund Cundinamarca", "bolivar": "Bolivar", "boyaca": "Boyaca", "caldas": "Caldas", "caqueta": "Caqueta", "cauca": "Cauca",
         "cesar": "Cesar", "cordoba": "Cordoba", "choco": "Choco", "huila": "Huila", "guajira": "La_Guajira Guajira laguajira LaGuajira", "magdalena": "Magdalena", "meta": "Meta", "narino": "Narino", "norte_santander": "Norte_Santander Norte_de_Santander NorteSantander Nte_Santander",
         "quindio": "Quindio", "risaralda": "Risaralda", "santander": "Santander", "sucre": "Sucre", "tolima": "Tolima", "valle": "Valle_Cauca Valle_del_Cauca Valle ValleCauca"}


def get(url, path):
    """True if a file with the expected first bytes was stored."""
    part = path.with_suffix(".part")
    for wait in (0, 30, 60, 120):
        time.sleep(wait + 1.2)
        code = subprocess.run(["curl", "-sL", "-m", "900", "-A", "Mozilla/5.0", "-o", part, "-w", "%{http_code}", url], capture_output=True, text=True).stdout
        if code != "429":
            break
    good = code == "200" and part.exists() and part.read_bytes()[:4] == (b"%PDF" if path.suffix == ".pdf" else b"PK\x03\x04")
    part.replace(path) if good else part.unlink(missing_ok=True)
    return good


def survey():
    for m, i in SURVEY.items():
        p = OUT / f"geih/2026-{m:02d}.zip"
        ok = p.exists() or get(f"https://microdatos.dane.gov.co/index.php/catalog/900/download/{i}", p)
        print(p.name, "ok" if ok and zipfile.ZipFile(p).testzip() is None else "MISSING", p.stat().st_size if ok else "", flush=True)


def reports():
    page = subprocess.run(["curl", "-sL", "-A", "Mozilla/5.0", SITE + "/index.php/estadisticas-por-tema/informacion-regional/informe-de-coyuntura-economica-regional-icer"], capture_output=True).stdout.decode("utf-8", "replace")
    linked = set(re.findall(r"/files/icer/2013/ICER_[A-Za-z_]+?_?_?(?:20)?13\.pdf", page))
    for year in (2013, 2014, 2015):
        for d, names in NAMES.items():
            p = OUT / f"icer/{d}-{year}.pdf"
            if p.exists():
                continue
            if year == 2013:
                stem = lambda u: re.sub(r"[^a-z]", "", u.split("ICER_")[1].lower().replace("pdf", ""))
                urls = [u for n in names.split() for u in linked if stem(u) == re.sub(r"[^a-z]", "", n.lower())]
            else:
                urls = [f"/files/icer/{year}/ICER_{n}{s}{year}.pdf" for n in names.split() for s in ("", "_")]
            hit = next((u for u in urls if get(SITE + u, p)), None)
            print(p.name, hit or "NOT FOUND", flush=True)


if __name__ == "__main__":
    {"survey": survey, "reports": reports}[sys.argv[1]]()
