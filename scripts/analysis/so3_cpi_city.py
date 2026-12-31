import sys, re, unicodedata
from pathlib import Path
import pandas as pd
def norm(s): return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii","ignore").decode().lower())
out = {}
for y in range(7, 17):
    for m in ("mar","jun","sep","dic"):
        f = Path(sys.argv[1]) / f"{m}{y:02d}.xlsx"
        if not f.exists(): print("missing", f.name); continue
        found = None
        for n, d in pd.read_excel(f, sheet_name=None, header=None).items():
            txt = " ".join(map(str, d.iloc[:8].values.ravel())).lower()
            if "ingresos bajos" in txt and ("doce meses" in txt or "anual" in txt) and d.astype(str).apply(lambda c: c.map(norm).str.startswith("manizales")).any().any():
                found = (n, d); break
        if not found: print(f.name, "no table"); continue
        n, d = found
        cells = lambda i: [norm(v) for v in d.iloc[i]]
        head = next(i for i in range(12) if 'mensual' in cells(i) and {'docemeses','anual'} & set(cells(i)))
        col = next(j for j, v in enumerate(cells(head)) if v in ('docemeses','anual'))
        row = {}
        for i in range(head + 1, len(d)):
            lab = next((v for v in d.iloc[i] if isinstance(v, str) and norm(v)), None)
            v = pd.to_numeric(d.iloc[i, col], errors="coerce")
            if lab and len(norm(lab)) < 25 and pd.notna(v): row[norm(lab)] = float(v)
        out[f"20{y:02d}{m}"] = row
        print(f.stem, n, "col", col, "rows", len(row), {k: round(row[k], 2) for k in ("nacional","manizales","pasto","sincelejo") if k in row})
t = pd.DataFrame(out).T
print(t.notna().sum().to_string())
t.to_csv(sys.argv[2])
