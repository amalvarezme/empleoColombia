"""City figures from the household survey, 2007 to 2012 only: share of the employed who pay no pension contribution, wage percentile, manufacturing share and rates.
Original files of 2007 to 2009 (urban part, area code of the 23 cities, weights of the 2018 census in fex2018.zip) and spliced files of 2010 to 2012. A file of a later year is refused.
About 60 rows of 2008 hold the separator inside a free text and are left out.
Usage: python -I so3_survey_2007_2012.py <folder with 2007/, 2008/, 2009/, E2010.zip, E2011.zip, E2012.zip> <out.csv>"""
import functools, io, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
CITY = {5: 'MEDELLIN', 8: 'BARRANQUILLA', 11: 'BOGOTA', 13: 'CARTAGENA', 15: 'TUNJA', 17: 'MANIZALES', 18: 'FLORENCIA', 19: 'POPAYAN', 20: 'VALLEDUPAR', 23: 'MONTERIA', 27: 'QUIBDO', 41: 'NEIVA', 44: 'RIOHACHA', 47: 'SANTA MARTA', 50: 'VILLAVICENCIO', 52: 'PASTO', 54: 'CUCUTA', 63: 'ARMENIA', 66: 'PEREIRA', 68: 'BUCARAMANGA', 70: 'SINCELEJO', 73: 'IBAGUE', 76: 'CALI'}
M = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']
KEY = ['DIRECTORIO', 'SECUENCIA_P', 'ORDEN']
@functools.lru_cache(1)
def weights(y):
    z = zipfile.ZipFile(f'{D}/{y}/fex2018.zip'); b = z.read([i for i in z.namelist() if i.endswith('.csv')][0]); s = ';' if b[:200].count(b';') > 3 else ','
    f = pd.read_csv(io.BytesIO(b), sep=s, encoding='latin-1', dtype=str); f.columns = [c.replace('ï»¿', '').strip().upper() for c in f.columns]
    f = f.rename(columns={'FEX_C18': 'FEX_C'})[KEY + ['FEX_C', 'MES']].apply(lambda v: pd.to_numeric(v.str.replace(',', '.'), errors='coerce')); return f.drop_duplicates(KEY + ['MES'])
def month(y, m):
    assert 2007 <= y <= 2012
    if y < 2010: w = zipfile.ZipFile(f'{D}/{y}/{m:02d}.zip')
    else:
        z = zipfile.ZipFile(f'{D}/E{y}.zip'); w = zipfile.ZipFile(io.BytesIO(z.read([i for i in z.namelist() if i.endswith('.zip') and M[m - 1].lower() in i.lower()][0])))
    def table(pattern, columns):
        n = [i for i in w.namelist() if re.search(pattern, i.split('/')[-1], re.I) and i.lower().endswith('.csv') and not re.search('des?ocup|inact', i, re.I)]
        if y < 2010: n = [i for i in n if re.match('cabecera', i.split('/')[-1], re.I)]
        assert len(n) == 1, (y, m, pattern, n); b = w.read(n[0]); s = ';' if b[:400].count(b';') > 5 else ','
        d = pd.read_csv(io.BytesIO(b), sep=s, encoding='latin-1', dtype=str, on_bad_lines='skip'); d.columns = [c.replace('ï»¿', '').strip().upper() for c in d.columns]
        d = d[[c for c in columns if c in d]].copy()
        for c in d: d[c] = pd.to_numeric(d[c].astype(str).str.strip().str.replace(',', '.'), errors='coerce')
        return d
    W = ['FEX_C_2011', 'FEX_C']; p = table('caracter', KEY + ['P6040', 'AREA', *W]); o = table('ocupad', KEY + ['P6920', 'P6430', 'P6500', 'INGLABO', 'RAMA2D', 'AREA', *W]); u = None
    n = [i for i in w.namelist() if re.search('des?ocup', i.split('/')[-1], re.I) and i.lower().endswith('.csv') and (y >= 2010 or re.match('cabecera', i.split('/')[-1], re.I))]
    b = w.read(n[0]); s = ';' if b[:400].count(b';') > 5 else ','; u = pd.read_csv(io.BytesIO(b), sep=s, encoding='latin-1', dtype=str, on_bad_lines='skip'); u.columns = [c.replace('ï»¿', '').strip().upper() for c in u.columns]
    u = u[[c for c in u if c in (*KEY, 'AREA', *W)]].apply(lambda v: pd.to_numeric(v.astype(str).str.replace(',', '.'), errors='coerce'))
    if y < 2010:
        f = weights(y); f = f[f.MES == m]; p, o, u = (d.drop(columns=[c for c in W if c in d]).merge(f[KEY + ['FEX_C']], on=KEY, how='left') for d in (p, o, u))
    for d in (p, o, u): d['w'] = d[[c for c in W if c in d][0]]; assert d.w[d.AREA.isin(CITY)].isna().mean() < .001, (y, m, d.w.isna().mean()); d['city'] = d.AREA.map(CITY); d['y'], d['m'] = y, m
    return p.dropna(subset='city')[['y', 'm', 'city', 'w', 'P6040']], o.dropna(subset='city').reindex(columns=['y', 'm', 'city', 'w', 'P6920', 'P6430', 'P6500', 'RAMA2D']), u.dropna(subset='city')[['y', 'm', 'city', 'w']]
def pct(v, w, q):
    i = np.argsort(v.values); c = np.cumsum(w.values[i]); return v.values[i][np.searchsorted(c, q * c[-1])]
if __name__ == '__main__':
    jobs = [(y, m) for y in range(2007, 2013) for m in range(1, 13)]
    with ProcessPoolExecutor(5) as ex: got = list(ex.map(month, *zip(*jobs)))
    p, o, u = (pd.concat(x) for x in zip(*got)); p = p[p.P6040 >= 10]
    print('employed interviews', len(o), 'cities by year', o.groupby('y').city.nunique().to_dict())
    print('answers to the pension question by year, share of interviews', o.assign(a=o.P6920.fillna(-1)).groupby('y').a.value_counts(normalize=True).unstack().round(4).to_dict('index'))
    print('no answer by position', o[o.P6920.isna()].groupby('y').P6430.value_counts().unstack().to_dict('index'))
    rows = []
    for (y, c), g in o.groupby(['y', 'city']):
        k = g[g.P6920.notna()]; s = g[g.P6430.isin([1, 2]) & (g.P6500 > 99)]
        e, d = g.w.sum() / 12, u[(u.y == y) & (u.city == c)].w.sum() / 12
        rows.append((y, c, len(g), 100 * k.w[k.P6920 == 2].sum() / k.w.sum(), 100 * k.w[k.P6920 != 1].sum() / k.w.sum(), pct(s.P6500, s.w, .7), len(s), 100 * g.w[g.RAMA2D.between(15, 37)].sum() / g.w[g.RAMA2D.notna()].sum(), g.RAMA2D.isna().mean(), 100 * d / (d + e)))
    r = pd.DataFrame(rows, columns=['y', 'city', 'n', 'no_pension', 'no_pension_or_retired', 'wage70', 'n_wage', 'manufacturing', 'no_branch', 'unemployment']); r.to_csv(OUT, index=False)
    for k in ('no_pension', 'no_pension_or_retired', 'wage70', 'manufacturing', 'no_branch', 'unemployment', 'n'): print(k, 'median of cities by year', r.groupby('y')[k].median().round(3).to_dict(), 'range 2012', r[r.y == 2012][k].min().round(2), r[r.y == 2012][k].max().round(2))
