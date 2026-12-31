"""As so3_h4_bound_v04.py, with manufacturing measured from 2008 to 2010, before the exposure of 2010 is over, as the panel of 29 December 2026 asked. H4: the smallest bound that a true zero meets in 80% of the samples, with the controls fixed in protocol v04.
Outcomes of 2007 to 2012 only. The test is the one of so3_h4_subsets.py, scaled for unequal variances: it gave the 2.5 and 2.7 of version 03. Payroll cut only: the controls of migration do not change. The slope of earlier changes on the exposure is removed and never shown.
Spread of the noise: residual changes over the same number of years, in every window inside 2007-2012. The mean unemployment rate of 2008-2011 overlaps those
windows, so the spread is given with that control in them and without it; the exposure is always cleaned of it.
Last figure: the smallest true effect, between quartiles of the dose, whose 95% interval leaves zero out in 80% of the samples.
Usage: python -I so3_h4_bound_v07.py <pre.csv> <so3_city_exposures.csv> <survey.csv of so3_survey_2007_2012.py>"""
import sys, unicodedata
from concurrent.futures import ProcessPoolExecutor
import numpy as np, openpyxl, pandas as pd
DEP = dict(zip('MEDELLIN BARRANQUILLA BOGOTA CARTAGENA TUNJA MANIZALES FLORENCIA POPAYAN VALLEDUPAR MONTERIA QUIBDO NEIVA RIOHACHA SANTA_MARTA VILLAVICENCIO PASTO CUCUTA ARMENIA PEREIRA BUCARAMANGA SINCELEJO IBAGUE CALI'.replace('SANTA_MARTA', 'SANTA-MARTA').split(), '05 08 11 13 15 17 18 19 20 23 27 41 44 47 50 52 54 63 66 68 70 73 76'.split())); DEP['SANTA MARTA'] = DEP.pop('SANTA-MARTA')
def load():
    p = pd.read_csv(sys.argv[1]); assert p.y.max() <= 2012; X = pd.read_csv(sys.argv[2], index_col=0); s = pd.read_csv(sys.argv[3]); assert s.y.max() <= 2012
    a = p.pivot_table(index='y', columns=['k', 'city'], values='v'); u = (100 * (1 - a['TO'] / a['TGP']))[X.index]
    X['manufacturing'] = s[s.y.isin([2008, 2009, 2010])].groupby('city').manufacturing.mean(); X['usual'] = u.loc[2008:2011].mean()
    return X, u.values
X, U = load(); CU = np.array(X.index != 'CUCUTA'); ALL = np.ones(23, bool); N, B = 1500, 1999
def row(job):
    name, k, z, d, h, controls, noise = job; rng = np.random.default_rng(1701); n = k.sum()
    R = lambda c: (lambda W: (np.eye(n) - W @ np.linalg.pinv(W), W.shape[1]))(np.column_stack([np.ones(n), *(X[i].values[k] for i in c)]))
    M, q = R(controls); ez, D = M @ X[z].values[k], M @ X[d].values[k]; f = (ez @ D) / (ez @ ez); r = ez @ D / np.sqrt((ez @ ez) * (D @ D))
    Mn, qn = R(noise); en = Mn @ X[z].values[k]; Rz = Mn - np.outer(en, en) / (en @ en)
    sd = np.sqrt(np.mean([((Rz @ (U[y + h] - U[y])[k]) ** 2).sum() / (n - qn - 1) for y in range(6 - h)])); iqr = np.subtract(*np.percentile(X[d].values[k], [75, 25]))
    P = np.array([ez[rng.permutation(n)] for _ in range(B)]); pv = lambda y: (1 + (np.abs(P @ y) / np.sqrt(P ** 2 @ y ** 2) >= np.abs(ez @ y) / np.sqrt(ez ** 2 @ y ** 2) - 1e-12).sum(0)) / (B + 1)
    e = M @ (sd * rng.normal(size=(n, N))); lo, hi = .3, 15.
    for _ in range(10):
        m = (lo + hi) / 2; ok = np.mean((pv(e - m / iqr * D[:, None]) <= .05) & (pv(e + m / iqr * D[:, None]) <= .05)); lo, hi = (lo, m) if ok >= .8 else (m, hi)
    lo, two = .3, 20.
    for _ in range(10):
        m = (lo + two) / 2; ok = np.mean(pv(e + m / iqr * D[:, None]) <= .05); lo, two = (lo, m) if ok >= .8 else (m, two)
    return f'{name:58s} n={n} spread of noise {sd:.2f}, dose left {D @ D / ((X[d].values[k] - X[d].values[k].mean()) ** 2).sum():.2f}, instrument and dose {r:.2f} | bound {hi:.2f} | effect told from zero {two:.2f}'
if __name__ == '__main__':
    print(X[['manufacturing', 'usual']].describe().loc[['min', '50%', 'max']].round(2).to_dict())
    print('correlations', X[['payroll_2010', 'payroll_2012', 'ven_2013', 'manufacturing', 'usual']].corr().round(2).to_dict('list'))
    a, b = ('payroll_2010', 'payroll_2012', 3), ('ven_2013', 'ven_2019', 5); pay, mig = ['ven_2013', 'manufacturing', 'usual'], ['payroll_2012', 'mining', 'usual']
    jobs = [('payroll, 2010 instrument, same control', ALL, *a, ['ven_2013'], ['ven_2013']),
            ('payroll, controls of version 04', ALL, *a, pay, pay), ('payroll, controls of version 04, noise without usual rate', ALL, *a, pay, pay[:2]), ('payroll, controls of version 04, without Cucuta', CU, *a, pay, pay)]
    with ProcessPoolExecutor(6) as ex: print(*ex.map(row, jobs), sep='\n')
