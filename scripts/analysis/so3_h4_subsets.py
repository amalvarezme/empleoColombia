"""H4 with and without Cucuta, without each region, and with region effects. Real exposures and pre-shock residual spread
(2007-2012), synthetic outcomes with a true effect of zero. Two reassignment tests: plain and scaled for unequal variances.
Prints, for each subset: share of the exposure left held by one city, level of each test, half-width, and the bound that the
interval meets in 80% of the samples. Usage: python -I so3_h4_subsets.py <pre.csv> <so3_city_exposures.csv> <migration|payroll> <folder of so3_regions.py>"""
import sys; sys.path.insert(0, sys.argv[4])
import numpy as np, pandas as pd
from so3_regions import load, REG
rng = np.random.default_rng(8); X = pd.read_csv(sys.argv[2], index_col=0); e, p, c, g = load(sys.argv[1]); X = X.loc[c]
u = pd.DataFrame(100 * (1 - e / p), columns=c).groupby(np.arange(24) // 4).mean().values; N, B = 1200, 999
z, d, o, h = ('ven_2013', 'ven_2019', 'payroll_2012', 5) if sys.argv[3] == 'migration' else ('payroll_2012', 'payroll_2012', 'ven_2013', 3)
iqr = np.subtract(*np.percentile(X[d], [75, 25])); g4 = np.where(g == 'Bogota', 'Eastern', g); all_ = np.ones(23, bool); cu = np.array(c) != 'CUCUTA'
def design(k, fe):
    W = [np.ones(k.sum()), X[o].values[k]] + ([(g4[k] == r).astype(float) for r in np.unique(g4[k])[1:]] if fe else []); W = np.column_stack(W)
    R = np.eye(k.sum()) - W @ np.linalg.pinv(W); return R, R @ X[z].values[k], np.linalg.matrix_rank(W)
def pv(P, ez, r, robust):
    a, b = np.abs(P @ r), np.abs(ez @ r)
    if robust: a, b = a / np.sqrt(P ** 2 @ r ** 2), b / np.sqrt(ez ** 2 @ r ** 2)
    return (1 + (a >= b - 1e-12).sum(0)) / (B + 1)
def row(name, k, fe=False):
    rng = np.random.default_rng(8)
    R, ez, q = design(k, fe); n = k.sum(); P = np.array([ez[rng.permutation(n)] for _ in range(B)]); D = X[d].values[k]; Dr = R @ D
    Rz = R - np.outer(ez, ez) / (ez @ ez)  # the pre-shock slope on exposure is removed and never shown
    sd = np.sqrt(np.mean([((Rz @ (u[y + h] - u[y])[k]) ** 2).sum() / (n - q - 1) for y in range(6 - h)]))
    top = np.argmax(np.abs(ez)); out = []
    for robust in (0, 1):
        lv = []
        for het in (1, 2, .5):
            s = np.full(n, 1.); s[top] = het; lv.append(np.mean(pv(P, ez, R @ (s[:, None] * rng.normal(size=(n, N))), robust) <= .05))
        rg = rng.normal(size=(5, N)); lab = np.unique(g, return_inverse=True)[1][k]
        lv.append(np.mean(pv(P, ez, R @ (np.sqrt(.3) * rg[lab] + np.sqrt(.7) * rng.normal(size=(n, N))), robust) <= .05))
        r0 = R @ (sd * rng.normal(size=(n, N))); lo, hi = .5, 12.
        for _ in range(9):
            m = (lo + hi) / 2; ok = np.mean((pv(P, ez, r0 - m / iqr * Dr[:, None], robust) <= .05) & (pv(P, ez, r0 + m / iqr * Dr[:, None], robust) <= .05)); lo, hi = (lo, m) if ok >= .8 else (m, hi)
        out.append(f"{'scaled' if robust else 'plain '} level {lv[0]:.3f}, top city x2 {lv[1]:.3f}, x0.5 {lv[2]:.3f}, regions correlated {lv[3]:.3f}; bound {hi:.1f}")
    return (f"{sys.argv[3]:9s} {name:22s} n={n} SD {sd:.2f} top {np.array(c)[k][top]} {(ez ** 2 / (ez @ ez)).max():.2f} | " + ' | '.join(out))
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    jobs = [('all', all_, False), ('without Cucuta', cu, False), ('region effects', all_, True), ('effects, no Cucuta', cu, True)] + [('without ' + r, g != r, False) for r in REG] + [('no Cucuta, no ' + r, cu & (g != r), False) for r in REG] + [('only ' + r, g == r, False) for r in REG if (g == r).sum() >= 7]
    with ProcessPoolExecutor(6) as ex: print(*ex.map(row, *zip(*jobs)), sep='\n')
