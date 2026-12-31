"""Phase planes of the 23 cities, 2007 to 2012, with the split A = J - R of the first study, against what survey error and a walk without return give by themselves.
Planes: (employment, participation), the state of the two margins; (growth of permits, unemployment), where the first series does not come from the survey.
Series: means of four quarters, standardized by city on the span, as in the first study; one step is one quarter. Fit pooled over cities.
References, 400 draws each: (a) constant city plus survey error; (b) walk without return, with the spread of the data, plus survey error. Both go through the same means and scales.
Survey error of a quarter: binomial with 1.5 as design effect, on persons of working age interviewed (n of the employed over the employment rate); errors of the two rates correlated because the employed are active.
Second part, on synthetic numbers: the energy change of the forecast divides exactly among the inputs.
Usage: python -I so3_phase_planes.py <pre.csv> <survey.csv> <anex-ELIC-SerieTipoBaseMun.xlsx or ->"""
import sys, itertools, math
import numpy as np, pandas as pd
rng = np.random.default_rng(1701)
d = pd.read_csv(sys.argv[1]); assert d.y.max() <= 2012
d['t'] = d.y * 4 + d.q.map({'ENE-MAR': 0, 'ABR-JUN': 1, 'JUL-SEP': 2, 'OCT-DIC': 3}); w = {k: d[d.k == k].pivot(index='t', columns='city', values='v') for k in ('TO', 'TGP')}
E, P = w['TO'].values, w['TGP'].values; T, C = E.shape; city = list(w['TO'].columns)
s = pd.read_csv(sys.argv[2]); n = np.repeat(s.pivot(index='y', columns='city', values='n')[city].values / 4, 4, 0) / (E / 100)
sd_e, sd_p = (np.sqrt(1.5 * r * (100 - r) / n) for r in (E, P)); rho = np.sqrt(E / 100 * (1 - P / 100) / (P / 100 * (1 - E / 100)))
def error():
    a, b = rng.normal(size=(2, T, C)); return sd_e * a, sd_p * (rho * a + np.sqrt(1 - rho ** 2) * b)
ma = lambda x: (x[3:] + x[2:-1] + x[1:-2] + x[:-3]) / 4
z = lambda x: (x - x.mean(0)) / x.std(0)
def fit(x, y, cities=None):
    q = np.stack([z(ma(x)), z(ma(y))], -1); q = q if cities is None else q[:, cities]; a, b = q[:-1].reshape(-1, 2), (q[1:] - q[:-1]).reshape(-1, 2); return np.linalg.lstsq(a, b, rcond=None)[0].T
def read(A):
    ev = np.linalg.eigvals(A); r = np.linalg.eigvalsh(-(A + A.T) / 2); return np.array([-np.trace(A) / 2, (A[1, 0] - A[0, 1]) / 2, abs(ev[0].imag), r[0], r[1], np.abs(1 + ev).max()])
NAMES = ['decay', 'rotation', 'frequency', 'smallest of R', 'largest of R', 'largest modulus of I+A']
U = lambda e, p: 100 * (1 - e / p)
def walk(x, sd):
    """Walk whose quarterly steps have the variance of the data left after the season and twice the survey error."""
    st = x[4:] - x[:-4]; v = np.maximum((st.var(0) - 2 * (sd ** 2).mean(0)) / 4, 1e-4); return x.mean(0) + np.cumsum(rng.normal(size=(T, C)) * np.sqrt(v), 0)
def report(name, x, y, sims):
    o = read(fit(x, y)); b = np.array([read(fit(x, y, rng.integers(0, C, C))) for _ in range(400)]); print(f'\n{name}: A = {fit(x, y).round(3).tolist()}')
    ref = {k: np.array([read(fit(*f())) for _ in range(400)]) for k, f in sims.items()}
    for i, nm in enumerate(NAMES): print(f'  {nm:24s} {o[i]:+.3f} cities drawn again [{np.quantile(b[:, i], .025):+.3f}, {np.quantile(b[:, i], .975):+.3f}] | ' + ' | '.join(f'{k} {np.median(r[:, i]):+.3f} [{np.quantile(r[:, i], .025):+.3f}, {np.quantile(r[:, i], .975):+.3f}]' for k, r in ref.items()))
    print('  share with R positive semidefinite:', 'cities drawn again', (b[:, 3] >= 0).mean(), {k: float((r[:, 3] >= 0).mean()) for k, r in ref.items()})
season = lambda x: np.tile(np.stack([x[i::4].mean(0) for i in range(4)]) - x.mean(0), (T // 4, 1))
def constant(): a, b = error(); return E.mean(0) + season(E) + a, P.mean(0) + season(P) + b
def noreturn(): a, b = error(); return walk(E, sd_e) + season(E) + a, walk(P, sd_p) + season(P) + b
print('survey error of a quarter, median of cities: employment', np.median(sd_e).round(2), 'participation', np.median(sd_p).round(2), 'correlation', np.median(rho).round(2))
print('share of the variance of the four-quarter means that survey error alone would give: employment', np.median((ma(sd_e ** 2) / 4).mean(0) / ma(E).var(0)).round(2), 'participation', np.median((ma(sd_p ** 2) / 4).mean(0) / ma(P).var(0)).round(2))
report('Employment and participation', E, P, {'constant': constant, 'no return': noreturn})
# exact division of the energy: H = |z|^2/2, z = (state - usual) / scale; change = mean z . change of z; parts of the inputs from the Shapley parts of the two rates
J = 6; W = rng.normal(size=(2, J)); V = rng.normal(size=(2, J, J)) * .1; f = lambda x: np.array([55., 63.]) + W @ x + np.einsum('kij,i,j->k', V, x, x)
case, past = rng.normal(size=J), rng.normal(size=(3, J)); usual, scale = np.array([54., 62.]), np.array([1.2, 1.0]); last = np.array([54.6, 63.1]); phi = np.zeros((2, J))
for r in past:
    v = {S: f(np.where([j in S for j in range(J)], case, r)) for k in range(J + 1) for S in itertools.combinations(range(J), k)}
    for j in range(J):
        for S in v:
            if j not in S: phi[:, j] += math.factorial(len(S)) * math.factorial(J - 1 - len(S)) / math.factorial(J) * (v[tuple(sorted(S + (j,)))] - v[S]) / 3
base = np.mean([f(r) for r in past], 0) - last; z0, z1 = (last - usual) / scale, (f(case) - usual) / scale; mid = (z0 + z1) / 2
print('\nenergy residual', abs((z1 @ z1 - z0 @ z0) / 2 - (mid @ (base / scale) + sum(mid @ (phi[:, j] / scale) for j in range(J)))))
