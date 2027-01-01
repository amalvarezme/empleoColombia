"""When does the decay of the phase plane say more than a walk without return? Share of samples in which the decay exceeds the 95th percentile of that walk,
23 cities, 24 or 71 quarters (79 without 2020 and 2021), four-quarter means standardized by city, survey error of 0.85 and 0.81 points correlated at 0.83.
Also: share of samples in which R is positive semidefinite, and power to see a rotation. Usage: python -I so3_phase_power.py"""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
C, N = 23, 400; K = np.linalg.cholesky([[1, .83], [.83, 1]]); SD = np.array([.85, .81])
def sample(T, back, turn, rng, burn=60):
    x = np.zeros((C, 2)); out = []; B = np.array([[-back, -turn], [turn, -back]])
    for t in range(T + burn):
        x = x + x @ B.T * (t >= 0) + rng.normal(size=(C, 2)) * .7
        if t >= burn: out.append(x)
    x = np.array(out); x = x + (rng.normal(size=(T, C, 2)) @ K.T) * SD
    m = (x[3:] + x[2:-1] + x[1:-2] + x[:-3]) / 4; q = (m - m.mean(0)) / m.std(0); A = np.linalg.lstsq(q[:-1].reshape(-1, 2), (q[1:] - q[:-1]).reshape(-1, 2), rcond=None)[0].T
    return -np.trace(A) / 2, abs(A[1, 0] - A[0, 1]) / 2, np.linalg.eigvalsh(-(A + A.T) / 2)[0] >= 0
def job(a):
    T, back, turn = a; rng = np.random.default_rng(1701); return a, np.array([sample(T, back, turn, rng) for _ in range(N)])
if __name__ == '__main__':
    J = [(T, b, 0.) for T in (24, 71) for b in (0., .05, .1, .2, .3)] + [(T, .1, w) for T in (24, 71) for w in (.05, .1)]
    with ProcessPoolExecutor(6) as ex: R = dict(ex.map(job, J))
    for (T, b, w), r in R.items():
        z = R[T, 0., 0.]; half = 'none' if not b else round(np.log(.5) / np.log(1 - b) / 4, 1)
        print(f'quarters {T}, return by quarter {b:.2f} (half-life in years {half}), turn {w:.2f} | median decay {np.median(r[:, 0]):.3f} | more decay than no return {(r[:, 0] > np.quantile(z[:, 0], .95)).mean():.2f} | rotation seen {(r[:, 1] > np.quantile(z[:, 1], .95)).mean():.2f} | R positive semidefinite {r[:, 2].mean():.2f}')
