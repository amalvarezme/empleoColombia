"""Design-only power of the yearly minimum wage rises across the 23 cities (experiment E8, not yet run).
The dose and the noise of the outcomes are read apart: the outcome rows are shuffled before any product with the dose, so no effect is calculated or printed.
The legal wage moves once a year for the whole country, so the noise is drawn in two ways: city rows exchanged with signs, and year columns exchanged. The larger error counts.
Usage: python -I so3_wage_power.py <panel.csv>"""
import sys, numpy as np, pandas as pd
WAGE = {2007: 433700, 2008: 461500, 2009: 496900, 2010: 515000, 2011: 535600, 2012: 566700, 2013: 589500, 2014: 616000, 2015: 644350, 2016: 689455, 2017: 737717, 2018: 781242, 2019: 828116, 2020: 877803, 2021: 908526, 2022: 1000000, 2023: 1160000, 2024: 1300000, 2025: 1423500}
P = pd.read_csv(sys.argv[1]); P["year"] = P.quarter.str[:4].astype(int); P = P[P.year < 2026]
P["unemployment"] = 100 * (1 - P.employment / P.participation)
A = P.groupby(["city", "year"])[["employment", "participation", "unemployment"]].mean().unstack("year")
first = P[P.quarter.str.endswith("Q1")].set_index(["city", "year"]).relative_minimum_wage.unstack("year")
Y = [y for y in range(2009, 2026) if y not in (2020, 2021)]
bite = np.column_stack([first[y] * WAGE[y - 1] / WAGE[y] for y in Y]); rise = np.array([100 * (WAGE[y] / WAGE[y - 1] - 1) for y in Y])
D = bite * rise; n, m = D.shape; assert np.isfinite(D).all() and (n, m) == (23, 15)
city, year = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
def dummies(k): return np.eye(k.max() + 1)[k]
B = {"year effects": [dummies(year)], "city and year effects": [dummies(year), dummies(city)], "city and year effects, and the bite itself": [dummies(year), dummies(city), bite.reshape(-1, 1)]}
rng = np.random.default_rng(1701); print("rise by year", dict(zip(Y, rise.round(1)))); q = np.mean(np.subtract(*np.percentile(bite, [75, 25], axis=0))); unit = q * rise.mean(); print(f"unit: quartile distance of the bite {q:.3f} times the mean rise {rise.mean():.1f}%")
for tag, Z in B.items():
    Z = np.hstack(Z); Q, r = np.linalg.qr(Z); keep = np.abs(np.diag(r)) > 1e-9; Q = np.linalg.svd(Z, full_matrices=False)[0][:, :np.linalg.matrix_rank(Z)]
    x = D.reshape(-1); x = x - Q @ (Q.T @ x); left = (x @ x) / ((D - D.mean(0)) ** 2).sum()
    out = []
    for o in ("employment", "participation", "unemployment"):
        y = np.column_stack([A[o][k] - A[o][k - 1] for k in Y]).reshape(-1); e = (y - Q @ (Q.T @ y)).reshape(n, m); s = []
        for draw in (lambda: e[rng.permutation(n)] * rng.choice([-1, 1], (n, 1)), lambda: e[:, rng.permutation(m)] * rng.choice([-1, 1], (1, m))):
            s.append(np.std([x @ draw().reshape(-1) / (x @ x) for _ in range(1500)]) * unit)
        out.append(f"{o} {s[0]:.2f}/{s[1]:.2f}, detectable {2.8 * max(s):.2f}")
    print(f"{tag} (dose left {100 * left:.0f}%): standard error by cities/by years: " + "; ".join(out))
