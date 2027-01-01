"""Would a constraint of return to the usual level (the dissipation of PSANH) help? Forecasts of the version with signs against what happened. Exploratory."""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter("ignore"); sys.path[:0] = ["src", "scripts/analysis"]
from City_Margins_Benchmark import score as K
from so3_baselines.panel import read, scored
from so3_signed_growth import PANEL, joined
p = read(PANEL); U, E, P = 0, 1, 2; T = len(p.quarters); q = p.quarters; m = scored(p)
s = joined(Path.home() / ".cache/so3-runs/signed", p, "signed", 5)[:, :, :, 0]; F = K.versions(p, s)["reference"]
for h in (1, 4):
    dev, f, y, yr = {r: [] for r in range(3)}, {r: [] for r in range(3)}, {r: [] for r in range(3)}, []
    for t in range(23, T - h):
        if not m[t + h] or 2020 <= q[t] // 4 <= 2021: continue
        past = [k for k in range(0, t + 1) if not 2020 <= q[k] // 4 <= 2021]
        same = [k for k in past if q[k] % 4 == q[t] % 4]; next_ = [k for k in past if q[k] % 4 == (q[t] + h) % 4]
        for r in range(3):
            season = p.rates[r][next_].mean(0) - p.rates[r][same].mean(0)
            dev[r].append(p.rates[r][t] - p.rates[r][same].mean(0)); f[r].append(F[r, t, :, h - 1] - p.rates[r][t] - season); y[r].append(p.rates[r][t + h] - p.rates[r][t] - season)
        yr.append(q[t] // 4)
    for r, n in ((U, "unemployment"), (P, "participation")):
        d, a, b = (np.array(k[r]) for k in (dev, f, y)); g = lambda v: (d * v).sum() / (d * d).sum(); far = np.abs(d) > 2; away = far & (np.sign(a) == np.sign(d)) & (np.abs(a) > .25)
        yy = np.array(yr); rng = np.random.default_rng(1); B = []
        for _ in range(500):
            i = np.concatenate([np.flatnonzero(yy == k) for k in rng.choice(np.unique(yy), len(np.unique(yy)))]); B.append(((d[i] * a[i]).sum() - (d[i] * b[i]).sum()) / (d[i] ** 2).sum())
        zero = np.where(away, 0, a)
        print(f"h {h} {n}: return per point of distance: forecast {g(a):.2f}, observed {g(b):.2f}, difference {g(a) - g(b):.2f} [{np.percentile(B, 2.5):.2f}, {np.percentile(B, 97.5):.2f}] | far {far.mean():.0%}, forecast moves farther away {away.sum() / far.sum():.1%} of them, right sign then {(np.sign(b[away]) == np.sign(d[away])).mean():.0%} | error {np.abs(a - b).mean():.3f}, if those stayed {np.abs(zero - b).mean():.3f}")
# coherence with the total of the 23 cities
w = p.labor_force; n = 0
for h in (1, 4):
    t = np.array([k for k in range(23, T - h) if m[k + h]]); W = w[t + h]; pop = W / p.rates[P][t + h]  # working-age population by city
    pw = w[t] / p.rates[P][t]; un = (pw * F[P, t, :, h - 1] * F[U, t, :, h - 1]).sum(1) / (pw * F[P, t, :, h - 1]).sum(1); obs = (W * p.rates[U][t + h]).sum(1) / W.sum(1)
    print(f"h {h} total of the 23 cities, error of the added city forecasts {np.abs(un - obs).mean():.3f}, bias {(un - obs).mean():.3f}; same rate as today {np.abs((w[t] * p.rates[U][t]).sum(1) / w[t].sum(1) - obs).mean():.3f}; same quarter last year {np.abs((w[t + h - 4] * p.rates[U][t + h - 4]).sum(1) / w[t + h - 4].sum(1) - obs).mean():.3f}")
