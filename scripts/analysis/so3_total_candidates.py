"""Would it help that the cities add up to a forecast of the total of the 23 cities? Exploratory, on the forecasts with the sign of growth.

The total of unemployment and participation is forecast with AutoETS on its own history up to each origin, with the weights of the origin.
Every city is then moved by the same points (all, or half) so that the total agrees. Without targets of 2020-2021."""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter("ignore"); sys.path[:0] = ["src", "scripts/analysis"]
from statsforecast.models import AutoETS
from City_Margins_Benchmark import score as K
from so3_baselines.panel import read, scored
from so3_signed_growth import PANEL, joined
p = read(PANEL); U, E, P = 0, 1, 2; T = len(p.quarters); q = p.quarters; m = scored(p)
F = K.versions(p, joined(Path.home() / ".cache/so3-runs/signed", p, "signed", 5)[:, :, :, 0])["reference"]
w = p.labor_force; pop = w / p.rates[P]
total = {U: (w * p.rates[U]).sum(1) / w.sum(1), P: (pop * p.rates[P]).sum(1) / pop.sum(1)}
O = [t for t in range(23, T - 1) if np.isfinite(w[:t + 1]).all()]
ets = {r: {t: AutoETS(season_length=4).fit(total[r][:t + 1]).predict(4)["mean"] for t in O} for r in total}
rng = np.random.default_rng(1701)
for r, name in ((U, "unemployment"), (P, "participation")):
    for h in range(1, 5):
        t = np.array([k for k in O if k + h < T and m[k + h] and np.isfinite(F[r, k, :, h - 1]).all()]); W = w if r == U else pop
        f, y = F[r, t, :, h - 1], p.rates[r][t + h]
        added = (W[t] * f).sum(1) / W[t].sum(1); goal = np.array([ets[r][k][h - 1] for k in t]); obs = total[r][t + h]
        a = {s: np.abs(f + s * (goal - added)[:, None] - y).mean(1) for s in (0, .5, 1)}
        yr = q[t + h] // 4; years = np.unique(yr); B = []
        for _ in range(1000):
            i = np.concatenate([np.flatnonzero(yr == k) for k in rng.choice(years, len(years))]); B.append([(a[s] - a[0])[i].mean() for s in (.5, 1)])
        lo, hi = np.percentile(B, [2.5, 97.5], 0)
        print(f"{name} h{h} n{len(t)}: city error {a[0].mean():.3f}; half {a[.5].mean() - a[0].mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]; all {a[1].mean() - a[0].mean():+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] | total: cities added {np.abs(added - obs).mean():.3f} (bias {(added - obs).mean():+.3f}), AutoETS {np.abs(goal - obs).mean():.3f}")
