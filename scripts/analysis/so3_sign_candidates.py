"""Which other input could have its sign imposed: sign of the data and of the stored reasons for each input. Exploratory.

Data: change of the rate four quarters ahead on the input, given the city, the season, the own levels and the growth series; without 2020-2021. Cities drawn again.
Reasons: share of city-quarters whose part of the forecast (one quarter ahead, free forecaster) has the sign of the slope of the input within the city."""
import sys
import numpy as np
sys.path.insert(0, "src")
from so3_baselines.panel import read
p = read("datasets/so3-city-panel/panel-2007-2026.csv"); u, e, q = p.rates; T, C = u.shape; yr = p.quarters // 4; s = p.quarters % 4; N = list(p.input_names)
G = [N.index(k) for k in ("activity_growth", "department_growth", "expected_growth")]
z = np.load("City-Margins/Results/real-2026-r2/nested_reasons.npz"); series = z["series"].tolist(); O = sorted({int(k.split()[0]) for k in z.files if k[0].isdigit()})
rng = np.random.default_rng(1701); calm = lambda t: (t < 2020) | (t > 2021)
print("%-24s %-42s %-22s %s" % ("input", "data: slope per 1 sd, 4 quarters: e [95%] / p / u", "to 2019: e / p / u", "reasons, corr with input: empl. margin / part. margin (+ raises u)"))
def fit(k, r, t, h, cs):
    x = p.inputs[k][t][:, cs]; ok = ~np.isnan(x)
    cols = [x, e[t][:, cs], q[t][:, cs]] + [p.inputs[g][t][:, cs] for g in G if g != k]
    cols = [np.nan_to_num(c) for c in cols]
    for c in range(1, len(cs)): m = np.zeros_like(x); m[:, c] = 1; cols.append(m)
    for j in range(4): cols.append(np.repeat((s[t] == j)[:, None].astype(float), len(cs), 1))
    A = np.stack([c[ok] for c in cols], 1); y = (r[t + h] - r[t])[:, cs][ok]
    return np.linalg.lstsq(A, y, rcond=None)[0][0] * np.nanstd(x)
for k, name in enumerate(N):
    out = []
    for keep in (calm, lambda y: y < 2020):
        t = np.array([i for i in range(4, T - 4) if keep(yr[i]) and keep(yr[i + 4]) and not np.isnan(p.inputs[k][i]).all()])
        if len(t) < 12: out.append(None); continue
        b = [fit(k, r, t, 4, np.arange(C)) for r in (e, q, u)]
        years = np.unique(yr[t]); boot = []
        for _ in range(60):
            w = rng.choice(years, len(years)); tt = np.concatenate([t[yr[t] == y] for y in w]); boot.append(fit(k, e, tt, 4, np.arange(C)))
        out.append((b, np.percentile(boot, [2.5, 97.5])))
    corr = "-"
    if name in series:
        j = series.index(name); f = np.array([z[f"{o} phi"][0, :, j] for o in O]); x = p.inputs[k][O]
        d = x - np.nanmean(x, 0); g = [f[..., m] - f[..., m].mean(0) for m in (0, 1)]
        corr = " / ".join("%.2f" % np.nanmean([np.corrcoef(np.nan_to_num(d[:, c]), a[:, c])[0, 1] if np.nanstd(d[:, c]) > 0 else np.nan for c in range(C)]) for a in g) + "  size %.3f" % np.abs(f).mean()
    show = lambda o: "-" if o is None else "%.2f [%.2f, %.2f] / %.2f / %.2f" % (o[0][0], *o[1], *o[0][1:])
    print("%-24s %-42s %-36s %s" % (name, show(out[0]), show(out[1]), corr))
