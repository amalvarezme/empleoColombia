"""Usual and recent unemployment with terms for the quarter of the year.

The usual rate is a mean of the same quarter of earlier years, so it carries the season, and so does the change to be explained.
This repeats `readings.usual_recent` as stored and with three indicators of the quarter at the origin, on the same cases and draws.
Usage: so3_usual_season.py <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from City_Margins_Benchmark import readings as Z

F = ROOT / "City-Margins/Results/real-2026-r3"
stored = json.loads((F / "readings/readings.json").read_text())
panel = Z.until(Z.read(ROOT / "datasets/so3-city-panel/panel-2007-2026.csv"), stored["last quarter"])
forecasts = Z.versions(panel, np.load(F / "forecasts.npz")["changes"])["reference"]
u, e, p = panel.rates
least, draws = stored["settings"]["least years of the usual state"], stored["settings"]["draws"]
ubar = Z.usual(u, panel.quarters, least)
calm = ~np.isin(panel.quarters, Z.PANDEMIC)
T, C = u.shape
part = np.array([int(panel.label(t)[-1]) for t in range(T)])


def slopes(y, base, d, w, season):
    x = [np.ones_like(base), base, d] + ([(season == q).astype(float) for q in (2, 3, 4)] if season is not None else [])
    x = np.column_stack(x)
    a, b = np.einsum("...n,ni,nj->...ij", w, x, x), np.einsum("...n,ni,n->...i", w, x, y)
    return np.linalg.solve(a, b[..., None])[..., 1:3, 0]


out = {"what": __doc__.strip().splitlines()[0], "draws": draws, "seed": Z.SEED}
for h in (1, 4):
    f = forecasts[..., h - 1]
    ok = np.zeros(u.shape, bool)
    ok[:T - h] = (calm[:T - h] & calm[h:])[:, None]
    ok &= ~np.isnan(ubar) & ~np.isnan(f[Z.U])
    t, c = np.nonzero(ok)
    base, d = ubar[t, c], u[t, c] - ubar[t, c]
    w = Z.redrawn(Z.years(panel)[t], C, draws, Z.SEED)[:, np.arange(len(t)), c]
    row = {"cases": len(t), "origins": len(np.unique(t))}
    for kind, (e1, p1) in {"observed": (e[t + h, c], p[t + h, c]), "forecast": (f[Z.E, t, c], f[Z.P, t, c])}.items():
        me, mp = Z.margins(e[t, c], p[t, c], e1, p1)
        for name, y in {"unemployment": me + mp, "employment margin": me, "participation margin": mp}.items():
            for how, season in {"as stored": None, "with quarter terms": part[t]}.items():
                s, S = slopes(y, base, d, np.ones(len(t)), season), slopes(y, base, d, w, season)
                row.setdefault(how, {}).setdefault(kind, {})[name] = {
                    "usual": [float(s[0]), *Z.interval(S[:, 0])], "distance": [float(s[1]), *Z.interval(S[:, 1])],
                    "distance minus usual": [float(s[1] - s[0]), *Z.interval(S[:, 1] - S[:, 0])]}
    out[str(h)] = row
    old = stored["usual and recent"][str(h)]
    # Slope expected from survey error alone: its covariance is that of the stored reading, over the variance of the distance left by the other terms.
    left = lambda x: (d - x @ np.linalg.lstsq(x, d, rcond=None)[0]).var()
    one = np.column_stack([np.ones_like(base), base])
    ratio = left(one) / left(np.column_stack([one] + [(part[t] == q).astype(float) for q in (2, 3, 4)]))
    row["survey error alone, slope on the distance, with quarter terms"] = {k: v * ratio for k, v in old["survey error alone, slope on the distance"].items()}
    assert old["cases"] == len(t)
    for k in ("unemployment", "employment margin"):
        assert abs(old["observed"]["usual"][k]["slope"] - row["as stored"]["observed"][k]["usual"][0]) < 1e-9
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
for h in ("1", "4"):
    print(h, out[h]["survey error alone, slope on the distance, with quarter terms"])
    for how in ("as stored", "with quarter terms"):
        for kind, v in out[h][how].items():
            for name, z in v.items():
                print(h, how, kind, name, {k: "%.2f [%.2f, %.2f]" % tuple(x) for k, x in z.items()})
