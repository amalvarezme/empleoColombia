"""Do the reasons of each series keep their sign when the sign of growth is imposed? Stored runs only, exploratory, no verdict.

Compares nested_reasons.npz of the version under the identity alone (real-2026-r2) and of the constrained one (real-2026-r3), and repeats
the agreement with the causal graph (proposal, Eq. 26) without the three growth arrows, whose sign is now imposed."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so3_nested_readings import ROOT, RESULTS, load, deltas, agreement, E  # noqa: E402
from so3_baselines.panel import read  # noqa: E402

GROWTH = ("activity_growth", "department_growth", "expected_growth")
panel = read(ROOT / "datasets/so3-city-panel/panel-2007-2026.csv")
a, b, zero = (load(RESULTS / f) for f in ("real-2026-r2", "real-2026-r3", "synthetic-v04-r3/none"))
assert a["series"] == b["series"] and a["cities"] == b["cities"]
at = [o for o in a["origins"] if o in b["origins"]]
ia, ib = [a["origins"].index(o) for o in at], [b["origins"].index(o) for o in at]
x, y, sx, sy = a["phi"][ia, 0], b["phi"][ib, 0], a["confirmed"][ia].astype(bool), b["confirmed"][ib].astype(bool)
d = deltas(panel, b)[ib]
print("quarters", len(at), "of", len(a["origins"]), len(b["origins"]))
rows = {}
for j, s in enumerate(b["series"]):
    for m, name in enumerate(("employment", "participation")):
        p, q, both = x[:, :, j, m].ravel(), y[:, :, j, m].ravel(), (sx[:, :, j, m] & sy[:, :, j, m]).ravel()
        g = np.sign(d[:, :, j]).ravel()
        rows[f"{s}, {name}"] = dict(size=[np.abs(p).mean(), np.abs(q).mean()], correlation=np.corrcoef(p, q)[0, 1], same=np.mean(np.sign(p) == np.sign(q)),
                                    both=both.mean(), same_both=np.mean((np.sign(p) == np.sign(q))[both]) if both.any() else None,
                                    plus=[np.mean((np.sign(p) * g)[g != 0] > 0) if s in panel.input_names else None, np.mean((np.sign(q) * g)[g != 0] > 0) if s in panel.input_names else None])
        r = rows[f"{s}, {name}"]
        print(f"{s[:26]:27s}{name[:5]:6s} size {r['size'][0]:.3f} {r['size'][1]:.3f}  corr {r['correlation']:+.2f}  same sign {r['same']:.2f}  both confirmed {r['both']:.2f} same {r['same_both'] if r['same_both'] is None else round(r['same_both'], 2)}  plus {r['plus'][0] if r['plus'][0] is None else [round(v, 2) for v in r['plus']]}")
stored = np.load(RESULTS / "synthetic-v04-r3/none/reasons.npz")
out = {"rows": rows}
for left_out, label in (((), "nine arrows"), (GROWTH, "six arrows without an imposed sign")):
    names = [s for s in b["series"] if s in panel.input_names and s in zero["series"] and s not in left_out]
    k, n = [b["series"].index(s) for s in names], [zero["series"].index(s) for s in names]
    lim = np.quantile(np.abs(zero["phi"][:, 0][:, :, n]), .95, axis=(0, 1))
    g = agreement(b["phi"][:, 0][:, :, k], b["confirmed"][:, :, k], deltas(panel, b)[:, :, k], lim, names)
    out[label] = {i: g[i] for i in ("A", "p", "arrows with a reading") if i in g} | {"agree": sum(c["reading"] == "agrees" for c in g["cards"].values()), "different deals": g.get("different deals of the signs")}
    print(label, out[label])
(RESULTS / "real-2026-r3/restored/two-versions.json").write_text(json.dumps(out, indent=1, default=float))

# the same by group of inputs, on the reasons of every quarter: sign, and the group that leads among the four that may lead
from City_Margins.reasons import BLOCKS  # noqa: E402
names, may = list(BLOCKS), [i for i, k in enumerate(BLOCKS) if k in ("permits", "demand, prices and money", "taxes", "graduates")]
u, v = (np.load(RESULTS / f / "reasons.npz") for f in ("real-2026-r2", "real-2026-r3"))
keys = [str(o) for o in at]
gp, gq = (np.stack([z[f"{o} phi"][0] for o in keys]) for z in (u, v))
cp, cq = (np.stack([z[f"{o} confirmed"][0] for o in keys]).astype(bool) for z in (u, v))
print("groups", gp.shape, cp.shape)
out["groups"] = {}
for m, name in enumerate(("employment", "participation")):
    same = np.sign(gp[..., m]) == np.sign(gq[..., m]); both = cp[..., m] & cq[..., m]
    lp, lq = (np.array(may)[np.abs(z[..., may, m]).argmax(-1)] for z in (gp, gq))
    pick = lambda z, l: np.take_along_axis(z, l[..., None], -1)[..., 0]
    k = lp == lq; sure = pick(cp[..., m], lp) & pick(cq[..., m], lq)
    r = {"same sign": dict(zip(names, same.mean((0, 1)))), "same sign, both confirmed": dict(zip(names, [same[..., g][both[..., g]].mean() for g in range(len(names))])), "both confirmed": dict(zip(names, both.mean((0, 1)))),
         "same leading group": k.mean(), "same leading group, both confirmed": k[sure].mean(), "same leading group and sign, both confirmed": (k & (np.sign(pick(gp[..., m], lp)) == np.sign(pick(gq[..., m], lq))))[sure].mean(), "cases both confirmed": int(sure.sum()),
         "without growth: same sign of the leading group, not demand": None}
    out["groups"][name] = r; print(name, json.dumps(r, default=lambda x: round(float(x), 3), indent=0).replace("\n", " "))
labor = np.array([s in ("employment history", "participation history") for s in b["series"]]); other = ~labor & np.array([s not in GROWTH for s in b["series"]])
for label, k in (("labor histories", labor), ("growth", np.array([s in GROWTH for s in b["series"]])), ("other series", other)):
    same = np.sign(x[:, :, k]) == np.sign(y[:, :, k]); both = sx[:, :, k] & sy[:, :, k]
    out.setdefault("series together", {})[label] = [float(same.mean()), float(same[both].mean()), int(both.sum()), int(both.size)]; print(label, out["series together"][label])
(RESULTS / "real-2026-r3/restored/two-versions.json").write_text(json.dumps(out, indent=1, default=float))
