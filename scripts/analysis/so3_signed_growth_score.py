"""Scores of PTAH with the sign of growth imposed, by rules fixed before the training. python so3_signed_growth_score.py FOLDER REPETITIONS OUT.json"""
import json, sys, warnings
import numpy as np
sys.path.insert(0, "src")
from City_Margins import reasons as R
from City_Margins_Benchmark import score as K
from City_Margins_Benchmark import inference as T
from so3_baselines.panel import absolute_errors, read, scored
warnings.simplefilter("ignore")
p = read("datasets/so3-city-panel/panel-2007-2026.csv"); U, E, P = K.U, K.E, K.P
from pathlib import Path
sys.path.insert(0, "scripts/analysis")
from so3_signed_growth import joined
signed, free = (joined(Path(sys.argv[1]), p, k, n).mean(1).mean(0) for k, n in (("signed", int(sys.argv[2])), ("free", 1)))  # rate, shift, origin, city, horizon
stored = np.load("City-Margins/Results/real-2026-r2/forecasts.npz")["changes"]
ref = K.versions(p, stored)["reference"]
def rates(c, pair):
    r = p.rates[..., None] + c
    if pair == "UE": r[P] = r[E] / (1 - r[U] / 100)
    else: r[E] = K.employment(r[U], r[P])
    return r
names = ["0.5 all", "1 all", "2 all", "2 growth only", "2 expected only"]
sets = {"A signed (u, e)": (signed, "UE"), "B signed (u, p)": (signed, "UP"), "article, one repetition": (free, "UP"), "free pair (u, e), one repetition": (free, "UE")}
F = {k: rates(c[:, 0], g) for k, (c, g) in sets.items()} | {"article": ref, "article, pair (u, e)": rates(stored.mean(1).mean(0), "UE")}
main = scored(p); q = p.quarters; masks = {"main": main, "with 2020 and 2021": q >= 2013 * 4, "2013 to 2019": main & (q < 2020 * 4), "2022 to 2026": main & (q >= 2022 * 4)}
out = {"errors": {}, "tests": {}, "response": {}}
err = {k: absolute_errors(p, v) for k, v in F.items()}
for m, mask in masks.items():
    out["errors"][m] = {k: {r: [round(float(np.nanmean(e[i, mask][..., h])), 4) for h in range(4)] for i, r in enumerate(("unemployment", "employment", "participation"))} for k, e in err.items()}
    out["tests"][m] = {k: {f"{r}, h {h + 1}": {a: b for a, b in K.test(err[k][i, ..., h] - err["article"][i, ..., h], q, mask, l, "less").items() if a in ("mean", "bound", "other bound", "p")}
                           for i, r, l in ((U, "unemployment", .1), (E, "employment", .03), (P, "participation", .1)) for h in range(4)} for k in F if k.startswith(("A", "B"))}
for k, (c, g) in sets.items():
    base = rates(c[:, 0], g); o = np.flatnonzero(~np.isnan(base[U, :, 0, 0])); r = out["response"][k] = {}
    for j, n in enumerate(names):
        low = rates(c[:, 1 + j], g); d = (low - base)[:, o]; e0, p0 = p.rates[E][o], p.rates[P][o]
        mg = lambda f: np.stack([np.stack(K.margins(e0, p0, f[E][o][..., h], f[P][o][..., h])[:2]) for h in range(4)], -1)
        try: dm = mg(low) - mg(base); marg = {"employment margin": np.round(dm[0].mean((0, 1)), 3).tolist(), "participation margin": np.round(dm[1].mean((0, 1)), 3).tolist()}
        except Exception as x: marg = {"margins": repr(x)[:120]}
        r[n] = {**{t: np.round(d[i].mean((0, 1)), 3).tolist() for i, t in ((U, "unemployment"), (E, "employment"), (P, "participation"))}, **marg,
                "wrong, unemployment": round(float((d[U] < -.05).mean()), 4), "wrong, employment": round(float((d[E] > .05).mean()), 4), "largest wrong": [round(float(-d[U].min()), 3), round(float(d[E].max()), 3)],
                "unemployment, 2022 to 2026, h 4": round(float(d[U][q[o] >= 2022 * 4][..., 3].mean()), 3), "employment, 2022 to 2026, h 4": round(float(d[E][q[o] >= 2022 * 4][..., 3].mean()), 3)}
out["H2 named"] = {k: {a: round(b, 4) for a, b in K.names(p, F[k], main)["share"].items()} for k in ("article", "A signed (u, e)", "B signed (u, p)")}
json.dump(out, open(sys.argv[3], "w"), indent=1)
for k, v in out["errors"]["main"].items(): print("%-34s"%k, v)
for m in ("main", "2022 to 2026"):
    for k, v in out["tests"][m].items(): print(m, k, {a: (round(b["mean"], 3), round(b["bound"], 3)) for a, b in v.items()})
for k, v in out["response"].items():
    for n in ("0.5 all", "2 all", "2 growth only"): print(k, "|", n, v[n])
print(out["H2 named"])
