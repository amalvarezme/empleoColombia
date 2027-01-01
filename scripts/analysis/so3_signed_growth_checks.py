"""Fair comparisons of the version with signs: same repetitions, same fitted pair, and the references of H1. python so3_signed_growth_checks.py FOLDER REPETITIONS"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter("ignore")
sys.path[:0] = ["src", "scripts/analysis"]
from City_Margins_Benchmark import score as K
from so3_baselines import linear_panel, statistical
from so3_baselines.panel import absolute_errors, read, scored
from so3_signed_growth import PANEL, joined
p, n = read(PANEL), int(sys.argv[2]); U, E, P = K.U, K.E, K.P; q, m = p.quarters, scored(p)
s = joined(Path(sys.argv[1]), p, "signed", n)[:, :, :, 0]; st = np.load("City-Margins/Results/real-2026-r2/forecasts.npz")["changes"]
def pair(c):
    r = p.rates[..., None] + c.mean(1).mean(0); r[P] = r[E] / (1 - r[U] / 100); return r
up = lambda c: K.versions(p, c)["reference"]
e = lambda f: absolute_errors(p, f)
def show(name, a, b, side="less"):
    print(name, {f"{r} h{h + 1}": "%.3f (%.3f)" % (t["mean"], t["bound"]) for i, r in ((U, "u"), (E, "e")) for h in (0, 3) for t in [K.test(a[i, ..., h] - b[i, ..., h], q, m, 0., side)]})
B, A = e(up(s)), e(pair(s))
show(f"B minus article, both with {n} repetitions", B, e(up(st[:, :n]))); show("B minus article (5)", B, e(up(st)))
show(f"A minus its own free pair, both with {n}", A, e(pair(st[:, :n]))); show("free pair minus article (5)", e(pair(st)), e(up(st)))
base = {k: statistical.forecast(p, k, 2013, workers=6) for k in statistical.MODELS} | {"linear panel": linear_panel.forecast(p, 2013)}
r = K.accuracy(p, K.versions(p, s) | base, m)
print("H1 with B:", {k: (round(v["mean"], 3), round(v["bound"], 3), "limit", v["limit"]) for k, v in r["tests"].items()}, "p", round(r["p"], 4))
x = p.inputs[list(p.input_names).index("expected_growth")][:, 0]; T = len(q)
for d in (.5, 1, 2):
    o = range(23, T); print("lowered by", d, ": origins from 2012Q4 below every value seen in training", sum(x[t] - d < np.nanmin(x[:max(1, (q[t] // 4) * 4 - q[0])]) for t in o), "of", len(o))
