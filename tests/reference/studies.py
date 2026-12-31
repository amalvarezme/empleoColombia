"""Reference values of the methods of the first study, made with its own code on the synthetic panel without outside inputs.

python tests/reference/studies.py FOLDER_OF_hamiltonianEconomia   (from the root of this repository, with PYTHONPATH=src)"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE, ROOT = Path(__file__).resolve().parent, Path(sys.argv[1])
sys.path[:0] = [str(ROOT / "datasets/mixed-panel"), str(ROOT / "implementations/unemployment-forecast/src")]
sys.path.insert(0, str(HERE.parent))

import arch  # noqa: E402
import covid  # noqa: E402
import graph  # noqa: E402
import lstnet  # noqa: E402
import mixed as m  # noqa: E402
import posthoc as ph  # noqa: E402
import seasonal as sz  # noqa: E402
from so3_baselines import studies as S  # noqa: E402
from test_studies import LAST, RATE, bare, origins  # noqa: E402
from Unemployment_Forecast import families as FA  # noqa: E402

p = bare()
names = sorted(set(p.regions))
m.COUNTRY.clear()
m.COUNTRY.update({c: i + 1 for i, c in enumerate(p.cities)})
m.GROUPS[:] = names if isinstance(m.GROUPS, list) else m.GROUPS
if list(m.GROUPS) != names:
    for mod in (m,):
        mod.GROUPS = names
m.s = types.SimpleNamespace(GROUP=dict(zip(p.cities, p.regions)))


def as_study(o, last):
    s = S.samples(p, o, RATE)
    q = np.repeat(p.quarters[np.asarray(o)], len(p.cities))
    x = np.concatenate([s.x, np.ones((*s.x.shape[:2], 1))], 2)
    return dict(x=x, y=S.changes(p, o, RATE, last), country=s.city + 1, group=s.region, season=np.eye(4)[s.quarter], season0=s.quarter, snaive=s.seasonal,
                keys=[(p.cities[c], int(k)) for c, k in zip(s.city, q)], base=s.x[:, -1, 0])


o = np.r_[np.arange(7, LAST), origins(p)]
d = as_study(o, LAST)
n = len(d["y"])
tr, ev = np.arange((LAST - 7) * len(p.cities)), np.arange((LAST - 7) * len(p.cities), n)
stats, out = m.fit_stats(d, tr), {}
out["ridge"] = sz.ridge_seasonal_predict(d, ev, stats, sz.ridge_seasonal(d, tr, stats, d["y"], .1))
ns = types.SimpleNamespace(m=m, sz=sz)
out["boosting"] = FA.predict_boosting(ns, d, ev, stats, FA.fit_boosting(ns, d, tr, d["y"], stats))
out["local"] = m.local_linear(d, tr, ev)
out["scale"] = sz.scales(d, tr, d["y"])[1:]
sarima = []
for k in ev:
    c, last = d["keys"][k]
    c = p.cities.index(c)
    series = {int(q): (p.rates[[2, 1, 0], t, c], False) for t, q in enumerate(p.quarters) if q <= last}
    sarima.append(FA.sarima_path(series, last) - d["base"][k])
out["sarima"] = np.array(sarima)
F, nfe = m.ridge_features(d, tr, stats, sz.KIND)
W = m.ridge(F, d["y"][tr], .1, nfe)
out["season region"], out["season city"] = ph.season_init(d, tr, stats, d["y"], W)
torch.manual_seed(0)
a = ph.tensors(d, ev, stats, d["y"])
net = lstnet.LSTNet(a[0].shape[-1]).eval()
with torch.no_grad():
    out["lstnet"] = net(a[0]).numpy()
out |= {f"lstnet {k}": v.numpy() for k, v in net.state_dict().items()}
for linear in ("ridge", "highway"):
    net = arch.ArchNet(a[0].shape[-1], a[1].shape[-1], W, "LSTNet", linear).eval()
    with torch.no_grad():
        for v in (net.head.weight, net.country.weight, net.G, net.D):
            v.normal_(std=.1)
        out[f"psanh {linear}"] = net.forward_all(*a[:7]).numpy()
        out[f"psanh {linear} penalty"] = (.01 * net.country.weight.square().mean() + net.penalty()).numpy()
    out |= {f"psanh {linear} {k}": v.numpy() for k, v in net.state_dict().items()}
np.savez_compressed(HERE / "studies.npz", **out)
print({k: v.shape for k, v in out.items() if " " not in k})
