"""PTAH with the sign of growth imposed. Exploratory.

python so3_signed_growth.py FOLDER WORKERS SIGNED_REPETITIONS FREE_REPETITIONS"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from City_Margins import forecaster as F  # noqa: E402
from City_Margins_Benchmark import readings as B  # noqa: E402
from so3_baselines.panel import WINDOW, read  # noqa: E402

PANEL = str(Path(__file__).resolve().parents[2] / "datasets/so3-city-panel/panel-2007-2026.csv")
GROWTH = ("activity_growth", "department_growth", "expected_growth")
SIGN = {F.U: -1, F.E: 1, F.P: 1}  # of the change of the rate when growth is higher
WEIGHT, ROWS = 5., 64
# (points lowered, inputs lowered)
SHIFTS = [(.5, GROWTH), (1., GROWTH), (2., GROWTH), (2., GROWTH[:2]), (2., GROWTH[2:])]
FREE_TREE = F.Trees.model


def lower(c, names, size, which):
    x = c.inputs.copy()
    for k in which:
        x[:, names.index(k)] -= size
    return c.with_inputs(c.history, x)


def penalty(net, x, shown, columns, spread, sign, rng):
    """Mean change of the wrong sign, in units of the city, when growth is lowered."""
    m = min(ROWS, len(shown))
    part, shown = [a[:m] for a in x], shown[:m]
    start = (torch.rand(m, 1, generator=rng) < .5) * torch.rand(m, 1, generator=rng) * 3
    move = (torch.rand(m, len(columns), generator=rng) < .5) * torch.rand(m, 1, generator=rng) * 4
    base, low = part[2].clone(), part[2].clone()
    base[:, columns] = (part[2][:, columns] - start / spread).clip(-4, 4)
    low[:, columns] = (part[2][:, columns] - (start + move) / spread).clip(-4, 4)
    net.eval()
    twice = [torch.cat([a, a]) for a in part]
    twice[2] = torch.cat([base, low])
    a, b = net(*twice, shown=torch.cat([shown, shown])).chunk(2)
    net.train()
    return torch.relu(sign * (b - a)).mean()


def train(columns, rate, seed, c, y, w, n, regions, epochs, valid=None, build=F.Net, own=None):
    """`forecaster.train` with the penalty; the draws of the penalty have their own generator, so the rest is the same."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 7)
    scale, size = F.Scale(c, own), F.city_size(c, y, n)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32)
    x = [*(f(a) for a in scale(c.history, c.inputs, c.city)), *F.context(c)]
    spread = f(scale.input_spread)[columns]
    t, w = f(y / size[c.city][:, None]), f(w)
    ok = ~torch.isnan(t)
    t, w = torch.nan_to_num(t), w * ok
    net = build(rate, c.inputs.shape[1], n, regions, c.flags.shape[1])
    step = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.03)
    best, chosen, curve = np.inf, epochs, []
    if valid is not None:
        v = valid[0]
        xv, tv = [*(f(a) for a in scale(v.history, v.inputs, v.city)), *F.context(v)], f(valid[1] / size[v.city][:, None])
        okv = ~torch.isnan(tv)
    for epoch in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(len(c)).split(256):
            shown = (torch.rand(len(b), 3 + c.inputs.shape[1]) > F.HIDDEN).float()
            part = w[b].sum()
            batch = [a[b] for a in x]
            loss = (nn.functional.smooth_l1_loss(net(*batch, shown=shown), t[b], reduction="none", beta=.5) * w[b]).sum()
            if part == 0:
                continue
            step.zero_grad()
            (loss / part + WEIGHT * penalty(net, batch, shown, columns, spread, SIGN[rate], rng)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            step.step()
        error = np.nan
        if valid is not None and epoch % 3 == 0:
            net.eval()
            with torch.no_grad():
                error = (net(*xv) - tv)[okv].abs().mean().item()
            if error < best:
                best, chosen = error, epoch
        curve.append((np.nan, error))
    net.eval()
    return net, scale, size, chosen, curve


FREE_TRAIN = F.train


def job(panel, last, origins, rate, member, repetition, signed):
    """Changes [case set, origin, city, horizon]: the forecasts and those of every shift."""
    from functools import partial

    from sklearn.ensemble import HistGradientBoostingRegressor
    names = list(panel.input_names)
    at = [names.index(k) for k in GROWTH]
    if signed:
        def model(x, y, w):
            sign = np.zeros(x.shape[1], int)
            sign[[(WINDOW - 1) * 3 + 3 + k for k in at]] = SIGN[rate]
            return HistGradientBoostingRegressor(**F.TREES, monotonic_cst=sign).fit(x, y, sample_weight=w)
        F.Trees.model, F.train = staticmethod(model), partial(train, at)
    else:
        F.Trees.model, F.train = staticmethod(FREE_TREE), FREE_TRAIN
    start = time.perf_counter()
    g = F.fit(panel, last, rate, F.seeds(repetition), members=(member,))[member]
    c = F.cases(panel, origins)
    out = np.stack([g(c)] + [g(lower(c, names, s, k)) for s, k in SHIFTS])
    return out.reshape(len(out), len(origins), -1, F.H), time.perf_counter() - start


def stored(folder, panel, last, origins, rate, member, repetition, signed):
    """`job`, kept in its own file as soon as it ends."""
    file = folder / f"{'signed' if signed else 'free'}-{panel.label(last)}-{rate}-{member}-{repetition}.npy"
    if not file.exists():
        v, seconds = job(panel, last, origins, rate, member, repetition, signed)
        with open(file.with_suffix(".part"), "wb") as f:
            np.save(f, v)
        file.with_suffix(".part").rename(file)
        return seconds
    return 0.


def joined(folder, panel, kind, repetitions):
    """Changes [member, repetition, rate, shift, origin, city, horizon] of the files of `stored`."""
    a = np.full((2, repetitions, 3, 1 + len(SHIFTS), len(panel.quarters), len(panel.cities), F.H), np.nan)
    for s, o in B.fit_plan(panel, 2013):
        for r in range(3):
            for i, m in enumerate(B.MEMBERS):
                for k in range(repetitions):
                    a[i, k, r][:, o] = np.load(folder / f"{kind}-{panel.label(s)}-{r}-{m}-{k if m == 'attention' else 0}.npy")
    return a


if __name__ == "__main__":
    from pathlib import Path

    from joblib import Parallel, delayed
    folder, workers = Path(sys.argv[1]), int(sys.argv[2])
    panel = read(PANEL)
    plan = B.fit_plan(panel, 2013)
    jobs = [(s, o, r, m, k, kind == "signed") for kind, n in (("signed", int(sys.argv[3])), ("free", int(sys.argv[4]))) for s, o in plan for r in range(3)
            for m in B.MEMBERS for k in range(n if m == "attention" else min(n, 1))]
    jobs.sort(key=lambda j: (j[4], j[3] != "attention", -j[0]))  # one repetition after the other, the longest first
    t = time.time()
    seconds = Parallel(workers)(delayed(stored)(folder, panel, *j) for j in jobs)
    print(len(jobs), "fits", round(time.time() - t), "s; core seconds", round(sum(seconds)))
