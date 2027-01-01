"""PTAH for the 23 cities: the mean of boosted trees and a transformer with exogenous inputs (Eq. 2).

The settings and the design of both members are those of the second study (Apache-2.0):
github.com/amalvarezme/ExplicableMLempleo, FG-TPL/Benchmarks/multi-output-forecasters (common.py, nets.py, tables.py).

What changes for this panel:
- the history of unemployment is calculated from those of employment and participation, never given as an input of its own;
- the series cut into patches is the one of the rate that is fitted, and the other two histories are exogenous tokens;
- an input is known at the origin only, so its token holds one value and not a window;
- the break flags also reach the transformer, because Eq. (2) gives the context to both members;
- the networks can be trained together (`together.py`), with the same steps and settings;
- the quarters of 2020 and 2021 have a lower weight as targets;
- the sign of growth is imposed: with lower activity, departmental production or expected growth and everything else equal,
  forecast unemployment does not fall and forecast participation does not rise, so employment does not rise either;
- an input that starts late is missing for the trees and hidden for the network, as the series hidden in training."""
from copy import copy
from dataclasses import dataclass, fields

import numpy as np
import torch
from so3_baselines.panel import HORIZONS, PANDEMIC, RATES, WINDOW, own_means, pandemic_weight
from torch import nn

from .identity import employment, unemployment
from .together import Group, generators

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Forecaster"],
    "equations": ["2"],
    "invariants": ["growth_keeps_its_sign", "members_are_averaged_before_identity", "no_forecast_uses_later_quarters", "left_out_outcomes_do_not_reach_the_fit"],
}

U, E, P = (RATES.index(k) for k in ("unemployment", "employment", "participation"))
H, WIDTH, EPOCHS, HIDDEN = len(HORIZONS), 32, 150, .15
TREES = {"loss": "absolute_error", "max_iter": 200, "learning_rate": .05, "max_leaf_nodes": 8, "min_samples_leaf": 20,
         "l2_regularization": 1, "random_state": 0, "early_stopping": False}
GROWTH = ("activity_growth", "department_growth", "expected_growth")
SIGN = {U: -1, E: 1, P: 1}  # of the change of each rate when growth is higher
PENALTY, CHECKED = 5., 64  # weight of the changes of the wrong sign, and cases of each batch where they are read
START, MOVE = 3., 4.  # points: growth is first lowered by up to START in half of those cases, and then by up to MOVE


def seeds(repetition):
    """Starts of the three networks of a repetition, 0 to 4."""
    return tuple(k + repetition for k in (1701, 1711, 1721))


def signed(names, rate):
    """(positions of the growth series among the inputs, sign of the rate), or None if the inputs have none of them."""
    at = [k for k, name in enumerate(names) if name in GROWTH]
    return (at, SIGN[rate]) if at else None


@dataclass(frozen=True)
class Cases:
    """Inputs z (history and inputs) and context k (the rest), one row for each city and origin."""

    history: np.ndarray  # case, quarter of the window, (employment, participation)
    inputs: np.ndarray  # case, input
    city: np.ndarray
    region: np.ndarray
    quarter: np.ndarray  # of the origin, 0 to 3
    flags: np.ndarray

    def __len__(self):
        return len(self.city)

    def __getitem__(self, i):
        return Cases(*(getattr(self, f.name)[i] for f in fields(self)))

    def with_inputs(self, history, inputs):
        """The same context with other inputs."""
        return Cases(history, inputs, self.city, self.region, self.quarter, self.flags)


def cases(panel, origins):
    """Rows by origin and then by city."""
    o, n = np.asarray(origins), len(panel.cities)
    names = sorted(set(panel.regions))
    window = np.stack([panel.rates[[E, P]][:, k - WINDOW + 1:k + 1] for k in o])  # origin, rate, quarter, city
    return Cases(window.transpose(0, 3, 2, 1).reshape(-1, WINDOW, 2), panel.inputs[:, o].transpose(1, 2, 0).reshape(len(o) * n, -1),
                 np.tile(np.arange(n), len(o)), np.tile([names.index(r) for r in panel.regions], len(o)),
                 np.repeat(panel.quarters[o] % 4, n), panel.flags[:, o].transpose(1, 2, 0).reshape(len(o) * n, -1))


def states(history):
    """The three rates of a window, in the order of RATES."""
    stack = torch.stack if isinstance(history, torch.Tensor) else np.stack
    e, p = history[..., 0], history[..., 1]
    return stack([unemployment(e, p), e, p], -1)


def targets(panel, origins, rate, last, left_out=()):
    """Changes from each origin [case, horizon]; NaN after the quarter `last`.

    The outcomes of the origins in `left_out` are NaN too, and so is any change that ends one quarter after one of them."""
    o = np.asarray(origins)
    out = np.full((len(o), len(panel.cities), H), np.nan)
    for j, h in enumerate(HORIZONS):
        ok = (o + h <= last) & ~np.isin(o, left_out) & ~np.isin(o + h - 1, left_out)
        out[ok, :, j] = panel.rates[rate, o[ok] + h] - panel.rates[rate, o[ok]]
    return out.reshape(-1, H)


class Scale:
    """Changes to the last value, last values and inputs in the units of the training cases, clipped as in the second study.

    `own` [city, input] divides the inputs first: the mean of each city for the graduates."""

    def __init__(self, c, own=None):
        s = states(c.history)
        last = s[:, -1]
        self.moves, self.center, self.spread = (s - last[:, None]).std((0, 1)) + 1e-6, last.mean(0), last.std(0) + 1e-6
        self.own = np.ones((c.city.max() + 1, c.inputs.shape[1])) if own is None else own
        x = c.inputs / self.own[c.city]
        self.input_center, self.input_spread = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6

    def __call__(self, history, inputs, city):
        s = states(history)
        f = (lambda a: torch.as_tensor(a, dtype=s.dtype)) if isinstance(s, torch.Tensor) else np.asarray
        last = s[:, -1]
        return (((s - last[:, None]) / f(self.moves)).clip(-6, 6), ((last - f(self.center)) / f(self.spread)).clip(-4, 4),
                ((inputs / f(self.own[city]) - f(self.input_center)) / f(self.input_spread)).clip(-4, 4))


def city_size(c, y, n):
    """Typical size of the changes of each city in training, in points; the scale of the context."""
    size = np.array([np.sqrt(np.nanmean(y[c.city == k] ** 2)) for k in range(n)])
    return np.clip(size, .2, None)


class Trees:
    """g^tree: one model for each horizon."""

    def __init__(self, c, y, w, n, regions, own=None, signs=None):
        self.scale, self.size, self.regions, self.models = Scale(c, own), city_size(c, y, n), regions, []
        x, t = self.table(c), y / self.size[c.city][:, None]
        extra = {}
        if signs is not None:
            # With this loss scikit-learn sets the leaves again after growing the tree, so a small change of the wrong sign can remain.
            extra["monotonic_cst"] = np.zeros(x.shape[1], int)
            extra["monotonic_cst"][[(WINDOW - 1) * 3 + 3 + k for k in signs[0]]] = signs[1]
        for j in range(H):
            ok = ~np.isnan(t[:, j])
            self.models.append(self.model(x[ok], t[ok, j], w[ok, j], **extra))

    @staticmethod
    def model(x, y, w, **extra):
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(**TREES, **extra).fit(x, y, sample_weight=w)

    def table(self, c):
        z, level, inputs = self.scale(c.history, c.inputs, c.city)
        return np.column_stack([z[:, :-1].reshape(len(c), -1), level, inputs, np.eye(4)[c.quarter], np.eye(self.regions)[c.region],
                                c.flags, np.log(self.size[c.city])])

    def __call__(self, c, horizons=range(H)):
        """Change [case, horizon] in points."""
        x = self.table(c)
        return np.column_stack([self.models[j].predict(x) for j in horizons]) * self.size[c.city][:, None]


def hidden(inputs, shown):
    """Inputs with zeros where they are missing, and `shown` with those cells hidden."""
    return torch.nan_to_num(inputs), torch.cat([shown[:, :3], shown[:, 3:] * ~torch.isnan(inputs)], 1)


class Net(nn.Module):
    """TimeXer type: patches of the fitted rate, one token for each other series, and a linear path beside them."""

    def __init__(self, rate, inputs, cities, regions, flags):
        super().__init__()
        self.rate, self.others = rate, [k for k in range(3) if k != rate]
        self.city, self.region, self.season = nn.Embedding(cities, 8), nn.Embedding(regions, 4), nn.Embedding(cities * 4, H)
        nn.init.normal_(self.city.weight, std=.05)
        nn.init.zeros_(self.season.weight)
        self.highway, self.drop = nn.Linear(WINDOW + 4, H), nn.Dropout(.2)
        self.patch, self.whole = nn.Linear(4, WIDTH), nn.Linear(2 * WINDOW + 1, WIDTH)
        self.place = nn.Parameter(.02 * torch.randn(WINDOW // 2 + 1, WIDTH))
        self.series, self.value = nn.Linear(2 * WINDOW + 1, WIDTH), nn.Linear(2, WIDTH)
        self.name = nn.Parameter(.02 * torch.randn(2 + inputs, WIDTH))
        self.encoders = nn.ModuleList([nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, .2, batch_first=True, norm_first=True) for _ in range(2)])
        self.cross = nn.ModuleList([nn.MultiheadAttention(WIDTH, 4, .2, batch_first=True) for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(2)])
        self.head = nn.Linear(WIDTH * (WINDOW // 2 + 1) + 12 + 4 + flags, H)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z, level, inputs, city, region, quarter, flags, shown=None, weights=False):
        """`shown` [case, 3 + inputs] is 1 for a series kept and 0 for one hidden whole."""
        n = len(z)
        if shown is None:
            shown = z.new_ones(n, 3 + inputs.shape[1])
        inputs, shown = hidden(inputs, shown)
        z, level, inputs = z * shown[:, None, :3], level * shown[:, :3], inputs * shown[:, 3:]
        mask = shown[:, None, :3].expand(-1, WINDOW, -1)
        full = torch.cat([z, mask, level[:, None]], 1).transpose(1, 2)  # case, series, window + mask + level
        r, q = self.rate, torch.eye(4, dtype=z.dtype, device=z.device)[quarter]
        parts = torch.cat([z[..., r].reshape(n, -1, 2), mask[..., r].reshape(n, -1, 2)], 2)
        t = torch.cat([self.patch(parts), self.whole(full[:, r])[:, None]], 1) + self.place
        e = torch.cat([self.series(full[:, self.others]), self.value(torch.stack([inputs, shown[:, 3:]], -1))], 1) + self.name
        seen = []
        for encoder, cross, norm in zip(self.encoders, self.cross, self.norm):
            t = encoder(t)
            a, w = cross(norm(t[:, -1:]), e, e, need_weights=weights)
            seen.append(w)
            t = torch.cat([t[:, :-1], t[:, -1:] + a], 1)
        base = self.highway(torch.cat([z[:, :-1, r], level[:, r:r + 1], q], 1)) + self.season(city * 4 + quarter)
        out = base + self.head(torch.cat([t.reshape(n, -1), self.drop(self.city(city)), self.region(region), q, flags], 1))
        return (out, torch.stack(seen).mean(0)[:, 0]) if weights else out


def context(c):
    return (*(torch.as_tensor(a, dtype=torch.long) for a in (c.city, c.region, c.quarter)), torch.as_tensor(c.flags, dtype=torch.get_default_dtype()))


def lowered(cases, columns, source):
    """How much growth is lowered in the first cases of a batch: before the two answers, and between them. `source` is apart from the draws of the training."""
    draw = lambda k: torch.rand(min(CHECKED, cases), k, generator=source)
    start = (draw(1) < .5) * draw(1) * START
    return start, (draw(columns) < .5) * draw(1) * MOVE


def wrong_sign(net, x, shown, signs, spread, start, move):
    """Mean change of the wrong sign when growth is lowered, in units of the city. `net` has no dropout: the two answers have to differ by the inputs only."""
    at, sign = signs
    m = len(start)
    x, shown = [a[:m] for a in x], shown[:m]
    a, b = x[2].clone(), x[2].clone()
    a[:, at] = (x[2][:, at] - start / spread).clip(-4, 4)
    b[:, at] = (x[2][:, at] - (start + move) / spread).clip(-4, 4)
    both = [torch.cat([k, k]) for k in x]
    both[2] = torch.cat([a, b])
    before, after = net(*both, shown=torch.cat([shown, shown])).chunk(2)
    return torch.relu(sign * (after - before)).mean()


def train(rate, seed, c, y, w, n, regions, epochs, valid=None, build=Net, own=None, signs=None):
    """One network of the class `build`. With `valid` (cases, changes), the epoch with the lowest error there is returned too.

    With `signs`, what `signed` gives, the changes of the wrong sign are penalized."""
    torch.manual_seed(seed)
    source = torch.Generator().manual_seed(seed + 7)
    scale, size = Scale(c, own), city_size(c, y, n)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32)
    x = [*(f(a) for a in scale(c.history, c.inputs, c.city)), *context(c)]
    t, w = f(y / size[c.city][:, None]), f(w)
    ok = ~torch.isnan(t)
    t, w = torch.nan_to_num(t), w * ok
    spread = None if signs is None else f(scale.input_spread)[signs[0]]
    net = build(rate, c.inputs.shape[1], n, regions, c.flags.shape[1])
    step = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.03)
    best, chosen, curve = np.inf, epochs, []
    if valid is not None:
        v = valid[0]
        xv, tv = [*(f(a) for a in scale(v.history, v.inputs, v.city)), *context(v)], f(valid[1] / size[v.city][:, None])
        okv = ~torch.isnan(tv)
    for epoch in range(1, epochs + 1):
        net.train()
        total = weight = 0.
        for b in torch.randperm(len(c)).split(256):
            shown = (torch.rand(len(b), 3 + c.inputs.shape[1]) > HIDDEN).float()
            loss = (nn.functional.smooth_l1_loss(net(*(a[b] for a in x), shown=shown), t[b], reduction="none", beta=.5) * w[b]).sum()
            part = w[b].sum()
            if part == 0:
                continue
            step.zero_grad()
            aim = loss / part
            if signs is not None:
                net.eval()
                aim = aim + PENALTY * wrong_sign(net, [a[b] for a in x], shown, signs, spread, *lowered(len(b), len(signs[0]), source))
                net.train()
            aim.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            step.step()
            total, weight = total + loss.item(), weight + part.item()
        error = np.nan
        if valid is not None and epoch % 3 == 0:
            net.eval()
            with torch.no_grad():
                error = (net(*xv) - tv)[okv].abs().mean().item()
            if error < best:
                best, chosen = error, epoch
        curve.append((total / weight, error))
    net.eval()
    return net, scale, size, chosen, curve


def train_many(rate, starts, tasks, n, regions, epochs, build=Net, device="cpu", signs=None):
    """The networks of `train`, one for each task and start, in one computation. A task is (cases, changes, weights, valid, own) and all have the same size.

    `epochs` is one number, or one for each network. Returns, by task, (nets, scale, size, epochs chosen, curves)."""
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.get_default_dtype())  # single, except in the check of a card
    pack = lambda rows: [torch.stack(k).to(device) for k in zip(*rows)]
    read, k = [], len(starts)
    for c, y, w, valid, own in tasks:
        scale, size = Scale(c, own), city_size(c, y, n)
        tensors = lambda v, t: [*(f(a) for a in scale(v.history, v.inputs, v.city)), *context(v), f(t / size[v.city][:, None])]
        read.append((scale, size, [*tensors(c, y), f(w)], None if valid is None else tensors(*valid)))
    data, check = pack([r[2] for r in read]), None if read[0][3] is None else pack([r[3] for r in read])
    cases, inputs = len(tasks[0][0]), tasks[0][0].inputs.shape[1]
    nets, sources = generators(list(starts) * len(tasks), lambda: build(rate, inputs, n, regions, tasks[0][0].flags.shape[1]))
    epochs = [epochs] * len(nets) if isinstance(epochs, int) else list(epochs)
    owner = torch.arange(len(tasks), device=device).repeat_interleave(k)
    group = Group(nets, .004, .03, 1., device)
    spread = None if signs is None else torch.stack([f(r[0].input_spread)[signs[0]] for r in read]).to(device)
    apart = [torch.Generator().manual_seed(s + 7) for s in list(starts) * len(tasks)]

    def loss(net, z, level, x, city, region, quarter, flags, t, w, shown, *growth):
        ok = ~torch.isnan(t)
        w = w * ok
        x = (z, level, x, city, region, quarter, flags)
        total, part = (nn.functional.smooth_l1_loss(net(*x, shown=shown), torch.nan_to_num(t), reduction="none", beta=.5) * w).sum(), w.sum()
        value = total / part.clamp(min=1e-12)
        return value + PENALTY * wrong_sign(net.still, x, shown, signs, *growth) if growth else value, (value, part)

    def score(net, *v):
        ok = ~torch.isnan(v[-1])
        return ((net(*v[:-1]) - torch.nan_to_num(v[-1])).abs() * ok).sum() / ok.sum()

    history = [[] for _ in nets]
    for epoch in range(1, max(epochs) + 1):
        order, shown = [], []
        for g in (sources[i] for i in group.live):
            order.append(torch.randperm(cases, generator=g))
            shown.append(torch.cat([(torch.rand(len(b), 3 + inputs, generator=g) > HIDDEN).to(torch.get_default_dtype()) for b in order[-1].split(256)]))
        order, shown = torch.stack(order).to(device), torch.stack(shown).to(device)
        total = weight = 0.
        for j, s in zip(order.split(256, 1), shown.split(256, 1)):
            growth = () if signs is None else (spread[owner], *(torch.stack(k).to(device) for k in zip(*(lowered(j.shape[1], len(signs[0]), apart[i]) for i in group.live))))
            value, part = group.step(loss, *(a[owner[:, None], j] for a in data), s, *growth)
            total, weight = total + value * part, weight + part
        error = group.read(score, *(a[owner] for a in check)) if check is not None and epoch % 3 == 0 else torch.full_like(weight, torch.nan)
        for i, a in zip(group.live, torch.stack([total / weight, error], 1)):
            history[i].append(a)
        done = [i for i, m in enumerate(group.live) if epochs[m] == epoch]
        if done:
            owner = owner[torch.tensor(group.retire(done), dtype=torch.long, device=device)]
    curves = [torch.stack(h).cpu().numpy() for h in history]
    chosen = [int(np.nanargmin(a[:, 1])) + 1 if check is not None else len(a) for a in curves]
    at = lambda i, a: a[i * k:(i + 1) * k]
    return [(at(i, nets), r[0], r[1], at(i, chosen), [list(map(tuple, a.tolist())) for a in at(i, curves)]) for i, r in enumerate(read)]


class Attention:
    """g^att: mean of the networks started from `starts`. The last training year chooses the epochs, and then each one is fitted again."""

    def __init__(self, rate, starts, c, y, w, n, regions, inner, valid, build=Net, own=(None, None), signs=None):
        torch.set_num_threads(1)
        torch.set_flush_denormal(True)  # tiny weights slow the processor down by half when several runs share it
        self.nets, self.curves, self.epochs = [], [], []
        for s in starts:
            chosen, curve = train(rate, s, *inner, n, regions, EPOCHS, valid, build, own[1], signs)[3:]
            net, self.scale, self.size, _, _ = train(rate, s, c, y, w, n, regions, chosen, None, build, own[0], signs)
            self.nets.append(net)
            self.curves.append(curve)
            self.epochs.append(chosen)

    @classmethod
    def together(cls, rate, starts, tasks, n, regions, build=Net, device="cpu", signs=None):
        """One forecaster for each task (full, inner, valid, own), as in `__init__`, with all their networks trained at once."""
        torch.set_num_threads(1)
        torch.set_flush_denormal(True)
        first = train_many(rate, starts, [(*inner, valid, own[1]) for _, inner, valid, own in tasks], n, regions, EPOCHS, build, device, signs)
        last = train_many(rate, starts, [(*full, None, own[0]) for full, _, _, own in tasks], n, regions, [e for r in first for e in r[3]], build, device, signs)
        out = []
        for a, b in zip(first, last):
            one = cls.__new__(cls)
            (one.nets, one.scale, one.size), (one.epochs, one.curves) = b[:3], a[3:]
            out.append(one)
        return out

    def only(self, which):
        """The mean of some of the networks."""
        out = copy(self)
        out.nets = [self.nets[i] for i in which]
        return out

    def tensor(self, history, inputs, c):
        """Change [case, horizon] in points, as a function of tensors with gradient."""
        x = [a.float() for a in self.scale(history, inputs, c.city)]
        k = context(c)
        return torch.stack([net(*x, *k) for net in self.nets]).mean(0).double() * torch.as_tensor(self.size[c.city])[:, None]

    def __call__(self, c, horizons=range(H)):
        with torch.no_grad():
            return self.tensor(torch.as_tensor(c.history), torch.as_tensor(c.inputs), c).numpy()[:, list(horizons)]

    def weights(self, c):
        """Share of attention of the window to each token: the two other rates and then the inputs."""
        x = [torch.as_tensor(a, dtype=torch.float32) for a in self.scale(c.history, c.inputs, c.city)]
        with torch.no_grad():
            return torch.stack([net(*x, *context(c), weights=True)[1] for net in self.nets]).mean(0).numpy()


def parts(panel, last, rate, left_out=()):
    """What a fit reads, with the quarters up to `last`: all of it, all but its last year, the last year, and the means of each city."""
    n = len(panel.cities)
    past = np.arange(WINDOW - 1, last)
    ends = past[:, None] + np.array(HORIZONS)

    def part(until, since=None):
        y = targets(panel, past, rate, until, left_out)
        if since is not None:  # origins with their first outcome in the last year of training
            y[np.repeat((past + 1 < since) | (past + 1 > until), n)] = np.nan
        flagged = np.repeat(np.isin(panel.quarters[0] + ends, PANDEMIC), n, 0)
        low = pandemic_weight(panel.rates[rate, :until + 1], panel.quarters)
        keep = ~np.isnan(y).all(1)
        return cases(panel, past)[keep], y[keep], np.where(flagged, low, 1.)[keep]

    return part(last), part(last - 4), part(last, last - 3)[:2], (own_means(panel, last), own_means(panel, last - 4))


def fit(panel, last, rate, starts, left_out=(), members=("trees", "attention"), build=Net, device=None, signs=True):
    """Members for one rate, with the quarters up to `last`. With a `device`, the networks are trained together there.

    `signs=False` leaves the sign of growth free: the forecaster of the second study."""
    n, regions, out = len(panel.cities), len(set(panel.regions)), {}
    full, inner, valid, own = parts(panel, last, rate, left_out)
    signs = signed(panel.input_names, rate) if signs else None
    if "trees" in members:
        out["trees"] = Trees(*full, n, regions, own[0], signs)
    if "attention" in members:
        out["attention"] = (Attention(rate, starts, *full, n, regions, inner, valid, build, own, signs) if device is None else
                            Attention.together(rate, starts, [(full, inner, valid, own)], n, regions, build, device, signs)[0])
    return out


def fit_alone(panels, last, rate, starts, device, signs=True):
    """The network member of each panel of one city, all trained together."""
    return Attention.together(rate, starts, [parts(p, last, rate) for p in panels], 1, 1, device=device, signs=signed(panels[0].input_names, rate) if signs else None)


def rates(c, du, dp):
    """Eqs. (2) and (3): unemployment, employment and participation from the averaged changes."""
    e, p = c.history[:, -1].T[..., None]
    u1, p1 = unemployment(e, p) + du, p + dp
    return np.stack([u1, employment(u1, p1), p1])
