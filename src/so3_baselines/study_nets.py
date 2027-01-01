"""Networks compared in the two earlier studies: LSTNet, the network of PSANH with its two linear parts, and TSMixer.

Source (the author's own): hamiltonianEconomia, datasets/mixed-panel/{lstnet,arch,seasonal,posthoc}.py, and ExplicableMLempleo,
FG-TPL/Benchmarks/multi-output-forecasters/nets.py. LSTNet: Lai et al., SIGIR 2018 (github.com/laiguokun/LSTNet).

What changes for this panel, besides what `studies.py` says: an outside input is one value at the origin, so the convolution does
not read it; it enters the last layer of each network, and the ridge part of PSANH."""
from copy import copy

import numpy as np
import torch
from City_Margins import forecaster as F
from City_Margins.together import Group, Recurrent, generators
from torch import nn

from . import studies as S
from .panel import HORIZONS, PANDEMIC, WINDOW, own_means, pandemic_weight

H, HIDDEN, PERIOD, HIGHWAY, EPOCHS = len(HORIZONS), 32, 4, 4, 300
KINDS = ("LSTNet", "PSANH network", "PSANH network, linear part of LSTNet")


class Core(nn.Module):
    """Convolution, recurrent layer and recurrent layer over quarters a year apart."""

    width = HIDDEN + PERIOD * HIDDEN

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, HIDDEN, 3, padding=1)
        self.gru, self.skip = (Recurrent(HIDDEN, HIDDEN, batch_first=True) for _ in range(2))
        self.drop = nn.Dropout(.2)

    def forward(self, z):
        n = len(z)
        c = self.drop(torch.relu(self.conv(z.transpose(1, 2)))).transpose(1, 2)
        r = self.gru(c)[1][-1]
        s = c.reshape(n, WINDOW // PERIOD, PERIOD, -1).transpose(1, 2).reshape(n * PERIOD, WINDOW // PERIOD, -1)
        return torch.cat([self.drop(r), self.drop(self.skip(s)[1][-1].reshape(n, -1))], 1)


class LSTNet(nn.Module):
    """One model for all the cities, without effects of city or season."""

    def __init__(self, channels, inputs):
        super().__init__()
        self.core = Core(channels)
        self.head, self.highway = nn.Linear(Core.width + inputs, H), nn.Linear(HIGHWAY, H)

    def forward(self, x):
        return self.head(torch.cat([self.core(x["z"]), x["inputs"]], 1)) + self.highway(x["z"][:, -HIGHWAY:, 0])

    def penalty(self):
        return 0.


class PSANHNet(nn.Module):
    """The same core with effects of city and region, levels by season, and a linear part: the ridge or the one of LSTNet."""

    def __init__(self, channels, inputs, start, season, linear):
        super().__init__()
        region, city = season
        self.linear, self.core = linear, Core(channels)
        if linear == "ridge":
            self.flat = nn.Linear(len(start), H, bias=False)
            self.flat.weight = nn.Parameter(torch.tensor(start.T, dtype=torch.float32))
        else:
            self.highway = nn.Linear(HIGHWAY, H)
        self.city, self.region = nn.Embedding(len(city), 8), nn.Embedding(len(region), 4)
        nn.init.zeros_(self.city.weight)
        self.head = nn.Linear(Core.width + 12 + inputs, H)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.of_region, self.of_city = (nn.Parameter(torch.tensor(a, dtype=torch.float32)) for a in season)

    def forward(self, x):
        line = self.flat(x["flat"]) if self.linear == "ridge" else self.highway(x["z"][:, -HIGHWAY:, 0])
        level, q = self.of_region[x["region"]] + self.of_city[x["city"]], x["quarter"]
        at = lambda k: level.gather(1, (k % 4)[:, None])
        season = torch.cat([at(q + h) - at(q) for h in HORIZONS], 1)
        return line + self.head(torch.cat([self.core(x["z"]), self.city(x["city"]), self.region(x["region"]), x["inputs"]], 1)) + season

    def penalty(self):
        return .01 * self.city.weight.square().mean() + .1 * self.of_city.square().mean() + .01 * self.of_region.square().mean()


def season_levels(s, residual, n, regions):
    """Levels by quarter of each region and city, from what the ridge leaves one quarter ahead."""
    level, quarter = np.zeros((n, 4)), (s.quarter + 1) % 4
    owner = np.array([s.region[s.city == c][0] for c in range(n)])
    for c in range(n):
        means = np.zeros(4)
        for q in range(4):
            v = residual[(s.city == c) & (quarter == q) & ~np.isnan(residual)]
            means[q] = v.mean() if len(v) >= 2 else 0.
        path = np.cumsum(means - means.mean())  # a year returns to its start
        level[c] = path - path.mean()
    region = np.zeros((regions, 4))
    for r in range(regions):
        members = [c for c in np.flatnonzero(owner == r) if level[c].any()]
        if members:
            region[r] = level[members].mean(0)
    return region, np.where(level.any(1)[:, None], level - region[owner], 0.)


def tensors(s, units, n):
    f = lambda a: torch.as_tensor(a, dtype=torch.float32)
    z, inputs = units(s)
    return {"z": f(z), "inputs": f(inputs), "flat": f(S.flat(s, units, n)), **{k: torch.as_tensor(getattr(s, k), dtype=torch.long) for k in ("city", "region", "quarter")}}


def setup(kind, s, y, weight, penalty, n, regions, valid=None, own=None):
    """What a training reads: units, a maker of networks, inputs, targets, their weight by case and by cell, and the validation."""
    units = S.Units(s, own)
    x = tensors(s, units, n)
    if kind == "LSTNet":
        make = lambda: LSTNet(x["z"].shape[2], x["inputs"].shape[1])
    else:
        table = S.flat(s, units, n)
        start = S.ridge(table, y, penalty, n)
        season = season_levels(s, y[:, 0] - table @ start[:, 0], n, regions)
        make = lambda: PSANHNet(x["z"].shape[2], x["inputs"].shape[1], start, season, "ridge" if kind == KINDS[1] else "highway")
    w = torch.as_tensor(1 / S.city_scale(s, y, n)[s.city] ** 2, dtype=torch.float32)
    t = torch.as_tensor(y, dtype=torch.float32)
    ok = ~torch.isnan(t)
    check = None
    if valid is not None:
        tv = torch.as_tensor(valid[1], dtype=torch.float32)
        check = tensors(valid[0], units, n), torch.nan_to_num(tv), ~torch.isnan(tv)
    return units, make, x, torch.nan_to_num(t), w / w.mean(), ok * torch.as_tensor(weight, dtype=torch.float32), ok.sum(), check


def train(kind, seed, s, y, weight, penalty, n, regions, epochs, valid=None, own=None):
    """One network, all the cases in each step. With `valid`, the epoch with the lowest error there is returned too."""
    torch.manual_seed(seed)
    units, make, x, t, w, cell, count, check = setup(kind, s, y, weight, penalty, n, regions, valid, own)
    net = make()
    step = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.01)
    best, chosen = np.inf, epochs
    for epoch in range(1, epochs + 1):
        net.train()
        step.zero_grad()
        loss = (((net(x) - t).square() * cell).sum(1) * w).sum() / count + net.penalty()
        loss.backward()
        step.step()
        if check is not None:
            net.eval()
            with torch.no_grad():
                error = (net(check[0]) - check[1])[check[2]].abs().mean().item()
            if error < best:
                best, chosen = error, epoch
    net.eval()
    return net, units, chosen


class Penalized(nn.Module):
    """A network that gives its penalty beside its output, because only `forward` sees the values of a joint training."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x), self.net.penalty()


def train_many(kind, starts, s, y, weight, penalty, n, regions, epochs, valid=None, own=None, device="cpu"):
    """The networks of `train`, one for each start, in one computation. `epochs` is one number, or one for each network."""
    units, make, x, t, w, cell, count, check = setup(kind, s, y, weight, penalty, n, regions, valid, own)
    nets, _ = generators(starts, lambda: Penalized(make()))
    move = lambda v: {k: a.to(device) for k, a in v.items()} if isinstance(v, dict) else v.to(device)
    x, t, w, cell, count = map(move, (x, t, w, cell, count))
    epochs, errors = [epochs] * len(nets) if isinstance(epochs, int) else list(epochs), []
    group = Group(nets, .005, .01, None, device)

    def loss(net):
        out, penalty = net(x)
        return (((out - t).square() * cell).sum(1) * w).sum() / count + penalty, count

    if check is not None:
        xv, tv, okv = map(move, check)
        score = lambda net: ((net(xv)[0] - tv).abs() * okv).sum() / okv.sum()
    for epoch in range(1, max(epochs) + 1):
        group.step(loss)
        if check is not None:
            errors.append(group.read(score))
        done = [i for i, m in enumerate(group.live) if epochs[m] == epoch]
        if done:
            group.retire(done)
    chosen = (torch.stack(errors).cpu().numpy().argmin(0) + 1).tolist() if check is not None else epochs
    return [m.net for m in nets], units, chosen


class Network:
    """Mean of the networks started from `starts`; the four validation origins choose the epochs, and then each one is fitted again."""

    def __init__(self, panel, last, rate, kind, starts, device=None, left_out=()):
        torch.set_num_threads(1)
        torch.set_flush_denormal(True)
        self.n, self.rate, regions = len(panel.cities), rate, len(set(panel.regions))
        (o, s, y), (oi, si, yi), (_, sv, yv) = S.parts(panel, last, rate, left_out)
        penalty = None
        if kind != "LSTNet":
            units = S.Units(si, own_means(panel, last - 4))
            a, b = S.flat(si, units, self.n), S.flat(sv, units, self.n)
            penalty = S.lowest(S.PENALTIES, lambda k: np.nanmean(np.abs(b @ S.ridge(a, yi, k, self.n) - yv)))
        weight = lambda origins, until: self.weights(panel, origins, rate, until) if kind != "LSTNet" else np.ones((len(origins) * self.n, H))
        inner = (si, yi, weight(oi, last - 4), penalty, self.n, regions, EPOCHS, (sv, yv), own_means(panel, last - 4))
        full = lambda epochs: (s, y, weight(o, last), penalty, self.n, regions, epochs, None, own_means(panel, last))
        if device is not None:
            self.epochs = train_many(kind, starts, *inner, device)[2]
            self.nets, self.units, _ = train_many(kind, starts, *full(self.epochs), device)
            return
        self.nets, self.epochs = [], []
        for seed in starts:
            chosen = train(kind, seed, *inner)[2]
            net, self.units, _ = train(kind, seed, *full(chosen))
            self.nets.append(net)
            self.epochs.append(chosen)

    def weights(self, panel, origins, rate, until):
        """Lower weight of the outcomes of 2020 and 2021, with the quarters up to `until`."""
        flagged = np.isin(panel.quarters[0] + origins[:, None] + np.array(HORIZONS), PANDEMIC)
        return np.repeat(np.where(flagged, pandemic_weight(panel.rates[rate, :until + 1], panel.quarters), 1.), self.n, 0)

    def __call__(self, s):
        with torch.no_grad():
            x = tensors(s, self.units, self.n)
            return torch.stack([net(x) for net in self.nets]).mean(0).double().numpy()


class At:
    """A `Network` as a function of the cases of one origin, with gradient, so that `reasons.py` can read it.

    It repeats `tensors` with torch. The flags of the window are context: they are those of the origin, whatever history is given."""

    def __init__(self, network, panel, origin):
        self.network = network
        self.flags = torch.as_tensor(panel.flags[:, origin - WINDOW + 1:origin + 1].transpose(2, 1, 0).copy())  # city, quarter, flag

    def only(self, which):
        """The mean of some of the networks."""
        out = copy(self)
        out.network = copy(self.network)
        out.network.nets = [self.network.nets[i] for i in which]
        return out

    def tensor(self, history, inputs, c):
        """Change [case, horizon] in points."""
        net, f = self.network, lambda a: torch.as_tensor(a, dtype=history.dtype)
        u, city, quarter = net.units, *(torch.as_tensor(a, dtype=torch.long) for a in (c.city, c.quarter))
        order = [net.rate, *(k for k in range(3) if k != net.rate)]
        z = (torch.cat([F.states(history)[..., order], self.flags[city].to(history.dtype)], -1) - f(u.center)) / f(u.spread)
        v = (inputs / f(u.own[c.city]) - f(u.input_center)) / f(u.input_spread)
        v = torch.cat([torch.nan_to_num(v), torch.isnan(v[:, np.flatnonzero(u.late)]).to(v.dtype)], 1)
        table = torch.cat([v.new_ones(len(v), 1), z.flatten(1), v, *(torch.eye(k, dtype=v.dtype)[i] for k, i in ((4, quarter), (net.n, city)))], 1)
        x = {"z": z.float(), "inputs": v.float(), "flat": table.float(), "city": city, "region": torch.as_tensor(c.region, dtype=torch.long), "quarter": quarter}
        return torch.stack([m(x) for m in net.nets]).mean(0).double()

    def __call__(self, c, horizons=range(H)):
        with torch.no_grad():
            return self.tensor(torch.as_tensor(c.history), torch.as_tensor(c.inputs), c).numpy()[:, list(horizons)]


class Mixer(nn.Module):
    """TSMixer in the compact form of the second study: layers that mix the quarters and then the series.

    It takes the place of the transformer of PTAH, with the same training, hidden series, linear path and context."""

    def __init__(self, rate, inputs, cities, regions, flags):
        super().__init__()
        self.rate, w = rate, F.WIDTH
        self.city, self.region, self.season = nn.Embedding(cities, 8), nn.Embedding(regions, 4), nn.Embedding(cities * 4, H)
        nn.init.normal_(self.city.weight, std=.05)
        nn.init.zeros_(self.season.weight)
        self.highway, self.drop = nn.Linear(WINDOW + 4, H), nn.Dropout(.2)
        self.enter = nn.Linear(6, w)
        self.norm = nn.ModuleList([nn.LayerNorm(w) for _ in range(2)])
        self.time = nn.ModuleList([nn.Sequential(nn.Linear(WINDOW, WINDOW), nn.ReLU(), nn.Dropout(.2), nn.Linear(WINDOW, WINDOW)) for _ in range(2)])
        self.mix = nn.ModuleList([nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.ReLU(), nn.Dropout(.2), nn.Linear(w, w)) for _ in range(2)])
        self.head = nn.Linear(w + 3 + 2 * inputs + 12 + 4 + flags, H)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z, level, inputs, city, region, quarter, flags, shown=None):
        if shown is None:
            shown = z.new_ones(len(z), 3 + inputs.shape[1])
        inputs, shown = F.hidden(inputs, shown)
        z, level, inputs = z * shown[:, None, :3], level * shown[:, :3], inputs * shown[:, 3:]
        r, q = self.rate, torch.eye(4, dtype=z.dtype, device=z.device)[quarter]
        t = self.enter(torch.cat([z, shown[:, None, :3].expand(-1, WINDOW, -1)], 2))
        for norm, time, mix in zip(self.norm, self.time, self.mix):
            t = t + time(norm(t).transpose(1, 2)).transpose(1, 2)
            t = t + mix(t)
        base = self.highway(torch.cat([z[:, :-1, r], level[:, r:r + 1], q], 1)) + self.season(city * 4 + quarter)
        return base + self.head(torch.cat([t.mean(1), level, inputs, shown[:, 3:], self.drop(self.city(city)), self.region(region), q, flags], 1))


def change(panel, last, origins, rate, kind, starts):
    """Change [origin, city, horizon] of one method fitted with the quarters up to `last`."""
    if kind == "TSMixer":
        model = F.fit(panel, last, rate, starts, members=("attention",), build=Mixer, signs=False)["attention"]
        out = model(F.cases(panel, origins))
    else:
        out = Network(panel, last, rate, kind, starts)(S.samples(panel, origins, rate))
    return out.reshape(len(origins), -1, H)


def changes(panel, last, origins, rate, kind, starts, device):
    """Changes [network, origin, city, horizon] of the same method, with all its networks trained together."""
    if kind == "TSMixer":
        model = F.fit(panel, last, rate, starts, members=("attention",), build=Mixer, device=device, signs=False)["attention"]
        out = [model.only([k])(F.cases(panel, origins)) for k in range(len(starts))]
    else:
        model = Network(panel, last, rate, kind, starts, device)
        with torch.no_grad():
            x = tensors(S.samples(panel, origins, rate), model.units, model.n)
            out = [net(x).double().numpy() for net in model.nets]
    return np.stack(out).reshape(len(starts), len(origins), -1, H)
