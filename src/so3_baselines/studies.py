"""Methods compared in the first study, written again for the cities: persistence, local linear, SARIMA, pooled ridge and boosting.

Source (the author's own): hamiltonianEconomia, datasets/mixed-panel/{mixed,seasonal}.py and
implementations/unemployment-forecast/src/Unemployment_Forecast/{baselines,families}.py. City takes the place of economy.

What changes for this panel:
- the window holds the three rates, the fitted one first, and the two flags; each outside input is one value at the origin;
- only an input that starts late can be missing: it enters as zero with a mark of its own, as the masks of the study do;
- the series of SARIMA is one segment, because the national office joined the rates across the change of sample."""
from dataclasses import dataclass, fields

import numpy as np

from .panel import HORIZONS, RATES, WINDOW, empty_forecasts, own_means, refits

H, SEASON = len(HORIZONS), 4
PENALTIES = (1e-3, 1e-2, 1e-1, 1., 10.)
BOOST = {"learning_rate": .05, "max_iter": 200, "min_samples_leaf": 20, "random_state": 0}
FITTED = ("unemployment", "participation")  # employment follows from the identity


@dataclass(frozen=True)
class Samples:
    """One row for each origin and city, by origin and then by city."""

    x: np.ndarray  # case, quarter of the window, (fitted rate, the other two, flags)
    inputs: np.ndarray  # case, input, at the origin
    city: np.ndarray
    region: np.ndarray
    quarter: np.ndarray  # of the origin, 0 to 3
    seasonal: np.ndarray  # case, horizon: change of the seasonal naive

    def __len__(self):
        return len(self.city)

    def __getitem__(self, i):
        return Samples(*(getattr(self, f.name)[i] for f in fields(self)))


def samples(panel, origins, rate):
    o, n = np.asarray(origins), len(panel.cities)
    order = [rate, *(k for k in range(len(RATES)) if k != rate)]
    names = sorted(set(panel.regions))
    window = np.stack([np.concatenate([panel.rates[order, k - WINDOW + 1:k + 1], panel.flags[:, k - WINDOW + 1:k + 1]]) for k in o])
    last = panel.rates[rate, o]
    before = np.stack([panel.rates[rate, o + h - SEASON] - last for h in HORIZONS], -1)
    return Samples(window.transpose(0, 3, 2, 1).reshape(len(o) * n, WINDOW, -1), panel.inputs[:, o].transpose(1, 2, 0).reshape(len(o) * n, -1),
                   np.tile(np.arange(n), len(o)), np.tile([names.index(r) for r in panel.regions], len(o)), np.repeat(panel.quarters[o] % 4, n), before.reshape(-1, H))


def changes(panel, origins, rate, last, left_out=()):
    """Change from each origin [case, horizon]; NaN after the quarter `last`.

    With `left_out`, the outcomes of those origins, and the changes that end in their first outcome, are NaN too, as in `forecaster.targets`."""
    o = np.asarray(origins)
    out = np.full((len(o), len(panel.cities), H), np.nan)
    for j, h in enumerate(HORIZONS):
        ok = (o + h <= last) & ~np.isin(o, left_out) & ~np.isin(o + h - 1, left_out)
        out[ok, :, j] = panel.rates[rate, o[ok] + h] - panel.rates[rate, o[ok]]
    return out.reshape(-1, H)


def parts(panel, last, rate, left_out=()):
    """Training with the quarters up to `last`, inner training up to a year before, and the four validation origins between them."""
    full, inner, valid = np.arange(WINDOW - 1, last), np.arange(WINDOW - 1, last - 4), np.arange(last - 4, last)
    return [(o, samples(panel, o, rate), changes(panel, o, rate, end, left_out)) for o, end in ((full, last), (inner, last - 4), (valid, last))]


def city_scale(s, y, n):
    """Root mean square of the seasonal-naive error of each city in training, at least 0.1 points."""
    e, out = y - s.seasonal, np.ones(n)
    for c in range(n):
        v = e[s.city == c]
        v = v[~np.isnan(v)]
        if len(v) >= 4:
            out[c] = max(np.sqrt((v ** 2).mean()), .1)
    return out


class Units:
    """Mean and spread of every channel and input in training; the flags stay as they are. `own` divides the inputs of each city first."""

    def __init__(self, s, own=None):
        flat = s.x.reshape(-1, s.x.shape[-1])
        self.center, self.spread = flat.mean(0), flat.std(0)
        self.center[len(RATES):], self.spread[len(RATES):] = 0., 1.
        self.own = np.ones((s.city.max() + 1, s.inputs.shape[1])) if own is None else own
        inputs = s.inputs / self.own[s.city]
        self.late = np.isnan(inputs).any(0)  # inputs that need a mark
        self.input_center, self.input_spread = np.nanmean(inputs, 0), np.nanstd(inputs, 0)
        for k in (self.spread, self.input_spread):
            k[k <= 1e-6] = 1.

    def __call__(self, s):
        inputs = (s.inputs / self.own[s.city] - self.input_center) / self.input_spread
        return (s.x - self.center) / self.spread, np.column_stack([np.nan_to_num(inputs), np.isnan(inputs[:, self.late])])


def flat(s, units, n):
    """Constant, window, inputs, quarter of the origin and city; the city columns are the last n."""
    z, inputs = units(s)
    return np.column_stack([np.ones(len(s)), z.reshape(len(s), -1), inputs, np.eye(4)[s.quarter], np.eye(n)[s.city]])


def ridge(f, y, penalty, effects):
    """One ridge for each horizon: `penalty` on the slopes, ten times that on the last `effects` columns, none on the constant."""
    pen = np.r_[0., np.full(f.shape[1] - 1 - effects, penalty), np.full(effects, 10 * penalty)] * len(f)
    out = np.zeros((f.shape[1], y.shape[1]))
    for j in range(y.shape[1]):
        ok = ~np.isnan(y[:, j])
        if ok.sum() >= 5:
            out[:, j] = np.linalg.lstsq(np.vstack([f[ok], np.diag(np.sqrt(pen))]), np.r_[y[ok, j], np.zeros(len(pen))], rcond=None)[0]
    return out


def lowest(penalties, error):
    return min(penalties, key=error)


class Ridge:
    """Pooled ridge with city effects and one effect for each city and quarter of the target."""

    def __init__(self, s, y, penalty, n, own=None):
        self.units, self.n = Units(s, own), n
        self.w = [ridge(self.table(s, h), y[:, [j]], penalty, n + 4 * n) for j, h in enumerate(HORIZONS)]

    def table(self, s, h):
        season = np.zeros((len(s), 4 * self.n))
        season[np.arange(len(s)), s.city * 4 + (s.quarter + h) % 4] = 1.
        return np.column_stack([flat(s, self.units, self.n), season])

    def __call__(self, s):
        return np.column_stack([self.table(s, h) @ w for h, w in zip(HORIZONS, self.w)])


def pooled_ridge(panel, last, rate):
    (_, s, y), (_, si, yi), (_, sv, yv) = parts(panel, last, rate)
    n, own, earlier = len(panel.cities), own_means(panel, last), own_means(panel, last - 4)
    return Ridge(s, y, lowest(PENALTIES, lambda k: np.nanmean(np.abs(Ridge(si, yi, k, n, earlier)(sv) - yv))), n, own)


class Boosting:
    """Pooled gradient boosting on the inputs of the ridge, one model for each horizon. Nothing is chosen."""

    def __init__(self, panel, last, rate):
        from sklearn.ensemble import HistGradientBoostingRegressor

        _, s, y = parts(panel, last, rate)[0]
        self.units, self.n, self.models = Units(s, own_means(panel, last)), len(panel.cities), []
        w = 1 / city_scale(s, y, self.n)[s.city] ** 2
        for j, h in enumerate(HORIZONS):
            ok = ~np.isnan(y[:, j])
            self.models.append(HistGradientBoostingRegressor(**BOOST).fit(self.table(s, h)[ok], y[ok, j], w[ok] / w.mean()))

    def table(self, s, h):
        return np.column_stack([flat(s, self.units, self.n), np.eye(4)[(s.quarter + h) % 4]])

    def __call__(self, s):
        return np.column_stack([m.predict(self.table(s, h)) for h, m in zip(HORIZONS, self.models)])


class LocalLinear:
    """For each city, its last four values of the rate and the quarter of the origin. Needs 12 origins, and 8 outcomes by horizon."""

    def __init__(self, panel, last, rate):
        _, s, y = parts(panel, last, rate)[0]
        self.fits = {}
        for c in range(len(panel.cities)):
            own, t = s[s.city == c], y[s.city == c]
            if len(own) < 12:
                continue
            values = own.x[:, :, 0]
            center, spread = values.mean(), values.std()
            f = self.table(own, center, spread)
            w = np.full((f.shape[1], H), np.nan)
            for j in range(H):
                ok = ~np.isnan(t[:, j])
                if ok.sum() >= 8:
                    pen = np.sqrt(1e-2 * ok.sum()) * np.diag(np.r_[0., np.ones(f.shape[1] - 1)])
                    w[:, j] = np.linalg.lstsq(np.vstack([f[ok], pen]), np.r_[t[ok, j], np.zeros(len(pen))], rcond=None)[0]
            self.fits[c] = center, spread, w

    @staticmethod
    def table(s, center, spread):
        return np.column_stack([np.ones(len(s)), (s.x[:, -4:, 0] - center) / (spread if spread > 1e-6 else 1.), np.eye(4)[s.quarter][:, 1:]])

    def __call__(self, s):
        out = np.full((len(s), H), np.nan)
        for c, (center, spread, w) in self.fits.items():
            out[s.city == c] = self.table(s[s.city == c], center, spread) @ w
        return out


_GRID = np.linspace(-.9, .9, 9)
_SHORT, _YEAR = (a.ravel() for a in np.meshgrid(_GRID, _GRID))
FILTERS = np.column_stack([np.ones_like(_SHORT), -_SHORT, -_YEAR, _SHORT * _YEAR])  # errors with one lag and one yearly lag


def sarima_step(series, k):
    """Next value of the rate `k` of a series [quarter, 3]: a regression on the other two rates of four quarters before, with
    errors SARIMA(1,0,0)(1,0,0)4. The two coefficients of the errors come from a grid; the rest is solved for each of them."""
    keep = [j for j in range(3) if j != k]
    lags, goal = series[:-SEASON, keep], series[SEASON:, k]
    center, spread, level = lags.mean(0), lags.std(0).clip(.5), goal.mean()
    seen = np.column_stack([goal - level, np.ones(len(lags)), (lags - center) / spread])
    moved = [seen]
    for lag in (1, SEASON, SEASON + 1):
        v = np.zeros_like(seen)
        v[lag:] = seen[:-lag] if len(seen) > lag else 0.
        moved.append(v)
    f = np.einsum("gl,ltc->gtc", FILTERS, np.stack(moved))
    y, x = f[..., :1], f[..., 1:]
    xt = x.swapaxes(1, 2)
    beta = np.linalg.solve(xt @ x + np.diag([0., .1, .1]), xt @ y)
    score = ((y - x @ beta) ** 2).sum((1, 2)) + .1 * (beta[:, 1:, 0] ** 2).sum(1) + .25 * max(goal.var(), 1.) * (FILTERS[:, 1:3] ** 2).sum(1)
    best = int(score.argmin())
    b = beta[best, :, 0]
    errors = np.r_[0., seen[:, 0] - seen[:, 1:] @ b]
    out = level + b[0] + (series[-SEASON, keep] - center) / spread @ b[1:] - FILTERS[best, 1:] @ errors[[-1, -SEASON, -SEASON - 1]]
    return float(np.clip(out, 0., 100.))


def sarima_city(rates, origins):
    """Changes [rate, origin, horizon] of one city [rate, quarter], fitted again at every origin with the quarters up to it.

    The regressors of the four quarters ahead are already observed at the origin; the errors use the earlier steps."""
    out = np.empty((3, len(origins), H))
    for i, o in enumerate(origins):
        series = rates[:, :o + 1].T
        for h in range(H):
            series = np.vstack([series, [sarima_step(series, j) for j in range(3)]])
        out[:, i] = (series[-H:] - rates[:, o]).T
    return out


def sarima(panel, origins, workers=1):
    from joblib import Parallel, delayed

    done = Parallel(workers)(delayed(sarima_city)(panel.rates[:, :, c], origins) for c in range(len(panel.cities)))
    return np.stack(done, 2)  # rate, origin, city, horizon


POOLED = {"pooled ridge": pooled_ridge, "gradient boosting": Boosting, "local linear": LocalLinear}


def forecast(panel, name, first_year, workers=1):
    """Forecasts of unemployment and participation; those of employment are empty."""
    out, fitted = empty_forecasts(panel), [RATES.index(k) for k in FITTED]
    for last, origins in refits(panel, first_year):
        for r in fitted:
            if name == "persistence":
                move = np.zeros((len(origins), len(panel.cities), H))
            elif name == "SARIMA":
                continue
            else:
                move = POOLED[name](panel, last, r)(samples(panel, origins, r)).reshape(len(origins), -1, H)
            out[r, origins] = panel.rates[r, origins][..., None] + move
    if name == "SARIMA":
        origins = [o for _, k in refits(panel, first_year) for o in k]
        move = sarima(panel, origins, workers)
        for r in fitted:
            out[r, origins] = panel.rates[r, origins][..., None] + move[r]
    return out
