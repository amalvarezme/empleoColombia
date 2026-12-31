"""Panel of cities and quarters, calendar of the refits, scored quarters and weight of the pandemic."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATES = ("unemployment", "employment", "participation")
HORIZONS = (1, 2, 3, 4)
WINDOW = 8
PANDEMIC = range(2020 * 4, 2022 * 4)  # 2020Q1 to 2021Q4, as year * 4 + quarter - 1
FIRST_SCORED = 2013 * 4
FLAGS = ("pandemic", "new_frame")
ENDS = {("Quibdo", "relative_inflation"): 2019 * 4}  # series no longer published: first quarter without it, in one city
FORCE = "labor_force"  # thousands of persons; turns an error in points into persons and is never an input


@dataclass(frozen=True)
class Panel:
    cities: tuple
    quarters: np.ndarray  # year * 4 + quarter - 1, without gaps
    rates: np.ndarray  # rate, quarter, city
    flags: np.ndarray  # flag, quarter, city
    inputs: np.ndarray  # input, quarter, city; already dated as usable at the origin; NaN before a series starts and after one in ENDS
    input_names: tuple
    regions: tuple = ()  # region of each city
    labor_force: np.ndarray | None = None  # quarter, city

    def label(self, t):
        q = int(self.quarters[t])
        return f"{q // 4}Q{q % 4 + 1}"


def read(path):
    with open(Path(path), newline="") as f:
        rows = list(csv.DictReader(f))
    names = tuple(k for k in rows[0] if k not in ("city", "region", "quarter", FORCE, *FLAGS, *RATES))
    force = (FORCE,) if FORCE in rows[0] else ()
    cities = tuple(sorted({r["city"] for r in rows}))
    number = lambda s: int(s[:4]) * 4 + int(s[5]) - 1
    quarters = np.array(sorted({number(r["quarter"]) for r in rows}))
    if len(rows) != len(cities) * len(quarters) or (np.diff(quarters) != 1).any():
        raise ValueError("the panel needs one row for each city and quarter, without gaps")
    out = {k: np.full((len(quarters), len(cities)), np.nan) for k in (*RATES, *FLAGS, *force, *names)}
    for r in rows:
        t, c = number(r["quarter"]) - quarters[0], cities.index(r["city"])
        for k in out:
            out[k][t, c] = float(r[k]) if r[k] != "" else np.nan
    # An input may start late in a city, and those in ENDS stop at a known quarter. Any other gap, or an empty rate, is an error of the data preparation.
    def hole(k, v):
        if k not in names:
            return np.isnan(v).any()
        gap = np.isnan(v) & np.maximum.accumulate(~np.isnan(v), 0)  # empty after the first value
        known = np.stack([quarters >= ENDS.get((c, k), np.inf) for c in cities], 1)
        return (gap & ~known).any() or (known & ~np.isnan(v)).any()

    empty = [k for k, v in out.items() if hole(k, v)]
    if empty:
        raise ValueError(f"empty or repeated cells in {empty}: only an input may be empty, before its first value or from the quarter given in ENDS")
    u, e, p = (out[k] for k in RATES)
    if np.abs(u - 100 * (1 - e / p)).max() > 1e-4:
        raise ValueError("the observed rates do not meet the identity")
    pick = lambda keys: np.stack([out[k] for k in keys])
    region = {r["city"]: r["region"] for r in rows}
    return Panel(cities, quarters, pick(RATES), pick(FLAGS), pick(names), names, tuple(region[c] for c in cities), out[FORCE] if force else None)


def refits(panel, first_year, every="year"):
    """Pairs (last quarter used to fit, origins forecast with that fit), as positions in the panel.

    With `year`, a model is fitted with all the quarters before year Y and serves the origins from the last quarter of Y-1 to
    the third of Y. Keyed by origin and not by target, so that no horizon sees a quarter after its origin."""
    start, last = first_year * 4 - 1 - int(panel.quarters[0]), len(panel.quarters) - 2  # the last origin has one outcome
    if start < WINDOW:
        raise ValueError("too few quarters before the first forecast")
    step = {"year": 4, "origin": 1}[every]
    return [(s, list(range(s, min(s + step, last + 1)))) for s in range(start, last + 1, step)]


def scored(panel, with_pandemic=False):
    """Mask of target quarters: 47 in the main test, 55 with the pandemic."""
    q = panel.quarters
    return (q >= FIRST_SCORED) & (with_pandemic | ~np.isin(q, PANDEMIC))


def pandemic_weight(series, quarters):
    """Weight in training of the target quarters of 2020 and 2021, for one rate (quarter, city) known up to the refit.

    Rule of the first study: 1 / kappa2, where kappa2 is the mean squared seasonal-naive error of the flagged cells over that of
    the others, each error divided by the root mean square of its city (at least 0.1 points). Never above 1."""
    error = series[4:] - series[:-4]
    error = error / np.maximum(np.sqrt((error ** 2).mean(0)), .1)
    flag = np.isin(quarters[4:len(series)], PANDEMIC)
    if not flag.any() or flag.all():
        return 1.
    return float(min(1., (error[~flag] ** 2).mean() / (error[flag] ** 2).mean()))


def own_means(panel, last):
    """Divisor of each city and input: for the graduates by 1,000 people, the mean of the city up to the quarter `last` and never
    less than 0.1; for the others, 1. As a level, the size of a city would hide the change within it. A series without any value up to
    `last` has no mean, so its later values stay hidden until a refit has seen some."""
    out = np.ones((len(panel.cities), len(panel.input_names)))
    own = [k.startswith("graduates_") for k in panel.input_names]
    out[:, own] = np.nanmean(panel.inputs[own, :last + 1], 1).T.clip(.1)
    return out


def empty_forecasts(panel):
    """Array rate, origin, city, horizon; NaN where nothing was forecast."""
    return np.full((len(RATES), len(panel.quarters), len(panel.cities), len(HORIZONS)), np.nan)


def absolute_errors(panel, forecasts):
    """Absolute error by rate, target quarter, city and horizon; NaN without forecast or outcome."""
    out = np.full(forecasts.shape, np.nan)
    for j, h in enumerate(HORIZONS):
        out[:, h:, :, j] = np.abs(forecasts[:, :-h, :, j] - panel.rates[:, h:])
    return out
