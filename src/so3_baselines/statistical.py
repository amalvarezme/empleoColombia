"""Seasonal naive, AutoARIMA and AutoETS of statsforecast, for each city and rate alone, with the defaults of the library."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

from .panel import HORIZONS, empty_forecasts, refits

MODELS = {"seasonal naive": SeasonalNaive, "AutoARIMA": AutoARIMA, "AutoETS": AutoETS}


def one_series(name, plan, y):
    """Forecasts (origin, horizon) of one series. Form and coefficients come from the refit; the state is updated to each origin."""
    out = np.full((len(y), len(HORIZONS)), np.nan)
    for last, origins in plan:
        model = None if name == "seasonal naive" else MODELS[name](season_length=4).fit(y[:last + 1])
        for o in origins:
            seen = y[:o + 1].copy()
            if model is None:
                out[o] = MODELS[name](season_length=4).forecast(seen, h=len(HORIZONS))["mean"]
            elif o == last:
                out[o] = model.predict(h=len(HORIZONS))["mean"]
            else:
                out[o] = model.forward(seen, h=len(HORIZONS))["mean"]
    return out


def forecast(panel, name, first_year, every="year", workers=8):
    out, plan = empty_forecasts(panel), refits(panel, first_year, every)
    cells = [(r, c) for r in range(out.shape[0]) for c in range(out.shape[2])]
    series = [panel.rates[r, :, c].copy() for r, c in cells]
    job = partial(one_series, name, plan)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(job, series, chunksize=3))
    else:
        results = [job(y) for y in series]
    for (r, c), f in zip(cells, results):
        out[r, :, c] = f
    return out
