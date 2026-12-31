"""Pooled linear panel with city effects, fitted with statsmodels: one regression for each rate and horizon.

The change of a rate from the origin is regressed on the information of the reference version: eight quarters of employment and
of participation, the inputs at the origin, the flags, the quarter of the year of the target and one constant for each city.
An input that starts late has a constant of its own for the cases without a value."""
import numpy as np
import statsmodels.api as sm

from .panel import HORIZONS, PANDEMIC, RATES, WINDOW, empty_forecasts, own_means, pandemic_weight, refits

REFERENCE_SHARE = "share_other"  # the shares of the fields add up to one, so one of them is the reference


def design(panel, origins, horizon, own, inputs="all"):
    """Rows by origin and then by city. `own` [city, input] divides the inputs."""
    n, eye = len(panel.cities), np.eye(len(panel.cities))
    keep = [i for i, k in enumerate(panel.input_names) if inputs == "all" and k != REFERENCE_SHARE]
    rows = []
    for o in origins:
        lags = [panel.rates[RATES.index(k), o - WINDOW + 1:o + 1].T for k in ("employment", "participation")]
        season = np.tile(np.arange(1, 4) == (panel.quarters[o] + horizon) % 4, (n, 1)).astype(float)
        rows.append(np.hstack([*lags, panel.inputs[keep, o].T / own[:, keep], panel.flags[:, o].T, season, eye]))
    return np.concatenate(rows)


def forecast(panel, first_year, every="year", inputs="all", weighted=True):
    if inputs not in ("all", "labor"):
        raise ValueError("inputs is 'all' or 'labor'")
    out = empty_forecasts(panel)
    for last, origins in refits(panel, first_year, every):
        own = own_means(panel, last)
        for j, h in enumerate(HORIZONS):
            past = np.arange(WINDOW - 1, last - h + 1)  # origins whose outcome is known at the refit
            x, new = design(panel, past, h, own, inputs), design(panel, origins, h, own, inputs)
            late = np.isnan(x).any(0)
            x, new = (np.column_stack([np.isnan(a[:, late]), a]) for a in (x, new))
            varies = np.nanstd(x, 0) > 1e-9  # a flag that was never raised before the refit has no coefficient
            x, new = x[:, varies], new[:, varies]
            center, scale = np.nanmean(x, 0), np.nanstd(x, 0)
            center[-len(panel.cities):], scale[-len(panel.cities):] = 0., 1.
            flagged = np.repeat(np.isin(panel.quarters[past + h], PANDEMIC), len(panel.cities))
            for r in range(len(RATES)):
                y = (panel.rates[r, past + h] - panel.rates[r, past]).ravel()
                low = pandemic_weight(panel.rates[r, :last + 1], panel.quarters) if weighted else 1.
                fit = sm.WLS(y, np.nan_to_num((x - center) / scale), weights=np.where(flagged, low, 1.)).fit()
                change = fit.predict(np.nan_to_num((new - center) / scale)).reshape(len(origins), -1)
                out[r, origins, :, j] = panel.rates[r, origins] + change
    return out
