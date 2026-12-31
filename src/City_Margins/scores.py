"""Scores of H2 (dominant margin) and H5 (reasons divided by margin), one value for each case."""
import numpy as np

from so3_baselines.panel import PANDEMIC

from .margins import dominant, margins
from .reasons import SURVEY

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Reasons by margin"],
    "equations": ["11", "12"],
    "invariants": ["perfect_forecast_names_every_margin", "divided_reason_beats_undivided_when_margins_differ"],
}

REFERENCES = ("city mean", "seasonal mean", "same quarter, last year", "last four quarters, with season")


def references(rate, quarters, origin, horizon=1):
    """The four references of H2 for one rate [quarter, city], with quarters up to the origin only.

    The long means leave out 2020 and 2021. The two references of recent quarters keep what an analyst would have seen."""
    recent = rate[origin - 3:origin + 1].mean(0)
    keep = ~np.isin(quarters[:origin + 1], PANDEMIC)
    x, q = rate[:origin + 1][keep], quarters[:origin + 1][keep] % 4
    season = x[q == (quarters[origin] + horizon) % 4].mean(0)
    whole = x[:len(x) - len(x) % 4].mean(0)  # complete years, so that every quarter weighs the same
    return dict(zip(REFERENCES, (x.mean(0), season, rate[origin + horizon - 4], recent + season - whole)))


def named(e0, p0, e1, p1, e_hat, p_hat, least=1.):
    """Eq. (11), by case: 1 if the forecast names the margin that dominated, NaN if the observed change is below `least`."""
    m = margins(e0, p0, e1, p1)
    hit = dominant(*margins(e0, p0, e_hat, p_hat)) == dominant(*m)
    return np.where(np.abs(m[0]) + np.abs(m[1]) >= least, hit.astype(float), np.nan)


def agreement(phi, confirmed, confirmed_whole, moved, forecast):
    """Eq. (12), by case and margin: agreement of each reason with `moved`, the observed margin minus its mean in the past origins.

    `one reason, opposite sign` is the leading reason of employment, with its sign turned for participation; it needs that reason confirmed too. `phi` is [case, block, margin] and `forecast` is F - b [case, margin]. NaN where one of the two reasons is not confirmed."""
    n, right = np.arange(len(phi)), np.sign(moved)
    parts, whole = np.abs(phi[:, SURVEY:]), np.abs(phi.sum(-1)[:, SURVEY:])
    lead, other = parts.argmax(1) + SURVEY, whole.argmax(1) + SURVEY  # [case, margin] and [case]
    own = np.stack([phi[n, lead[:, q], q] for q in range(2)], -1)
    keep = np.stack([confirmed[n, lead[:, q], q] for q in range(2)], -1) & confirmed_whole[n, other][:, None]
    score = lambda s: np.where(keep, (np.sign(s) == right).astype(float), np.nan)
    return {"divided": score(own), "undivided": score(np.repeat(phi.sum(-1)[n, other][:, None], 2, 1)),
            "same input, divided": score(phi[n, other]), "one reason, opposite sign": np.where(keep[:, :1], score(np.stack([own[:, 0], -own[:, 0]], -1)), np.nan), "forecast margin": score(forecast), "lead": lead, "lead whole": other}
