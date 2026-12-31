"""E7 on synthetic numbers: planted shares, the walk without return, the exact sum of the energy and the changed inputs of a slowdown."""
import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest
from City_Margins import forecaster as F
from City_Margins import reasons as R
from City_Margins.margins import margins
from City_Margins_Benchmark import readings as G
from so3_baselines.panel import read

QUARTERS = np.arange(2007 * 4, 2007 * 4 + 79)


@pytest.fixture(scope="module")
def signal():
    """The toy panel, in `datasets`."""
    return read(next(p for k in Path(__file__).resolve().parents if (p := k / "datasets" / "so3-toy-panel-v04" / "signal.csv").exists()))


def toy_states(seed, back):
    """Employment and participation of 23 cities that return by `back` each quarter to their own level, seen with the survey error."""
    rng = np.random.default_rng(seed)
    x, out = np.zeros((23, 2)), []
    for _ in range(len(QUARTERS)):
        x = (1 - back) * x + .7 * rng.normal(size=(23, 2))
        out.append(np.array([55., 63.]) + x)
    chol = np.linalg.cholesky([[1, G.ERROR[2]], [G.ERROR[2], 1]])
    return np.array(out) + rng.normal(size=(len(out), 23, 2)) @ chol.T * np.array(G.ERROR[:2])


def test_planted_regional_share_is_recovered():
    rng = np.random.default_rng(1)
    labels = np.repeat(np.arange(5), [7, 4, 7, 4, 1])
    x = rng.normal(size=(40, 5))[:, labels] * 2 + rng.normal(size=(40, 23))
    got = G.region_reading(x, labels, draws=999)
    y = x - x.mean(0)
    part = y - y.mean(1, keepdims=True)
    assert abs(sum(got[k] for k in ("common", "region", "city")) - 1) < 1e-12
    assert got["region"] > .4 and got["region"] > got["random groups, 95th percentile"] and got["region named"]
    planted = np.stack([part[:, labels == k].mean(1) for k in labels], 1)
    assert abs(got["region"] - (planted ** 2).sum() / (y ** 2).sum()) < 1e-12


def test_pure_noise_is_not_named():
    labels = np.repeat(np.arange(5), [7, 4, 7, 4, 1])
    got = G.region_reading(np.random.default_rng(2).normal(size=(40, 23)), labels, draws=999)
    assert not got["region named"]
    assert abs(got["noise alone"]["region"] - 4 / 23) < .02 and abs(got["noise alone"]["common"] - 1 / 23) < .01


def test_walk_without_return_does_not_pass_both_conditions():
    error = G.constant_error(len(QUARTERS), 23)
    walk = G.plane(toy_states(3, 0.), QUARTERS, error, walks=300)["observed, whole line"]
    assert walk["decay"] <= walk["walks, common part"]["decay, 95th percentile"] and not walk["return earned"]
    planted = G.plane(toy_states(3, .3), QUARTERS, error, walks=300)["observed, whole line"]
    assert planted["return earned"] and planted["smallest eigenvalue of R"] >= 0


def test_states_are_recovered_from_the_margins():
    rng = np.random.default_rng(4)
    e, p = rng.uniform(45, 60, 100), rng.uniform(58, 70, 100)
    e1, p1 = e + rng.normal(0, 3, 100), p + rng.normal(0, 3, 100)
    got = G.states_of(e, p, *margins(e, p, e1, p1))
    assert np.abs(got[0] - e1).max() < 1e-9 and np.abs(got[1] - p1).max() < 1e-9


def stored_form(panel, origins):
    """What E3 stores for these origins, made with functions that need no training."""
    n, owner, out = len(panel.cities), R.owners(panel.input_names), {}
    weights = np.random.default_rng(6).normal(size=(2, 2, len(panel.input_names))) * .05

    def changes(c, m):
        z = np.tanh(np.nan_to_num(c.inputs) / 10)
        return [z @ weights[m, q] + .1 * (c.history[:, -2, q] - c.history[:, -1, q]) for q in range(2)]

    def functions(c):
        du, dp = np.mean([changes(c, m) for m in range(2)], 0)
        return {"mean": R.forecast_margins(c.history, du, dp)}

    for t in origins:
        past = R.past_origins(panel, t)
        c = F.cases(panel, [t])
        back = R.without_lost(c, F.cases(panel, past)[(np.arange(n)[:, None] + n * np.arange(len(past))).ravel()])
        v = R.set_values(functions, c, back, owner)["mean"]
        parts = R.parts_of(v.mean(1))
        out |= {f"{t} set_values": v.astype("float32"), f"{t} change": np.stack([np.stack([changes(c, m)[q] for m in range(2)]) for q in range(2)]),
                f"{t} phi_members": np.stack([np.stack([parts, parts])]), f"{t} psi": np.stack([np.stack([parts, parts])])}
    return out


def test_energy_sum_is_exact(signal):
    """The stored form of E3, made with a function that needs no training."""
    got = G.energy(signal, stored_form(signal, [60, 61]))
    assert got["residual"] < 1e-8 and got["mismatch with the stored forecast"] < 1e-4
    total = got["base"] + got["parts"].sum(-1)
    assert np.abs(total - got["change of energy"]).max() < 1e-8
    assert np.abs(got["change of energy"]).max() > .01
    assert got["confirmed"].shape == got["parts"].shape == (2, 23, R.J)


def test_slowdown_lowers_only_the_growth_inputs(signal):
    names = signal.input_names
    seen = []

    class Linear:
        def __init__(self, weight):
            self.weight = weight

        def __call__(self, c, horizons=range(4)):
            seen.append(c.inputs.copy())
            v = self.weight * np.nan_to_num(c.inputs[:, names.index("activity_growth")])
            return np.stack([v for _ in horizons], 1)

    models = {k: {"trees": Linear(w), "attention": Linear(w)} for k, w in ((G.U, -.2), (G.P, 0.))}
    got = G.slowdown(signal, models, [60, 61])
    u = got[:, :, 2].sum(-1)  # variant, size, origin, city, horizon
    assert np.allclose(u, .2 * np.array(G.SIZES)[None, :, None, None, None])
    changed = {names[j] for x in seen for j in np.flatnonzero(np.any(~np.isclose(x, seen[0], equal_nan=True), 0))}
    assert changed == {"activity_growth", "department_growth", "expected_growth"}


def test_usual_state_skips_the_pandemic_and_needs_five_years():
    x = np.arange(len(QUARTERS), dtype=float)[:, None]
    got = G.usual(x, QUARTERS)
    at = lambda y: (y - 2007) * 4
    assert np.isnan(got[at(2011), 0]) and got[at(2012), 0] == np.mean([at(y) for y in range(2007, 2012)])
    assert got[at(2023), 0] == np.mean([at(y) for y in range(2007, 2023) if y not in (2020, 2021)])


def test_slope_on_the_distance_shows_a_planted_return(signal):
    panel = dataclasses.replace(signal, rates=signal.rates.copy())
    states = toy_states(5, .3)
    panel.rates[G.E], panel.rates[G.P] = states[..., 0], states[..., 1]
    panel.rates[G.U] = 100 * (1 - panel.rates[G.E] / panel.rates[G.P])
    forecast = np.repeat(panel.rates[..., None], 4, -1)  # no change forecast: its slopes are zero
    got = G.usual_recent(panel, forecast, G.constant_error(79, 23), draws=200)["1"]
    assert got["observed"]["distance"]["unemployment"]["slope"] < 0
    assert got["forecast"]["distance"]["unemployment"]["slope"] == 0 and not got["forecaster tells them apart"]
    assert got["survey error alone, slope on the distance"]["unemployment"] < 0


def test_stored_forecasts_are_written_once_and_scored_later(signal, tmp_path):
    cities, last = list(signal.cities), len(signal.quarters) - 1
    row = {"quarter": signal.label(last), **{name: (signal.rates[i, last] + 1).tolist() for i, name in enumerate(G.RATES)}}
    record = {"cities": cities, "horizons": [row, {**row, "quarter": "2030Q1"}]}
    digest = G.stamp(record, tmp_path)
    assert digest == hashlib.sha256((tmp_path / "present.json").read_bytes()).hexdigest()
    assert (tmp_path / "present.sha256").read_text() == f"{digest}  present.json\n"
    with pytest.raises(SystemExit):
        G.stamp(record, tmp_path)
    got = G.first_figure_error(record, signal)
    assert list(got) == [signal.label(last)] and np.allclose(list(got[signal.label(last)].values()), 1)
