"""Comparison methods of E1, on the synthetic panel and on cases with a known answer."""
import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest
from statsforecast.models import AutoARIMA, AutoETS

from City_Margins_Benchmark.runs import only
from so3_baselines import linear_panel, statistical
from so3_baselines import panel as P
from so3_baselines import reconcile as R

HERE = Path(__file__).resolve().parent
TOY = next(d for p in HERE.parents if (d := p / "datasets" / "so3-toy-panel-v04").is_dir())
FIRST = 2024  # short runs: 11 origins


@pytest.fixture(scope="module")
def toy():
    return P.read(TOY / "signal.csv")


def small(p, cities=2):
    return dataclasses.replace(p, cities=p.cities[:cities], rates=p.rates[:, :, :cities], flags=p.flags[:, :, :cities], inputs=p.inputs[:, :, :cities])


def cut(p, last):
    """The panel as it was known at quarter `last`, with later quarters replaced by nonsense."""
    r, x, f = p.rates.copy(), p.inputs.copy(), p.flags.copy()
    r[:, last + 1:], x[:, last + 1:], f[:, last + 1:] = 1e3, -1e3, 5.
    return dataclasses.replace(p, rates=r, inputs=x, flags=f)


# calendar

def test_scored_quarters_are_47_and_55(toy):
    assert P.scored(toy).sum() == 47 and P.scored(toy, True).sum() == 55
    assert toy.label(np.flatnonzero(P.scored(toy))[0]) == "2013Q1"


@pytest.mark.parametrize("every", ["year", "origin"])
def test_each_origin_is_forecast_once_and_after_its_refit(toy, every):
    plan = P.refits(toy, 2013, every)
    origins = [o for _, block in plan for o in block]
    assert origins == list(range(23, 78))
    assert all(last <= min(block) and max(block) - last < 4 for last, block in plan)
    assert every == "origin" or all(toy.label(last).endswith("Q4") for last, _ in plan)


def test_first_training_has_368_cases(toy):
    last = P.refits(toy, 2013)[0][0]
    assert len(linear_panel.design(toy, np.arange(P.WINDOW - 1, last), 1, P.own_means(toy, last))) == 368


def test_reader_refuses_empty_cells_and_broken_identity(tmp_path):
    rows = list(csv.reader(open(TOY / "signal.csv")))
    for column, value in (("permits_growth", ""), ("unemployment", "50")):
        bad = [r.copy() for r in rows]
        bad[2][rows[0].index(column)] = value  # the second quarter of a city: an input may only start late
        with open(tmp_path / "bad.csv", "w", newline="") as f:
            csv.writer(f).writerows(bad)
        with pytest.raises(ValueError, match="empty|identity"):
            P.read(tmp_path / "bad.csv")


# weight of the pandemic

def test_pandemic_weight_is_the_inverse_ratio_of_squared_errors():
    quarters = np.arange(2010 * 4, 2023 * 4)
    noise = np.where(np.arange(len(quarters)) % 8 < 4, 1., -1.)  # seasonal-naive error of 2 points everywhere
    y = np.where(np.isin(quarters, range(2020 * 4, 2021 * 4)), 3., 1.) * noise
    error = (y[4:] - y[:-4]) ** 2
    flag = np.isin(quarters[4:], P.PANDEMIC)
    assert P.pandemic_weight(y[:, None], quarters) == pytest.approx(error[~flag].mean() / error[flag].mean())
    assert P.pandemic_weight(noise[:, None], quarters) == 1.
    assert P.pandemic_weight(y[:30, None], quarters) == 1.  # nothing flagged yet


def test_pandemic_weight_is_low_in_the_toy_panel(toy):
    assert all(0 < P.pandemic_weight(r, toy.quarters) < .5 for r in toy.rates)


# no information after the origin

@pytest.mark.parametrize("name", list(statistical.MODELS))
def test_statistical_methods_do_not_see_the_future(toy, name):
    p, last = small(toy, 1), 70
    a = statistical.forecast(p, name, FIRST, workers=1)
    b = statistical.forecast(cut(p, last), name, FIRST, workers=1)
    np.testing.assert_allclose(a[:, 67:last + 1], b[:, 67:last + 1])
    assert np.isfinite(a[:, 67:78]).all() and np.isnan(a[:, :67]).all()


@pytest.mark.parametrize("inputs", ["all", "labor"])
def test_linear_panel_does_not_see_the_future(toy, inputs):
    last = 70
    a, b = (linear_panel.forecast(p, FIRST, inputs=inputs) for p in (toy, cut(toy, last)))
    np.testing.assert_allclose(a[:, 67:last + 1], b[:, 67:last + 1])
    assert np.isfinite(a[:, 67:78]).all() and np.isnan(a[:, :67]).all()


# known answers

def test_seasonal_naive_is_the_same_quarter_of_the_year_before(toy):
    p = small(toy)
    f = statistical.forecast(p, "seasonal naive", FIRST, workers=1)
    for j, h in enumerate(P.HORIZONS):
        np.testing.assert_allclose(f[:, 67:78, :, j], p.rates[:, 67 + h - 4:78 + h - 4])


@pytest.mark.parametrize("name, model", [("AutoARIMA", AutoARIMA), ("AutoETS", AutoETS)])
def test_refit_origin_equals_the_library_alone(toy, name, model):
    p = small(toy, 1)
    f = statistical.forecast(p, name, 2026, every="origin", workers=1)
    expected = model(season_length=4).forecast(p.rates[0, :77, 0].copy(), h=4)["mean"]
    np.testing.assert_allclose(f[0, 76, 0], expected, rtol=1e-6)


@pytest.mark.parametrize("name", ["AutoARIMA", "AutoETS"])
def test_state_is_updated_between_refits(toy, name):
    """A jump after the refit has to reach the forecast of the next origin, with the coefficients of the refit."""
    p = small(toy, 1)
    jump = p.rates.copy()
    jump[:, 76] += 5
    a, b = (statistical.forecast(q, name, 2026, workers=1) for q in (p, dataclasses.replace(p, rates=jump)))
    np.testing.assert_allclose(a[:, 75], b[:, 75])
    assert (np.abs(a[:, 76, :, 0] - b[:, 76, :, 0]) > .5).all()


def test_linear_panel_recovers_a_linear_rule(toy):
    """Without noise, the change of each rate is a fixed function of the inputs, the quarter and the city.

    The rule uses the own means of the first refit, so it is exact for the origins of that refit only."""
    rng, p = np.random.default_rng(1701), small(toy, 6)
    r = p.rates.copy()
    effect, city, season = rng.normal(size=(3, len(p.input_names))) * .1, rng.normal(size=(3, 6)) * .1, rng.normal(size=(3, 4)) * .1
    last, origins = P.refits(p, FIRST)[0]
    x = p.inputs / P.own_means(p, last).T[:, None]
    z = np.nan_to_num((x - np.nanmean(x, (1, 2), keepdims=True)) / np.nanstd(x, (1, 2), keepdims=True))  # without a value, no effect
    for t in range(r.shape[1] - 1):
        r[:, t + 1] = r[:, t] + effect @ z[:, t] + city + season[:, [(p.quarters[t] + 1) % 4]]
    exact = dataclasses.replace(p, rates=r)
    f = linear_panel.forecast(exact, FIRST)
    assert P.absolute_errors(exact, f)[:, np.array(origins) + 1, :, 0].max() < 1e-4  # the inputs are stored with six decimals
    poor = linear_panel.forecast(exact, FIRST, inputs="labor")
    assert P.absolute_errors(exact, poor)[:, np.array(origins) + 1, :, 0].mean() > 1e-3


def test_permits_help_only_where_they_carry_a_signal(toy):
    """With permits and without inputs, one quarter ahead: a gain in `signal`, none in `none`."""
    gain = []
    for p in (toy, P.read(TOY / "none.csv")):
        q = only(p, ("permits_",))
        permits, labor = (P.absolute_errors(p, linear_panel.forecast(q, 2013, inputs=k))[1, P.scored(p), :, 0].mean() for k in ("all", "labor"))
        gain.append(labor - permits)
    assert gain[0] > .02 > gain[1]


# correction to the identity

def table(name):
    with open(HERE / "reference" / name, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("kind", ["ols", "wls", "shr"])
def test_correction_equals_the_published_package(kind):
    errors = np.array([[float(v) for v in r.values()] for r in table("nlcreco_errors.csv")])
    rows = [r for r in table("nlcreco.csv") if r["w"] == kind]
    base, expected = (np.array([[float(r[k]) for k in keys] for r in rows]) for keys in (("base_u", "base_e", "base_p"), ("u", "e", "p")))
    ours = R.reconcile(base, R.covariance(kind, errors))
    assert len(rows) == 60 and np.abs(base - expected).max() > .5
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-4)  # points; what is left is the tolerance of the solver in R


def test_correction_meets_the_identity_and_the_first_order_condition():
    rng = np.random.default_rng(1701)
    base = np.array([12., 55., 63.]) + rng.normal(size=(50, 3))
    w = R.covariance("shr", rng.normal(size=(40, 3)) @ np.array([[1, .5, 0], [0, 1, .4], [0, 0, 1.]]))
    for y, z in zip(base, R.reconcile(base, w)):
        assert abs(R.gap(z)) < 1e-7
        pull = np.linalg.solve(w, z - y)  # Eq. 4: parallel to the gradient of the constraint
        assert np.linalg.norm(np.cross(pull, R.gap_gradient(z))) < 1e-4 * np.linalg.norm(R.gap_gradient(z))


def test_coherent_forecasts_are_not_moved_and_empty_ones_stay_empty():
    y = np.array([[100 * (1 - 55 / 63), 55., 63.], [np.nan, 55., 63.]])
    z = R.reconcile(y)
    np.testing.assert_allclose(z[0], y[0], atol=1e-8)
    assert np.isnan(z[1]).all()


def test_correction_of_rates_that_almost_meet_the_identity(rng):
    """The solver ran out of iterations on this forecast of the synthetic panel, whose gap is 0.0004 points."""
    known = np.array([11.89328429, 54.81940653, 62.21907433])
    assert np.abs(R.reconcile(known) - known).max() < 1e-3
    for size in (1e-2, 1e-3, 1e-4, 1e-6):
        p, u = rng.uniform(52, 72, 400), rng.uniform(5, 25, 400)
        y = np.stack([u + size, p * (1 - u / 100), p], -1)
        z = R.reconcile(y)
        assert np.abs(z[:, 0] - 100 * (1 - z[:, 1] / z[:, 2])).max() < 1e-7 and np.abs(z - y).max() <= size
