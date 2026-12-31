"""E5 on invented cities and on the toy panel: graph, estimator, interval, forecast-based estimate and contrast of signs."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from City_Margins import effects as X
from City_Margins.margins import margins

TOY = next(p / "datasets" / "so3-toy-panel-v04" for p in Path(__file__).resolve().parents if (p / "datasets").is_dir() and (p / "datasets" / "so3-toy-panel-v04").is_dir())
DRAWS = 999


def cities(rng, n=23):
    control = rng.normal(size=n)
    exposure = control + rng.normal(size=n)
    dose = 2 * exposure + .2 * rng.normal(size=n)
    return exposure, dose, control[:, None]


def test_paths_and_controls_of_a_small_graph():
    edges = [("u", "e", "s"), ("u", "y", "s"), ("e", "d", "s"), ("d", "y", "s"), ("e", "c", "s"), ("y", "c", "s")]
    got = X.controls(edges, "e", "d", ("y",), observed={"u", "c"})
    assert got["paths"] == [("e", "c", "y"), ("e", "u", "y")]
    assert got["controls"] == ("u",) and got["open"] == []
    hidden = X.controls(edges, "e", "d", ("y",), observed={"c"})
    assert hidden["controls"] == () and hidden["open"] == [("e", "u", "y")]


def test_controls_of_the_closed_graph_differ_from_the_protocol():
    """The printed arrows of r09 close payroll with manufacturing alone, and leave the ties with Venezuela unmeasured."""
    pay, mig = X.program_controls("payroll"), X.program_controls("migration")
    assert pay["controls"] == ("manufacturing",) and pay["open"] == []
    assert mig["controls"] == () and mig["open"] == [("ven_2013", "ties", "employment")]
    assert X.PROTOCOL["payroll"] == ("ven_2013", "manufacturing", "usual") and X.PROTOCOL["migration"] == ("payroll_2010", "mining", "usual")


def test_doubtful_edges_are_the_assumed_ones_and_each_is_removed_or_reversed():
    names = [name for name, _ in X.variants()]
    assert "without ties -> ven_2013" in names and "reversed manufacturing -> payroll_2010" in names
    assert not any("payroll_2012 -> formal" in n for n in names)  # a supported edge


def test_planted_effect_is_recovered_and_the_margins_add_up(rng):
    exposure, dose, Z = cities(rng)
    y = np.stack([.5 * dose + Z[:, 0], -.2 * dose], 1) + .05 * rng.normal(size=(23, 2))
    got = X.effect(np.column_stack([y, y.sum(1)]), dose, exposure, Z, draws=DRAWS)
    assert np.allclose(got["slope"], [.5, -.2, .3], atol=.05)
    assert got["slope"][0] + got["slope"][1] == pytest.approx(got["slope"][2])
    for value, truth in zip(got["interval"], (.5, -.2, .3)):
        assert value["low"] <= truth <= value["high"] and not value["low"] <= 0 <= value["high"]


def test_zero_effect_has_an_interval_that_holds_zero(rng):
    exposure, dose, Z = cities(rng)
    got = X.effect((Z[:, 0] + rng.normal(size=23))[:, None], dose, exposure, Z, draws=DRAWS)
    assert got["interval"][0]["low"] <= 0 <= got["interval"][0]["high"]


def test_interval_holds_the_values_that_are_not_rejected(rng):
    exposure, dose, Z = cities(rng)
    y = (.4 * dose + rng.normal(size=23))[:, None]
    got = X.effect(y, dose, exposure, Z, draws=DRAWS)["interval"][0]
    test = X.Reassignment(exposure, Z, DRAWS)
    r, b = test.residual(y[:, 0]), test.residual(dose)
    assert test.p(r - (got["low"] + .02) * b) > .05 >= test.p(r - (got["low"] - .02) * b)


def test_known_effects_are_covered(rng):
    exposure, dose, Z = cities(rng)
    got = X.recover(dose, exposure, Z, sd=1., truths=(0., 2.), samples=200, draws=DRAWS)
    assert all(.9 <= got[k] <= .99 for k in (0., 2.))


def test_toy_panel_with_a_planted_effect(rng):
    from so3_baselines.panel import read
    panel = read(TOY / "none.csv")
    exposure, dose, Z = cities(rng)
    e, p = panel.rates[1], panel.rates[2]
    after = (panel.quarters // 4) == 2015
    e[after] -= .8 * dose  # points of the employment rate: unemployment rises
    panel.rates[0] = 100 * (1 - e / p)
    y = X.change(panel, 2012, 2015)
    e0, p0 = X.annual(panel, 2012)
    assert np.allclose(y[:, 0] + y[:, 1], (100 * (1 - X.annual(panel, 2015)[0] / X.annual(panel, 2015)[1])) - 100 * (1 - e0 / p0))
    got = X.effect(y, dose, exposure, Z, draws=DRAWS)
    assert got["slope"][0] > .8 and got["interval"][0]["low"] > 0


def test_forecast_estimate_reads_the_gap_to_the_forecast(rng):
    from so3_baselines.panel import read
    panel = read(TOY / "none.csv")
    exposure, dose, Z = cities(rng)
    t = [panel.label(i) for i in range(len(panel.quarters))].index("2012Q4")
    forecasts = np.full((3, len(panel.quarters), 23, 4), np.nan)
    forecasts[:, t] = np.moveaxis(panel.rates[:, t + 1:t + 5], 1, -1)
    forecasts[1, t] += .5 * dose[:, None]  # employment the city did not reach
    got = X.second(forecasts, panel, dose, exposure, Z, "2012Q4", draws=DRAWS)
    assert list(got) == ["h=1", "h=2", "h=3", "h=4", "year"]
    m = margins(forecasts[1, t, :, 0], panel.rates[2, t + 1], panel.rates[1, t + 1], panel.rates[2, t + 1])[0]
    assert got["h=1"]["slope"][0] == pytest.approx(X.effect(m[:, None], dose, exposure, Z, draws=99)["slope"][0])
    assert got["year"]["slope"][0] > .4 and got["year"]["interval"][0]["low"] > 0


def test_contrast_of_signs(rng):
    series = ("permits_growth", "activity_growth", "department_growth", "policy_rate", "graduates_university", "income_tax_growth")
    delta = {k: rng.choice((-1., 1.), 200) for k in series}
    sign = {k: np.array([X.sigma(k, q) or 1 for q in ("employment", "participation")]) for k in series}
    parts = {k: delta[k][:, None] * sign[k] for k in series}
    confirmed = {k: np.ones((200, 2), bool) for k in series}
    null = {k: np.array([.1, .1]) for k in series}
    cards = {("permits_growth", "employment"): "demand"}
    got = X.contrast(parts, confirmed, delta, null, reports=cards, draws=DRAWS)
    assert got["A"] == 1 and got["p"] < .2
    row = got["cards"]["permits_growth, employment"]
    assert row["expected"] == -1 and row["share"] == 1 and row["cause"] == "demand" and row["reading"] == "agrees"
    assert got["without an arrow"] == ["graduates_university, employment", "income_tax_growth, employment", "income_tax_growth, participation",
                                       "permits_growth, participation", "policy_rate, participation"]
    assert got["causally supported"] == "empty comparison"
    weak = X.contrast(parts, confirmed, delta, {k: np.array([2., 2.]) for k in series}, draws=99)
    assert weak["A"] is None and weak["cards"]["policy_rate, employment"]["reading"] == "no reading"
    moved = {"permits_growth": {"moved": 1, "employment": (-.5, -.9, -.1)}}
    assert X.contrast(parts, confirmed, delta, null, effects=moved, draws=99)["causally supported"] == {"permits_growth, employment": True}


def test_outcomes_after_2012_stay_closed_without_the_flag():
    from so3_baselines.panel import read
    panel = read(TOY / "none.csv")
    with pytest.raises(SystemExit, match="after 2012"):
        X.closed(panel, False)
    assert X.closed(panel, True) is panel


def test_real_estimate_asks_which_controls_while_the_lists_differ():
    with pytest.raises(SystemExit, match="--controls"):
        X.chosen("payroll", None)
    assert X.chosen("payroll", "protocol") == X.PROTOCOL["payroll"] and X.chosen("payroll", "program") == ("manufacturing",)


def test_report_of_a_shock_on_the_toy_panel(rng):
    """Every row of the report, with the toy cities under the names of the real ones."""
    from so3_baselines.panel import read
    toy = read(TOY / "none.csv")
    panel = replace(toy, cities=tuple(X.DEPARTMENT), regions=toy.regions)
    values = {k: rng.normal(size=23) for k in ("manufacturing", "mining", "usual", "usual before 2009", "trend payroll", "trend migration", "other")}
    values["payroll_2010"], values["ven_2013"] = rng.normal(size=(2, 23))
    values["payroll_2012"] = values["payroll_2010"] + .2 * rng.normal(size=23)
    values["ven_2019"] = values["ven_2013"] + .2 * rng.normal(size=23)
    got = X.assembled(panel, panel, values, "migration", X.PROTOCOL["migration"], ("other",), draws=199)
    assert list(got["samples"])[:2] == ["22 cities", "23 cities"] and got["samples"]["23 cities"]["warning"]
    assert set(got["missing arrows"]) == {"trend migration", "other"} and len(got["without one city"]) == 22
    assert got["by year"]["2019"]["main window"] and not got["by year"]["2020"]["main window"]
    assert set(got["synthetic thirds"]) == set(got["omitted cause"]) == set(X.MARGINS)


def test_only_leaves_the_other_shock_without_an_estimate(monkeypatch, tmp_path):
    """A shock that failed its checks is never estimated: the report has no row for it."""
    import json

    from so3_baselines.panel import read
    panel, asked = read(TOY / "none.csv"), []
    monkeypatch.setattr(X, "read", lambda path: panel)
    monkeypatch.setattr(X, "city_values", lambda *a: {})
    monkeypatch.setattr(X, "placebo", lambda *a: {})
    monkeypatch.setattr(X, "assembled", lambda panel, pre, values, shock, *a: asked.append(shock) or {})
    base = ["estimate", "--panel", "x.csv", "--open-outcomes", "--controls", "protocol", "--out"]
    X.main([*base, str(tmp_path / "one.json"), "--only", "payroll"])
    assert asked == ["payroll"] and "migration" not in json.loads((tmp_path / "one.json").read_text())
    X.main([*base, str(tmp_path / "both.json")])
    assert asked[1:] == ["payroll", "migration"]
