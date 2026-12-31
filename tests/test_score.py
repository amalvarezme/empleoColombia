"""Scores of the harness on forecasts whose result is known."""
import numpy as np
from City_Margins import forecaster as F
from City_Margins import reasons as R
from City_Margins_Benchmark import runs, score
from so3_baselines.panel import scored


def outcome(panel):
    """The changes that happened, as if both members had forecast them [member, repetition, rate, origin, city, horizon]."""
    out = np.full((2, 1, *panel.rates.shape, F.H), np.nan)
    for j in range(F.H):
        out[..., 23:-1 - j, :, j] = panel.rates[:, 24 + j:] - panel.rates[:, 23:-1 - j]
    return out


def test_perfect_forecast_has_no_error_and_every_margin(signal):
    f, mask = score.versions(signal, outcome(signal)), scored(signal)
    assert all(np.nanmax(np.abs(score.absolute_errors(signal, v)[..., mask, :, 0])) < 1e-4 for v in f.values())
    out = score.names(signal, f["reference"], mask)
    assert out["share"]["forecaster"] == 1 and all(v["p"] == 1 / 4096 for v in out["tests"].values())


def test_only_employment_differs_between_reference_and_free(signal):
    """E1: the two versions of H1 share unemployment and participation."""
    c = outcome(signal)
    c[:, :, F.E] += .5
    f = score.versions(signal, c)
    assert np.array_equal(f["reference"][[F.U, F.P]], f["free"][[F.U, F.P]], equal_nan=True)
    d = f["free"][F.E] - f["reference"][F.E]
    assert np.allclose(d[~np.isnan(d)], .5, atol=1e-4)


def test_stored_reasons_agree_with_a_direct_calculation(signal, monkeypatch):
    """E3: training, cases and past origins of one quarter, with two repetitions."""
    monkeypatch.setattr(F, "EPOCHS", 3)
    a = runs.reasons_of(signal, 30, 2)  # origin 2014Q3
    assert a["phi"].shape == (3, 23, R.J, 2) and a["attention"].shape[:2] == (2, 23)
    past = R.past_origins(signal, 30)
    trees = {k: F.fit(signal, 27, k, (), left_out=past, members=("trees",))["trees"] for k in (F.U, F.P)}  # last quarter of 2013
    assert np.allclose(a["change"][:, 0], [trees[k](F.cases(signal, [30]))[:, 0] for k in (F.U, F.P)])
    assert np.allclose(a["value"][0].sum(1), a["change"][0].mean(0))
    assert np.abs(a["base"] + a["phi"].sum(2) - a["value"]).max() < 1e-8
    assert a["set_values"].shape == (23, len(past), len(R.SETS), 2)
    assert np.allclose(R.parts_of(a["set_values"].astype(float).mean(1)), a["phi"][0], atol=1e-5)
    c = F.cases(signal, past)
    change = np.array([trees[k](c)[:, 0] for k in (F.U, F.P)])
    base = R.forecast_margins(c.history, *change).reshape(3, 23, 2).mean(0)
    whole = R.forecast_margins(F.cases(signal, [30]).history, *a["change"][:, 0])
    # The context is that of the case, so the sum of the parts is close to, and not equal to, the plain difference of the trees.
    assert np.corrcoef(a["phi_members"][0, 0].sum(1).ravel(), (whole - base).ravel())[0, 1] > .8


def test_until_drops_later_quarters(signal):
    p = runs.until(signal, "2012Q4")
    assert p.label(len(p.quarters) - 1) == "2012Q4" and p.rates.shape[1] == p.inputs.shape[1] == p.flags.shape[1] == 24


def test_perfect_forecast_names_every_margin_four_quarters_ahead(signal):
    f, mask = score.versions(signal, outcome(signal)), scored(signal)
    out = score.names(signal, f["reference"], mask, horizon=4)
    assert out["share"]["forecaster"] == 1 and "same quarter, last year" not in out["share"]


def test_every_condition_and_every_described_method_is_compared(signal):
    """E1: eight conditions, the other methods with an interval and a rank, and the means with SARIMA."""
    change = outcome(signal)[0]
    wrong = np.stack([change + k for k in range(len(runs.METHODS))])
    f = score.versions(signal, outcome(signal)) | score.others(signal, runs.METHODS, wrong)
    a, s = runs.METHODS.index("PSANH network"), runs.METHODS.index("SARIMA")
    for horizon in (1, 4, score.PATH):
        out = score.accuracy(signal, f, scored(signal), horizon)
        assert out["conditions without forecasts"] == ["seasonal naive", "AutoARIMA", "AutoETS", "linear panel"]
        assert abs(out["errors"]["PSANH"]["unemployment"] - (a + s) / 2) < 1e-6
        d = out["difference of each method with PTAH"]
        assert abs(d["TSMixer"]["low"] - runs.METHODS.index("TSMixer")) < 1e-3 and "SARIMA" not in d and "free" not in d
        assert out["errors"]["reference"]["mean rank by year"] < out["errors"]["TSMixer"]["mean rank by year"]


def test_methods_and_kinds_of_source_are_stored(signal, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 2)
    monkeypatch.setattr(runs.N, "EPOCHS", 2)
    p = runs.until(signal, "2013Q2")
    got, _ = runs.methods(p, 2013, 1, 8)
    assert np.isfinite(got["changes"][:, :, [F.U, F.P], 23:25]).all() and np.isnan(got["changes"][:, :, F.E]).all()
    assert len(set(got["changes"][:, 0, F.U, 23, 0, 0].round(9))) == len(runs.METHODS)
    kinds, _ = runs.sources(p, 2013, 1, 8)
    assert np.isfinite(kinds["changes"][:, :, :, [F.U, F.P], 23:25]).all() and not np.allclose(*kinds["changes"][:2, 0, 0, F.U, 23])
    assert runs.only(p, ("permits_",)).input_names == ("permits_growth",)
    before = runs.only(p, runs.SOURCES["inputs of version 03"]).input_names
    assert set(p.input_names) - set(before) == {"department_growth", "relative_inflation", "expected_growth", "informality", "relative_minimum_wage"}
    fewer, _ = runs.fewer(p, 2013, 1, 8)
    i = [runs.METHODS.index(k) for k in runs.OUTSIDE]
    assert fewer["names"].tolist() == list(runs.OUTSIDE) and not {"persistence", "SARIMA", "local linear"} & set(runs.OUTSIDE)
    assert np.isfinite(fewer["changes"][:, :, F.U, 23:25]).all() and not any(np.allclose(a, b) for a, b in zip(fewer["changes"][:, 0, F.U, 23], got["changes"][i, 0, F.U, 23]))


def test_errors_by_city_in_points_and_persons(signal):
    c = outcome(signal)
    c[:, :, F.U, :, 3] += 2.
    out, mask = score.by_city(signal, score.versions(signal, c), scored(signal)), scored(signal)
    assert abs(out["C04"]["reference"]["points"] - 2) < 1e-3 and out["C05"]["reference"]["points"] < 1e-3
    assert abs(out["C04"]["reference"]["persons, thousands"] - .02 * signal.labor_force[mask, 3].mean()) < .01


def test_verdict_of_h1_decides_how_the_others_are_read():
    """Protocol v04: supported, inconclusive (the others are conditional) and not supported (the others have no verdict)."""
    one = lambda bound, other, p: {"tests": {"employment against free": {"bound": bound, "other bound": other, "p": p, "limit": .03}}, "p": p}
    others = {"E2": {"p": .01}, "E3": {"p": .2}}
    good = score.verdicts({"E1": one(.01, -.01, .001), **others})
    assert good["H1"] == "supported" and good["reading of H2, H3 and H5"] == "as written" and good["Holm"] == {"H1": .003, "H2": .02, "H5": .2}
    open_ = score.verdicts({"E1": one(.05, .01, .3), **others})
    assert open_["H1"] == "inconclusive" and open_["reading of H2, H3 and H5"] == "conditional on accepting the cost"
    bad = score.verdicts({"E1": one(.09, .04, 1.), **others})
    assert bad["H1"] == "not supported" and bad["reading of H2, H3 and H5"] == "described, without a verdict" and list(bad["Holm"]) == ["H1"]
    before = score.verdicts({"E1": one(.029, -.01, .03), **others})
    assert before["H1"] == "partially supported" and before["reading of H2, H3 and H5"] == "as written"


def test_h5_needs_both_comparisons(signal):
    """The probability of H5 is the larger of the two that carry its verdict."""
    assert score.VERDICT_H5 == ("undivided", "one reason, opposite sign") and set(score.VERDICT_H5) < set(score.RIVALS)


def test_a_method_that_misses_a_year_has_no_rank_and_is_named(signal):
    """E1: the local linear model has no forecast until a city has twelve origins. A rank by year needs every year."""
    change = outcome(signal)[0]
    wrong = np.stack([change + k for k in range(len(runs.METHODS))])
    whole = score.accuracy(signal, score.versions(signal, outcome(signal)) | score.others(signal, runs.METHODS, wrong), scored(signal))
    late = wrong.copy()
    late[runs.METHODS.index("local linear"), ..., 23:27, :, :] = np.nan  # origins that serve 2013
    out = score.accuracy(signal, score.versions(signal, outcome(signal)) | score.others(signal, runs.METHODS, late), scored(signal))
    assert "mean rank by year" not in out["errors"]["local linear"] and "mean rank by year" in out["errors"]["TSMixer"]
    assert out["conditions with fewer years"] == ["local linear"] and whole["conditions with fewer years"] == []
    assert out["tests"]["unemployment against local linear"]["years"] == whole["tests"]["unemployment against local linear"]["years"] - 1
