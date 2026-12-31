"""A series that starts late, or the one that is known to end early, enters as missing. It is never filled in, and no other gap is accepted."""
import dataclasses

import numpy as np
import pytest
import torch
from City_Margins import forecaster as F
from City_Margins import reasons as R
from City_Margins_Benchmark import runs
from so3_baselines import linear_panel, studies
from so3_baselines import study_nets as N
from so3_baselines.panel import own_means, read
from conftest import TOY

ORIGIN = 23  # 2012Q4: its past origins reach 2009Q4, when ten cities have no yearly inflation


def column(panel, name):
    return panel.input_names.index(name)


def test_only_a_late_start_may_be_empty(signal, tmp_path):
    x = signal.inputs[column(signal, "relative_inflation")]
    assert np.isnan(x[:12, 13:]).all() and not np.isnan(x[12:]).any() and not np.isnan(x[:, :13]).any()
    lines = (TOY / "signal.csv").read_text().splitlines()
    head, row = lines[0].split(","), lines[40].split(",")
    for name in ("permits_growth", "employment"):  # a hole inside a series, and an empty rate
        bad = row.copy()
        bad[head.index(name)] = ""
        (tmp_path / "bad.csv").write_text("\n".join([*lines[:40], ",".join(bad), *lines[41:]]) + "\n")
        with pytest.raises(ValueError, match=name):
            read(tmp_path / "bad.csv")


def test_labor_force_is_read_apart_from_the_inputs(signal):
    assert "labor_force" not in signal.input_names and signal.labor_force.shape == signal.rates.shape[1:]


def test_every_method_reads_a_missing_value_as_such(signal, monkeypatch):
    """A finite forecast for a case with a missing input, and one that differs from that of a case with the usual value."""
    monkeypatch.setattr(F, "EPOCHS", 4)
    monkeypatch.setattr(N, "EPOCHS", 4)
    j, last = column(signal, "relative_inflation"), 27
    filled = signal.inputs.copy()
    usual = np.nanmean(filled[j, 7:last])
    filled[j, 7:12, 13:] = usual
    other = dataclasses.replace(signal, inputs=filled)
    boost = lambda p: studies.POOLED["gradient boosting"](p, last, F.U)(studies.samples(p, [last], F.U))
    ways = {"trees": lambda p: F.fit(p, last, F.U, (), members=("trees",))["trees"](F.cases(p, [last])), "boosting": boost,
            "attention": lambda p: F.fit(p, last, F.U, (1701,), members=("attention",))["attention"](F.cases(p, [last])),
            "ridge": lambda p: studies.pooled_ridge(p, last, F.U)(studies.samples(p, [last], F.U)), "TSMixer": lambda p: N.change(p, last, [last], F.U, "TSMixer", (1701,)),
            "LSTNet": lambda p: N.change(p, last, [last], F.U, "LSTNet", (1701,)), "PSANH network": lambda p: N.change(p, last, [last], F.U, "PSANH network", (1701,)),
            "linear panel": lambda p: linear_panel.forecast(p, 2014)[F.U, last]}
    for name, way in ways.items():
        a, b = way(signal), way(other)
        assert np.isfinite(a).all(), name
        if name not in ("trees", "boosting"):  # a tree may never cut there
            assert not np.allclose(a, b, atol=1e-9), name


def test_network_hides_a_missing_input(signal, monkeypatch):
    """The network sees a missing input as it sees one hidden in training, whatever is written in its place."""
    monkeypatch.setattr(F, "EPOCHS", 2)
    net = F.fit(signal, 27, F.U, (1701,), members=("attention",))["attention"]
    c, j = F.cases(signal, [27]), column(signal, "policy_rate")
    x = c.inputs.copy()
    x[:, j] = np.nan
    z = [torch.as_tensor(a, dtype=torch.float32) for a in net.scale(c.history, c.inputs, c.city)]
    shown = torch.ones(len(c), 3 + x.shape[1])
    shown[:, 3 + j] = 0
    with torch.no_grad():
        want = net.nets[0](*z, *F.context(c), shown=shown).double().numpy() * net.size[c.city][:, None]
    assert np.allclose(net(c.with_inputs(c.history, x)), want)


def test_own_means_ignore_other_empty_series(signal):
    assert np.isfinite(own_means(signal, 8)).all()


def test_reasons_with_a_missing_past(signal, fitted):
    """The parts still add up to the forecast change, and a series that the case itself lacks has no part."""
    past, owner = R.past_origins(signal, ORIGIN), R.owners(signal.input_names)
    c = F.cases(signal, [ORIGIN])[np.arange(12, 15)]
    back = F.cases(signal, past)[(np.arange(12, 15)[:, None] + 23 * np.arange(3)).ravel()]
    assert np.isnan(back.inputs).sum() == 2
    out = R.explain(fitted, c, back, owner)
    assert np.abs(out["base"] + out["phi"]["mean"].sum(1) - out["value"]).max() < 1e-8
    assert all(np.isfinite(v).all() for v in out["psi"].values())
    x, y, j = c.inputs.copy(), back.inputs.copy(), list(R.BLOCKS).index("taxes")
    x[:, owner == j] = y[:, owner == j] = np.nan
    out = R.explain(fitted, c.with_inputs(c.history, x), back.with_inputs(back.history, y), owner)
    assert np.abs(np.stack([*out["phi"].values(), *out["psi"].values()])[:, :, j]).max() == 0 and np.isfinite(out["phi"]["mean"]).all()


def ending(tmp_path, city="Quibdo", name="relative_inflation", start="2019Q1", until="2026Q3"):
    """The synthetic panel with one city renamed and one of its series empty from `start` to `until`."""
    rows = [r.split(",") for r in (TOY / "signal.csv").read_text().splitlines()]
    i = rows[0].index(name)
    for r in rows[1:]:
        if r[0] == "C17":
            r[0] = city
            r[i] = "" if start <= r[2] <= until else r[i]
    (tmp_path / "ends.csv").write_text("\n".join(",".join(r) for r in rows) + "\n")
    return tmp_path / "ends.csv"


def test_only_the_declared_series_may_end_early(tmp_path):
    """Prices of Quibdo are not published after 2018. The same gap elsewhere, at another date or with a value after it, is an error."""
    from so3_baselines.panel import ENDS
    assert ENDS == {("Quibdo", "relative_inflation"): 2019 * 4}
    p = read(ending(tmp_path))
    x = p.inputs[column(p, "relative_inflation"), :, p.cities.index("Quibdo")]
    assert np.isnan(x[48:]).all() and not np.isnan(x[12:48]).any()
    for bad in ({"city": "Tunja"}, {"name": "permits_growth"}, {"start": "2018Q4"}, {"until": "2026Q2"}, {"start": "2019Q2"}):
        with pytest.raises(ValueError, match=bad.get("name", "relative_inflation")):
            read(ending(tmp_path, **bad))


def test_every_method_forecasts_after_a_series_ends(tmp_path, monkeypatch):
    """The first year without the series: the training quarters still have it in that city."""
    monkeypatch.setattr(F, "EPOCHS", 2)
    monkeypatch.setattr(N, "EPOCHS", 2)
    p, last = read(ending(tmp_path)), 47
    ways = {"trees and attention": lambda: np.concatenate([m(F.cases(p, [48])) for m in F.fit(p, last, F.U, (1701,)).values()]),
            "ridge": lambda: studies.pooled_ridge(p, last, F.U)(studies.samples(p, [48], F.U)), "boosting": lambda: studies.POOLED["gradient boosting"](p, last, F.U)(studies.samples(p, [48], F.U)),
            "linear panel": lambda: linear_panel.forecast(p, 2019)[F.U, 48], **{k: lambda k=k: N.change(p, last, [48], F.U, k, (1701,)) for k in ("TSMixer", "LSTNet", "PSANH network")}}
    for name, way in ways.items():
        assert np.isfinite(way()).all(), name


def test_a_series_the_case_lacks_is_erased_from_its_past(signal, fitted):
    """Its end is not a reason: the parts are those of past origins without it, and still add up."""
    past, owner, j = R.past_origins(signal, 49), R.owners(signal.input_names), column(signal, "relative_inflation")
    c = F.cases(signal, [49])[np.arange(2)]
    back = F.cases(signal, past)[(np.arange(2)[:, None] + 23 * np.arange(3)).ravel()]
    x, y = c.inputs.copy(), back.inputs.copy()
    x[0, j] = y[:3, j] = np.nan
    c = c.with_inputs(c.history, x)
    out, want = (R.explain(fitted, c, b, owner) for b in (back, back.with_inputs(back.history, y)))
    for k in ("phi", "psi"):
        assert all(np.array_equal(out[k][m], want[k][m]) for m in out[k])
    assert np.isfinite(out["phi"]["mean"]).all() and np.abs(out["base"] + out["phi"]["mean"].sum(1) - out["value"]).max() < 1e-8


def test_series_of_the_training_service_have_a_block_and_are_not_of_version_03(signal):
    """Enrolment is in the reference version; graduates of SENA, from 2013, only in a sensitivity run."""
    names = ("sena_enrolled_growth", "graduates_sena")
    p = dataclasses.replace(signal, inputs=np.concatenate([signal.inputs, signal.inputs[:2]]), input_names=(*signal.input_names, *names))
    assert (R.owners(names) == list(R.BLOCKS).index("graduates")).all()
    kept = {k: set(runs.only(p, v).input_names) for k, v in runs.SOURCES.items()}
    assert not set(names) & kept["inputs of version 03"] and set(names) <= kept["labor histories and city records"]


def test_every_method_forecasts_with_a_series_that_starts_after_the_first_training(signal, monkeypatch):
    """Graduates of SENA are empty up to 2012Q4. The first fit cannot learn them, so it hides the values of 2013 instead of reading them."""
    monkeypatch.setattr(F, "EPOCHS", 2)
    monkeypatch.setattr(N, "EPOCHS", 2)
    late = np.where(signal.quarters[:, None] < 2013 * 4, np.nan, 1 + np.arange(23.))[None]
    p, q = (dataclasses.replace(signal, inputs=np.concatenate([signal.inputs, x]), input_names=(*signal.input_names, "graduates_sena")) for x in (late, np.full_like(late, np.nan)))
    assert np.isnan(own_means(p, 23)[:, -1]).all() and np.isfinite(own_means(p, 27)).all()

    def ways(p, last, t):
        return {"trees and attention": lambda: np.concatenate([m(F.cases(p, [t])) for m in F.fit(p, last, F.U, (1701,)).values()]),
                "ridge": lambda: studies.pooled_ridge(p, last, F.U)(studies.samples(p, [t], F.U)), "boosting": lambda: studies.POOLED["gradient boosting"](p, last, F.U)(studies.samples(p, [t], F.U)),
                "linear panel": lambda: linear_panel.forecast(p, 2013 if last == 23 else 2014)[F.U, t], **{k: lambda k=k: N.change(p, last, [t], F.U, k, (1701,)) for k in ("TSMixer", "LSTNet", "PSANH network")}}

    for name, way in ways(p, 23, 24).items():
        assert np.isfinite(way()).all(), name
        assert np.allclose(way(), ways(q, 23, 24)[name]()), name
    for name, way in ways(p, 27, 28).items():
        assert np.isfinite(way()).all(), name
