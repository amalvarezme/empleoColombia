"""The two runs of protocol v07 beside the main ones: the sensitivity to the graduates of SENA and the reasons with the network of PSANH."""
import dataclasses

import numpy as np
import pytest
import torch
from City_Margins import forecaster as F
from City_Margins import reasons as R
from City_Margins_Benchmark import runs
from so3_baselines import studies as S
from so3_baselines import study_nets as N
from test_invariants import explained
from test_partition import spoiled

ORIGIN, LAST = 51, 51


@pytest.fixture(scope="module")
def nets(signal):
    """The network of PSANH for both rates, with two starts and few epochs."""
    kept, N.EPOCHS = N.EPOCHS, 8
    try:
        return {k: N.At(N.Network(signal, LAST, k, "PSANH network", (1701, 1711)), signal, ORIGIN) for k in (F.U, F.P)}
    finally:
        N.EPOCHS = kept


@pytest.fixture
def with_sena(signal):
    late = np.where(signal.quarters[:, None] < 2013 * 4, np.nan, 1 + np.arange(23.) + .1 * np.arange(len(signal.quarters))[:, None])[None]
    return dataclasses.replace(signal, inputs=np.concatenate([signal.inputs, late]), input_names=(*signal.input_names, "graduates_sena"))


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    monkeypatch.setattr(N, "EPOCHS", 3)


def test_left_out_outcomes_are_those_of_the_reference_version(signal):
    o = np.arange(7, 27)
    for left in ((), (15, 19)):
        assert np.array_equal(S.changes(signal, o, F.U, 27, left), F.targets(signal, o, F.U, 27, left), equal_nan=True)


@pytest.mark.parametrize("device", (None, "cpu"))
def test_left_out_outcomes_do_not_reach_the_network(signal, short, device):
    """Only an outcome that is out of the training may change without changing the network."""
    rates = signal.rates.copy()
    s = S.samples(signal, [27], F.U)
    fit = lambda p, left=(): N.Network(p, 27, F.U, "PSANH network", (1701,), device, left)(s)
    seen = []
    real = N.setup
    N.setup = lambda *a, **k: seen.append(a[2]) or real(*a, **k)
    try:
        a, b = fit(signal), fit(dataclasses.replace(signal, rates=rates), (15, 19))
    finally:
        N.setup = real
    assert not np.allclose(a, b)
    full = seen[-1].reshape(-1, 23, 4)
    assert np.isnan(full[[15 - 7, 19 - 7]]).all() and np.isnan(full[14 - 7, :, 1]).all() and np.isfinite(full[14 - 7, :, 0]).all()


@pytest.mark.parametrize("late", (False, True))
def test_function_with_gradient_is_the_network(signal, with_sena, nets, short, late):
    panel = with_sena if late else signal
    models = {F.U: N.At(N.Network(panel, LAST, F.U, "PSANH network", (1701, 1711)), panel, 24)} if late else nets
    origin = 24 if late else ORIGIN
    for k, m in models.items():
        c = F.cases(panel, [origin])
        want = m.network(S.samples(panel, [origin], k))
        assert np.allclose(m(c), want, atol=1e-5)
        assert np.allclose(m.tensor(torch.as_tensor(c.history), torch.as_tensor(c.inputs), c).detach().numpy(), want, atol=1e-5)
        assert np.allclose(m(c, [2])[:, 0], want[:, 2], atol=1e-5)


def test_one_network_of_several(signal, nets):
    c, m = F.cases(signal, [ORIGIN]), nets[F.U]
    assert np.allclose((m.only([0])(c) + m.only([1])(c)) / 2, m(c), atol=1e-6)


def test_parts_of_the_network_add_up_and_need_both_signs(signal, nets):
    c, back, owner = explained(signal, None)
    out = R.explain_network(nets, c, back, owner)
    assert np.abs(out["base"] + out["phi"].sum(1) - out["value"]).max() < 1e-8
    assert np.abs(out["value"].sum(1) - nets[F.U](c)[:, 0]).max() < 1e-6
    assert np.abs(out["psi"].sum(1) - out["phi"].sum(1)).max() < .02
    assert np.array_equal(out["confirmed"], (np.sign(out["phi"]) == np.sign(out["psi"])) & (out["phi"] != 0))


def test_reasons_of_the_network_ignore_the_quarter_and_what_follows(signal, short):
    a, b = (runs.network_reasons_of(p, 58, 2) for p in (signal, spoiled(signal, slice(59, None))))
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "seconds")
    assert a["phi"].shape == (3, 23, R.J, 2) and a["change"].shape == (2, 23) and np.isfinite(a["phi"]).all()


def test_sensitivity_run_holds_both_methods(with_sena, signal, short):
    p = runs.until(with_sena, "2014Q2")
    got, _ = runs.sena(p, 2013, 1, 1)
    assert got["changes"].shape[:3] == (2, 1, 3) and got["network"].shape[:2] == (1, 3)
    at = slice(23, 29)
    assert np.isfinite(got["changes"][:, :, [F.U, F.P], at, :, :]).all() and np.isfinite(got["network"][:, [F.U, F.P], at]).all()
    with pytest.raises(SystemExit, match="graduates_sena"):
        runs.sena(signal, 2013, 1, 1)


def test_reasons_with_the_series_say_how_many_past_origins_have_it(with_sena, monkeypatch):
    p, asked = runs.until(with_sena, "2016Q4"), []

    def quick(panel, first_year, *a):
        asked.append(first_year)
        return {f"{o} phi": None for o in range(first_year * 4 - 1 - int(panel.quarters[0]), len(panel.quarters) - 1)}, {}

    monkeypatch.setattr(runs, "reasons", quick)
    got, _ = runs.sena_reasons(p, 2013, 1, 1)
    known = {p.label(int(k.split()[0]) + 1): int(v) for k, v in got.items() if k.endswith("past origins with the series")}
    assert asked == [2016] and known == {"2016Q1": 2, "2016Q2": 3, "2016Q3": 3, "2016Q4": 3}
