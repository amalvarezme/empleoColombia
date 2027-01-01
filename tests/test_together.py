"""Networks trained in one computation against the same networks trained one by one.

Without dropout both follow the same steps, so they have to agree. With dropout the masks are drawn in another order and only the design is the same."""
import numpy as np
import pytest
import torch
from City_Margins import forecaster as F
from City_Margins_Benchmark import runs
from so3_baselines import study_nets as N
from torch import nn

STARTS = (1701, 1711)


@pytest.fixture
def plain(monkeypatch):
    """Few epochs, no dropout and double precision: in single precision the rounding of the first steps grows with the epochs."""
    single = torch.get_default_dtype()
    monkeypatch.setattr(torch, "float32", torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", torch.Tensor.double)
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(F, "EPOCHS", 9)
    monkeypatch.setattr(N, "EPOCHS", 9)
    for owner, name in ((F, "Net"), (N, "Mixer"), (N, "LSTNet"), (N, "PSANHNet")):
        kind = getattr(owner, name)

        def start(self, *a, _start=kind.__init__, **k):
            _start(self, *a, **k)
            for m in self.modules():
                if isinstance(m, nn.Dropout):
                    m.p = 0.
                elif isinstance(m, nn.MultiheadAttention):
                    m.dropout = 0.
        monkeypatch.setattr(kind, "__init__", start)
    yield
    torch.set_default_dtype(single)


@pytest.mark.parametrize("build, signs", (("transformer", True), ("transformer", False), ("TSMixer", False)))
def test_same_forecasts_and_epochs_as_one_by_one(signal, plain, build, signs):
    build = {"transformer": F.Net, "TSMixer": N.Mixer}[build]
    for last in (27, 60):  # with missing inputs, and with the weights of the pandemic
        one, many = (F.fit(signal, last, F.U, STARTS, members=("attention",), build=build, device=d, signs=signs)["attention"] for d in (None, "cpu"))
        c = F.cases(signal, [last])
        assert many.epochs == one.epochs
        assert np.allclose(many(c), one(c), atol=1e-8) and np.abs(one(c)).max() > .1
        assert np.allclose(np.array(many.curves), np.array(one.curves), atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("kind", N.KINDS)
def test_same_networks_of_the_first_study(signal, plain, kind):
    one, many = (N.Network(signal, 40, F.U, kind, STARTS, device=d) for d in (None, "cpu"))
    s = N.S.samples(signal, [40], F.U)
    assert many.epochs == one.epochs
    assert np.allclose(many(s), one(s), atol=1e-8) and np.abs(one(s)).max() > .1


def test_cities_fitted_together_are_the_cities_fitted_alone(signal, plain):
    panels = [runs.one_city(signal, c) for c in (0, 5)]
    many = F.fit_alone(panels, 40, F.P, STARTS, "cpu")
    for p, got in zip(panels, many):
        want = F.fit(p, 40, F.P, STARTS, members=("attention",))["attention"]
        assert got.epochs == want.epochs
        assert np.allclose(got(F.cases(p, [40])), want(F.cases(p, [40])), atol=1e-8)


def test_dropout_differs_between_networks_and_repeats_with_the_seed(signal, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 6)
    c = F.cases(signal, [27])
    a, b = (F.fit(signal, 27, F.U, STARTS, members=("attention",), device="cpu")["attention"] for _ in range(2))
    assert np.array_equal(a(c), b(c))
    assert not np.allclose(a.only([0])(c), a.only([1])(c), atol=1e-3)


def test_runs_have_the_same_shape_and_the_same_trees(signal, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    monkeypatch.setattr(N, "EPOCHS", 3)
    p = runs.until(signal, "2013Q4")
    one, many = (runs.forecasts(p, 2013, 2, 1, 1, device=d)[0] for d in (None, "cpu"))
    for k in ("changes", "by_city"):
        assert np.array_equal(np.isnan(one[k]), np.isnan(many[k]))
        assert np.array_equal(one[k][0], many[k][0], equal_nan=True)  # trees
    assert set(one["curves"]) == set(many["curves"])
    assert not np.array_equal(many["changes"][1, 0], many["changes"][1, 1], equal_nan=True)  # the two repetitions
    one, many = (runs.methods(p, 2013, 2, 1, ("persistence", "gradient boosting", *runs.NETWORKS), device=d)[0]["changes"] for d in (None, "cpu"))
    assert np.array_equal(np.isnan(one), np.isnan(many))
    assert np.array_equal(one[:2], many[:2], equal_nan=True)


def test_kinds_of_source_leave_out_the_rate_that_no_score_reads(signal, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    got = runs.sources(runs.until(signal, "2013Q4"), 2013, 1, 1)[0]["changes"]
    assert np.isnan(got[:, :, :, F.E]).all()
    assert all(np.isfinite(got[:, :, :, k]).any() for k in (F.U, F.P))
