"""Time-series cross-validation cut by the forecast origin.

The first study cut its folds by the year of the target, so at two to four quarters some models had seen targets dated after the
origin, and the choice of epochs had the same defect. Every quarter after an origin is spoiled here and nothing may change."""
import numpy as np
import pytest
from City_Margins import forecaster as F
from City_Margins import scores as S
from City_Margins_Benchmark import runs
from so3_baselines import linear_panel, statistical
from so3_baselines.panel import HORIZONS, WINDOW, refits
from test_invariants import spoiled

BLOCK = [55, 56, 57, 58]  # origins 2020Q4 to 2021Q3: the refit has pandemic quarters, so their weight is under test too


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 6)


def test_no_target_of_a_training_is_after_an_origin_it_serves(signal):
    """Every refit of 2013 to 2026, every horizon: 55 origins and no later target."""
    cells = 0
    for last, origins in refits(signal, 2013):
        past = np.arange(WINDOW - 1, len(signal.quarters) - 1)
        y = F.targets(signal, past, F.U, last).reshape(len(past), -1, F.H)
        for j, h in enumerate(HORIZONS):
            newest = (past + h)[~np.isnan(y[:, 0, j])].max()
            assert newest == last <= min(origins)
            cells += len(origins)
    assert cells == 55 * 4


@pytest.mark.parametrize("member", runs.MEMBERS)
def test_each_origin_of_a_block_ignores_what_comes_after_it(signal, quick, member):
    """Four horizons, through the function that makes the stored runs."""
    for rate in (F.U, F.P):
        whole = runs.refit(signal, BLOCK[0], BLOCK, rate, member, 0)[0]
        for i, o in enumerate(BLOCK):
            assert np.array_equal(runs.refit(spoiled(signal, slice(o + 1, None)), BLOCK[0], BLOCK[:i + 1], rate, member, 0)[0][i], whole[i])
        assert not np.allclose(runs.refit(spoiled(signal, slice(50, 52)), BLOCK[0], BLOCK, rate, member, 0)[0], whole)


def test_choice_of_epochs_is_cut_by_origin_too(signal, monkeypatch):
    """The inner training ends at the first validation origin, and validation ends at the last quarter of the refit."""
    seen, train = [], F.train

    def spy(rate, seed, c, y, w, n, regions, epochs, valid=None, build=F.Net, own=None, signs=None):
        seen.append((c, y, w, valid, own))
        return train(rate, seed, c, y, w, n, regions, 3, valid, build, own, signs)

    monkeypatch.setattr(F, "train", spy)
    last = BLOCK[0]
    for p in (signal, spoiled(signal, slice(last - 3, None)), spoiled(signal, slice(last + 1, None))):
        F.fit(p, last, F.U, (1701,), members=("attention",))
    inner = [s for s in seen if s[3] is not None]
    for a, b in zip((inner[0][0].history, *inner[0][1:3]), (inner[1][0].history, *inner[1][1:3])):
        assert np.array_equal(a, b, equal_nan=True)  # nothing after the first validation origin, last - 4, reaches the inner training
    v, y = inner[0][3]
    first = F.cases(signal, [last - 4, last - 3, last - 2, last - 1])
    assert np.array_equal(v.history, first.history)
    assert np.array_equal((~np.isnan(y)).reshape(4, 23, 4)[:, 0].sum(1), [4, 3, 2, 1])  # targets up to `last` only
    assert np.array_equal(y, inner[2][3][1], equal_nan=True)


def test_reasons_of_a_quarter_ignore_it_and_what_follows(signal, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    a, b = (runs.reasons_of(p, 58, 1) for p in (signal, spoiled(signal, slice(59, None))))
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "seconds")


def test_baselines_ignore_what_comes_after_each_origin(signal):
    methods = [lambda p: linear_panel.forecast(p, 2021)] + [lambda p, k=k: statistical.forecast(p, k, 2021, workers=8) for k in ("seasonal naive", "AutoETS")]
    late = spoiled(signal, slice(57, None))
    for f in methods:
        a, b = f(signal), f(late)
        assert np.array_equal(a[:, 55:57], b[:, 55:57]) and not np.allclose(a[:, 57], b[:, 57])
    for h in HORIZONS:
        x, y = (S.references(p.rates[F.E], signal.quarters, 56, h) for p in (signal, late))
        assert all(np.array_equal(x[k], y[k]) for k in x)
