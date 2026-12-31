"""TabICLv2 and Chronos-2 with the cut of every other method. The models themselves run only where their packages are."""
import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
from conftest import TOY  # noqa: I001
from City_Margins import forecaster as F
from City_Margins_Benchmark import pretrained as M
from so3_baselines.panel import refits

HUB = os.environ.get("SO3_WEIGHTS")
BLOCK = [55, 56, 57, 58]


def spoiled(panel, origin):
    """The panel with every rate and input after the origin changed."""
    r, x = panel.rates.copy(), panel.inputs.copy()
    r[:, origin + 1:] += np.array([7., -4., 1.])[:, None, None]
    x[:, origin + 1:] += 5
    return dataclasses.replace(panel, rates=r, inputs=x)


class Mean:
    """Stands for a model: it depends on every training row and on the row that it reads."""

    def __init__(self, x, y):
        self.base = np.nan_to_num(x).sum() * 1e-6 + y.sum()

    def predict(self, x):
        return self.base + np.nan_to_num(x).sum(1)


class Fake(M.Table):
    def model(self, x, y, _):
        assert np.isfinite(y).all()
        return Mean(x, y)


def test_table_ignores_what_comes_after_each_origin(signal):
    last = BLOCK[0]
    assert (last, BLOCK) in [(s, list(o)) for s, o in refits(signal, 2013)]
    for i, o in enumerate(BLOCK):
        a, b = (M.table(p, last, BLOCK, F.U, None, Fake)[i] for p in (signal, spoiled(signal, o)))
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(M.table(signal, last, BLOCK, F.U, None, Fake), M.table(spoiled(signal, last - 1), last, BLOCK, F.U, None, Fake))


def test_series_ends_at_the_origin_and_leaves_out_what_has_not_started(signal):
    t = M.task(signal, 9, F.P, 0)
    assert t["target"].tolist() == signal.rates[F.P, :10, 0].astype("float32").tolist()
    assert all(len(v) == 10 and np.isfinite(v).any() for v in t["past_covariates"].values())
    assert {"rate 0", "rate 1"} <= set(t["past_covariates"]) and "rate 2" not in t["past_covariates"]
    late = dataclasses.replace(signal, inputs=signal.inputs.copy())
    late.inputs[0, :12, 0] = np.nan
    assert signal.input_names[0] in t["past_covariates"] and signal.input_names[0] not in M.task(late, 9, F.P, 0)["past_covariates"]


def test_series_gives_changes_and_groups_by_names(signal):
    late = dataclasses.replace(signal, inputs=signal.inputs.copy())
    late.inputs[0, :, 0] = np.nan
    calls = []

    def pipe(tasks):
        calls.append(len({tuple(t["past_covariates"]) for t in tasks}))
        return np.array([t["target"][-1] + np.arange(1, F.H + 1) for t in tasks])

    out = M.series(late, BLOCK, F.U, pipe)
    np.testing.assert_allclose(out, np.broadcast_to(np.arange(1, F.H + 1), out.shape), atol=1e-5)
    assert calls == [1, 1]


@pytest.mark.skipif(not HUB, reason="needs SO3_WEIGHTS and the environment of both models")
@pytest.mark.parametrize("name", list(M.NAMES))
def test_stored_model_ignores_the_future_and_reads_missing_inputs(signal, name):
    path, few = str(Path(HUB) / M.WEIGHTS[name]), [20, 21, 22, 23]
    p = dataclasses.replace(signal, inputs=signal.inputs.copy())
    p.inputs[0, :12, 0] = np.nan
    f = (lambda q: M.table(q, 20, few, F.U, path)) if name == "tabicl" else (lambda q, pipe=M.chronos(path, 4): M.series(q, few, F.U, pipe))
    a, b = f(p), f(spoiled(p, 21))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-5)
    assert np.abs(a[2:] - b[2:]).max() > 1e-3


def test_the_score_reads_both_and_keeps_chronos_without_a_rank(signal, tmp_path, monkeypatch):
    """A stored file of each model enters the errors, the comparison without the added series and, for Chronos-2, the quarters after its weights."""
    import json
    import sys

    from City_Margins_Benchmark import runs, score

    n = len(signal.quarters)
    zero = np.full((1, 1, 3, n, len(signal.cities), F.H), np.nan)
    zero[:, :, [F.U, F.P], 23:] = 0.
    shape = (2, 1, 3, n, len(signal.cities), F.H)
    np.savez(tmp_path / "forecasts.npz", changes=np.where(np.isfinite(zero[:, :, :1]), 0., np.nan) * np.ones(shape), by_city=np.full(shape, np.nan))
    names = ("persistence", "SARIMA", "local linear", "pooled ridge")
    np.savez(tmp_path / "methods.npz", names=np.array(names), changes=np.concatenate([zero] * len(names)))
    for k, v in M.NAMES.items():
        np.savez(tmp_path / f"{k}.npz", names=np.array([v]), changes=zero, fewer=zero)
    np.savez(tmp_path / "tabpfn-ts.npz", names=np.array(["TabPFN-TS"]), changes=zero)
    monkeypatch.setattr(score.statistical, "forecast", lambda p, *a, **k: score.coherent(p, zero[0, 0]))
    monkeypatch.setattr(score.linear_panel, "forecast", lambda p, *a, **k: score.coherent(p, zero[0, 0]))
    monkeypatch.setattr(sys, "argv", ["score", str(TOY / "signal.csv"), str(tmp_path)])
    score.main()
    r = json.loads((tmp_path / "scores.json").read_text())["main"]
    assert set(M.NAMES.values()) <= set(r["E1"]["errors"]) and set(M.NAMES.values()) == set(r["E1, without the added series"])
    assert r["E1, after the weights of Chronos-2"]["quarters"] == 4
    ranked = {k for k, v in r["E1"]["errors"].items() if "mean rank by year" in v}
    assert "TabPFN-TS" in r["E1"]["errors"] and "TabICLv2" in ranked and not {"Chronos-2", "TabPFN-TS"} & ranked
