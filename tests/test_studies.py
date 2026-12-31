"""Methods of the two earlier studies on the cities: equal to the code of the first study on the same input, and blind to the future."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from City_Margins import forecaster as F
from City_Margins_Benchmark.runs import until
from conftest import TOY
from so3_baselines import studies as S
from so3_baselines import study_nets as N
from so3_baselines.panel import HORIZONS, RATES, read, refits

HERE = Path(__file__).resolve().parent
LAST, RATE = 47, 0  # quarters up to 2018Q4, unemployment
LOCAL = ("persistence", "local linear", "SARIMA", "pooled ridge", "gradient boosting")
NETS = (*N.KINDS, "TSMixer")


def bare():
    """The synthetic panel without outside inputs, which the first study reads in another form."""
    p = read(TOY.with_name("so3-toy-panel") / "signal.csv")
    return dataclasses.replace(p, inputs=p.inputs[:0], input_names=())


def origins(p):
    return list(range(LAST, LAST + 4))


@pytest.fixture(scope="module")
def study():
    return np.load(HERE / "reference" / "studies.npz")


@pytest.fixture(scope="module")
def data():
    p = bare()
    o, s, y = S.parts(p, LAST, RATE)[0]
    return p, s, y, S.samples(p, origins(p), RATE)


def test_ridge_boosting_and_local_linear_equal_the_first_study(study, data):
    p, s, y, new = data
    assert np.allclose(S.Ridge(s, y, .1, 23)(new), study["ridge"], atol=1e-6)
    assert np.allclose(S.LocalLinear(p, LAST, RATE)(new), study["local"], atol=1e-8)
    assert np.allclose(S.city_scale(s, y, 23), study["scale"], atol=1e-10)
    assert np.allclose(S.Boosting(p, LAST, RATE)(new), study["boosting"], atol=1e-8)


def test_sarima_equals_the_first_study(study, data):
    p = data[0]
    assert np.allclose(S.sarima(p, origins(p))[RATE].reshape(-1, 4), study["sarima"], atol=1e-8)


def test_season_levels_equal_the_first_study(study, data):
    _, s, y, _ = data
    table = S.flat(s, S.Units(s), 23)
    region, city = N.season_levels(s, y[:, 0] - table @ S.ridge(table, y, .1, 23)[:, 0], 23, 5)
    assert np.allclose(region, study["season region"], atol=1e-6) and np.allclose(city, study["season city"][1:], atol=1e-6)


def weights(study, prefix, names):
    """Weights of a network of the study with our names, and those of its constant channels: masks and mark of presence."""
    state = {ours: torch.as_tensor(study[f"{prefix} {theirs}"]) for ours, theirs in names.items()}
    conv = state["core.conv.weight"]
    state["core.conv.weight"] = conv[:, :5]
    return state, conv[:, 5:]


CORE = {f"core.{a}": b for a, b in [("conv.weight", "conv.weight"), ("conv.bias", "conv.bias"), *((f"{g}.{w}_l0", f"{g}.{w}_l0") for g in ("gru", "skip") for w in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))]}


def with_constant(net, extra):
    """The same network, with the constant channels of the study added to its convolution."""
    old = net.core.conv
    new = torch.nn.Conv1d(5 + extra.shape[1], N.HIDDEN, 3, padding=1)
    new.weight.data, new.bias.data = torch.cat([old.weight.data, extra], 1), old.bias.data
    net.core.conv = new
    return net


def test_networks_equal_those_of_the_first_study(study, data):
    _, s, y, new = data
    x = N.tensors(new, S.Units(s), 23)
    x["z"] = torch.cat([x["z"], torch.ones(*x["z"].shape[:2], study["lstnet conv.weight"].shape[1] - 5)], 2)
    state, extra = weights(study, "lstnet", CORE | {f"head.{k}": f"head.{k}" for k in ("weight", "bias")} | {f"highway.{k}": f"ar.{k}" for k in ("weight", "bias")})
    net = N.LSTNet(5, 0)
    net.load_state_dict(state)
    with torch.no_grad():
        assert np.allclose(with_constant(net, extra).eval()(x).numpy(), study["lstnet"], atol=1e-5)
    table = S.flat(s, S.Units(s), 23)
    start = S.ridge(table, y, .1, 23)
    for linear in ("ridge", "highway"):
        names = {a: f"lst.{b}" for a, b in CORE.items()} | {"city.weight": "country.weight", "region.weight": "group.weight", "head.weight": "head.weight", "head.bias": "head.bias", "of_region": "G", "of_city": "D"}
        if linear == "highway":
            names |= {f"highway.{k}": f"ar.{k}" for k in ("weight", "bias")}
        state, extra = weights(study, f"psanh {linear}", names)
        state["city.weight"], state["of_city"] = state["city.weight"][1:], state["of_city"][1:]  # the study keeps an empty first row
        net = N.PSANHNet(5, 0, start, (np.zeros((5, 4)), np.zeros((23, 4))), linear)
        net.load_state_dict(state, strict=linear == "highway")
        with torch.no_grad():
            assert np.allclose(with_constant(net, extra).eval()(x).numpy(), study[f"psanh {linear}"], atol=2e-4), linear


def spoiled(panel, quarters):
    r = panel.rates.copy()
    r[:, quarters] += np.array([7., -4., 1.])[:, None, None]
    return dataclasses.replace(panel, rates=r)


BLOCK = [55, 56, 57, 58]  # 2020Q4 to 2021Q3, with pandemic quarters in the training


@pytest.mark.parametrize("name", LOCAL)
def test_local_and_pooled_methods_ignore_what_comes_after_each_origin(signal, name):
    short = until(signal, "2021Q4")  # one refit
    a, b = (S.forecast(p, name, 2021, 8) for p in (short, spoiled(short, slice(57, None))))
    fitted = [RATES.index(k) for k in S.FITTED]
    assert not np.isnan(a[fitted, 55:59]).any() and np.isnan(a[RATES.index("employment")]).all()
    assert np.array_equal(a[fitted, 55:57], b[fitted, 55:57]) and not np.allclose(a[fitted, 57], b[fitted, 57])
    assert not np.allclose(S.forecast(spoiled(short, slice(52, 56)), name, 2021, 8)[fitted, 55], a[fitted, 55])


@pytest.mark.parametrize("kind", NETS)
def test_networks_ignore_what_comes_after_each_origin(signal, monkeypatch, kind):
    monkeypatch.setattr(N, "EPOCHS", 6)
    monkeypatch.setattr(F, "EPOCHS", 6)
    for rate in (F.U, F.P):
        whole = N.change(signal, BLOCK[0], BLOCK, rate, kind, (1701,))
        for i, o in enumerate(BLOCK):
            assert np.array_equal(N.change(spoiled(signal, slice(o + 1, None)), BLOCK[0], BLOCK, rate, kind, (1701,))[:i + 1], whole[:i + 1])
        assert not np.allclose(N.change(spoiled(signal, slice(50, 52)), BLOCK[0], BLOCK, rate, kind, (1701,)), whole)


@pytest.mark.parametrize("kind", N.KINDS)
def test_choice_of_epochs_and_penalty_is_cut_by_origin(signal, monkeypatch, kind):
    """The inner training ends where validation starts, and validation has no outcome after the refit."""
    seen, train = [], N.train

    def spy(kind, seed, s, y, weight, penalty, n, regions, epochs, valid=None, own=None):
        seen.append((s, y, weight, penalty, valid, own))
        return train(kind, seed, s, y, weight, penalty, n, regions, 2, valid, own)

    monkeypatch.setattr(N, "train", spy)
    last = BLOCK[0]
    for p in (signal, spoiled(signal, slice(last - 3, None)), spoiled(signal, slice(last + 1, None))):
        N.Network(p, last, F.U, kind, (1701,))
    a, b, c = (s for s in seen if s[4] is not None)
    assert np.array_equal(a[0].x, b[0].x) and np.array_equal(a[1], b[1], equal_nan=True) and np.array_equal(a[2], b[2])
    assert np.array_equal((~np.isnan(a[4][1])).reshape(4, 23, 4)[:, 0].sum(1), [4, 3, 2, 1])
    assert np.array_equal(a[4][1], c[4][1], equal_nan=True) and a[3] == c[3]


def test_every_refit_has_no_target_after_its_first_origin(signal):
    for last, block in refits(signal, 2013):
        (o, _, y), (oi, _, yi), (ov, _, yv) = S.parts(signal, last, 0)
        for k, v, end in ((o, y, last), (oi, yi, last - 4), (ov, yv, last)):
            t = (k[:, None] + np.array(HORIZONS))[~np.isnan(v.reshape(len(k), 23, 4)[:, 0])]
            assert t.max() == end <= min(block)
        assert (oi + 1).max() == last - 4 == ov.min()
