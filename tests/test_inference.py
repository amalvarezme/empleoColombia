"""The test of the protocol, against enumeration and against cases with a known answer."""
from itertools import product

import numpy as np
import pytest
from City_Margins_Benchmark import inference as T


@pytest.mark.parametrize("side,sign", [("greater", 1), ("less", -1)])
def test_p_value_equals_the_4096_exchanges(rng, side, sign):
    signs = np.array(list(product((1, -1), repeat=12)))
    for _ in range(20):
        d, limit = rng.normal(size=12), rng.normal() / 3
        x = sign * (d - limit)
        assert np.isclose(T.p_value(d, limit, side), (signs @ x >= x.sum() - 1e-9).mean())


@pytest.mark.parametrize("side,sign", [("greater", 1), ("less", -1)])
def test_bound_is_where_the_test_stops_rejecting(rng, side, sign):
    for _ in range(20):
        d = rng.normal(size=12)
        b = T.bound(d, side)
        assert T.p_value(d, b - sign * 1e-6, side) <= .05 < T.p_value(d, b + sign * 1e-6, side)


def test_error_rate_without_effect(rng):
    """With 12 symmetric years the test rejects a true limit in about 5% of the samples."""
    rate = np.mean([T.p_value(rng.normal(size=12)) <= .05 for _ in range(2000)])
    assert .035 < rate < .065


def test_two_years_cannot_reject():
    assert T.bound(np.array([1., 2.])) == -np.inf and T.p_value(np.array([1., 2.])) == .25


def test_years_weigh_the_same():
    """Cities of a quarter are averaged first, then the quarters of a year, so a year with one quarter weighs as one with four."""
    v = np.array([[1., 3.], [np.nan, 4.], [np.nan, np.nan], [2., 2.], [10., 20.]])
    assert np.allclose(T.yearly(v, 2013 * 4 + np.arange(5)), [(2 + 4 + 2) / 3, 15])
    assert np.allclose(T.yearly(v, 2013 * 4 + np.arange(5), [1, 0, 1, 1, 0]), [2])
    assert T.pairs(np.array([1., 3., 5.])).tolist() == [2, 5]


def test_holm():
    assert np.allclose(T.holm([.01, .04, .03]), [.03, .06, .06])


def test_interval_has_both_bounds_and_covers_the_mean():
    d = np.random.default_rng(3).normal(.2, 1, 12)
    out = T.interval(d)
    assert out["low"] < out["mean"] < out["high"] and out["low"] == T.bound(d, level=.025)
    assert (out["p"] <= .05) == (out["low"] > 0 or out["high"] < 0)
