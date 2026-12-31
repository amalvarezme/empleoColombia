"""Checks of the explanation in protocol v05, on functions whose answer is known by hand."""
from itertools import combinations

import numpy as np
import pytest
from City_Margins import checks as C
from City_Margins import reasons as R
from City_Margins_Benchmark import score


def additive(effects):
    """Values [case, past origin, set, margin] of a sum of effects [case, past origin, block, margin]."""
    return np.einsum("sj,nrjq->nrsq", R.SETS.astype(float), effects)


def test_deletion_ratio_of_an_additive_function(rng):
    e = rng.normal(size=(6, 3, R.J, 2))
    size = np.abs(e.mean(1))
    for first in (0, R.SURVEY):
        top, other = C.deletion(additive(e), 1, first)
        s = np.sort(size[:, first:], 1)
        assert np.allclose(top, s[:, -1]) and np.allclose(other, s[:, :-1].mean(1))
    top, other = C.deletion(additive(e), 2)
    for n in range(6):
        for q in range(2):
            order = np.argsort(-size[n, :, q])
            every = {p: abs(e[n].mean(0)[list(p), q].sum()) for p in combinations(range(R.J), 2)}
            lead = every.pop(tuple(sorted(order[:2])))
            assert top[n, q] == pytest.approx(lead) and other[n, q] == pytest.approx(np.mean(list(every.values())))


def test_deletion_takes_each_margin_with_its_own_leader():
    e = np.zeros((1, 1, R.J, 2))
    e[0, 0, 3, 0], e[0, 0, 6, 1] = 2., 5.
    top, other = C.deletion(additive(e))
    assert np.allclose(top, [[2, 5]]) and np.allclose(other, 0)


def test_same_origins_keep_every_leader(rng):
    e = np.repeat(rng.normal(size=(5, 1, R.J, 2)), 3, 1)
    assert C.same_leader(additive(e)).all()
    e = np.zeros((1, 3, R.J, 2))
    e[0, :, 3], e[0, 2, 4] = 1., 2.  # the third origin alone has another leader; the labor history never leads
    e[0, :, 0] = 9.
    assert C.same_leader(additive(e))[0, :, 0].tolist() == [True, True, False]


def test_cosine_of_equal_and_opposite_repetitions(rng):
    a = rng.normal(size=(4, R.J, 2))
    assert np.allclose(C.cosine(np.stack([a, 3 * a])), 1)
    assert np.allclose(C.cosine(np.stack([a, a, -a])), -1 / 3)


def test_checks_read_what_the_reasons_store(signal):
    """Reasons without the values of the sets, as stored before, give no checks; with them, the parts are the stored ones."""
    rng, n = np.random.default_rng(0), len(signal.cities)
    v = additive(rng.normal(size=(n, 3, R.J, 2)))
    phi = R.parts_of(v.mean(1))
    stored = {"30 phi": np.stack([phi, phi, phi])}
    mask = np.arange(len(signal.quarters)) == 31
    assert score.checks(signal, stored, mask) == {}
    out = score.checks(signal, stored | {"30 set_values": v.astype("float32")}, mask)
    assert out["cases"] == n and out["cosine between repetitions"]["employment"] == pytest.approx(1)
    assert out["deletion ratio, every block, 1"]["participation"] > 1
