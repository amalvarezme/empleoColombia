"""Parts of the series inside each group (Owen), of the pieces of each history and of the quarters of its last year."""
from itertools import permutations, product

import numpy as np
import pytest
from City_Margins import nested as N
from City_Margins import reasons as R
from City_Margins_Benchmark import runs
from conftest import TOY

ORIGIN = 51


@pytest.fixture(scope="module")
def case(signal):
    past, n = R.past_origins(signal, ORIGIN), len(signal.cities)
    from City_Margins import forecaster as F
    c = F.cases(signal, [ORIGIN])[:3]
    back = F.cases(signal, past)[(np.arange(n)[:3, None] + n * np.arange(len(past))).ravel()]
    return c, back, R.owners(signal.input_names)


@pytest.fixture(scope="module")
def exact(fitted, case):
    return N.explain(fitted, *case)


@pytest.fixture(scope="module")
def sampled(fitted, case):
    return N.explain(fitted, *case, exact=1, orders=4)


def grouped(a, group):
    return np.stack([a[:, group == j].sum(1) for j in range(R.J)], 1)


@pytest.mark.parametrize("how", ["exact", "sampled"])
def test_series_parts_add_up_to_the_group_part_in_each_margin(request, fitted, case, how):
    out, plain = request.getfixturevalue(how), R.explain(fitted, *case)
    group = N.groups(case[2])
    for name in ("mean", "trees", "attention"):
        assert np.abs(grouped(out["phi"][name], group) - plain["phi"][name]).max() < 1e-8
    single = [j for j in range(R.J) if (group == j).sum() == 1]
    for j in single:
        assert np.abs(out["phi"]["mean"][:, group == j][:, 0] - plain["phi"]["mean"][:, j]).max() < 1e-8


def test_series_parts_equal_the_mean_over_the_orders_that_keep_groups_together(rng):
    group = np.array([0, 1, 2, 3, 3, 3, 4, 5, 6])
    a = rng.normal(size=(2, 9, 9))
    every = np.array(list(product((False, True), repeat=9)))
    x = every.astype(float)
    table = np.tanh(np.stack([np.einsum("si,ij,sj->s", x, q, x) / 4 for q in a], -1))
    code = 1 << np.arange(9)[::-1]
    value = lambda masks: table[masks @ code][None]
    got = N.nested_values(value, group)[0][0]
    total, count = np.zeros((9, 2)), 0
    for unions in permutations(range(7)):
        for inside in permutations((3, 4, 5)):
            now = 0
            for j in (k for g in unions for k in (inside if g == 3 else [np.flatnonzero(group == g)[0]])):
                total[j] += table[now + code[j]] - table[now]
                now += code[j]
            count += 1
    assert np.abs(got - total / count).max() < 1e-10


def test_date_parts_add_up_to_the_part_they_divide(exact):
    for name in ("mean", "trees", "attention"):
        pieces, dated = exact["pieces"][name], exact["dated"][name]
        assert np.abs(pieces.sum(2) - exact["phi"][name][:, :2]).max() < 1e-8
        assert np.abs(dated.sum(2) - pieces[:, :, 1]).max() < 1e-8


def test_window_built_from_all_the_pieces_of_a_case_is_the_case(case):
    c, back, _ = case
    far = c.history[np.repeat(np.arange(len(c)), 3), :, 0]
    near = back.history[:, :, 0]
    assert np.abs(N.compose(far, near, np.array([True, True, True])) - far).max() < 1e-10
    assert np.abs(N.compose(far, near, np.array([False, False, False])) - near).max() < 1e-10


def test_network_path_of_the_series_adds_up_to_that_of_the_group(fitted, case, exact):
    plain = R.explain(fitted, *case)
    assert np.abs(grouped(exact["psi"]["attention"], N.groups(case[2])) - plain["psi"]["attention"]).max() < 1e-8


def test_a_series_is_confirmed_only_with_four_equal_signs(exact):
    want = R.confirmed(exact["phi"]["trees"], exact["phi"]["attention"], exact["psi"]["trees"], exact["psi"]["attention"])
    assert np.array_equal(exact["confirmed"], want)


def test_a_series_the_case_lacks_has_part_zero(signal, fitted, case):
    c, back, owner = case
    k = signal.input_names.index("vat_growth")
    x = c.inputs.copy()
    x[:, k] = np.nan
    out = N.explain(fitted, c.with_inputs(c.history, x), back, owner, orders=2)
    for name in ("mean", "trees", "attention"):
        assert np.abs(out["phi"][name][:, 2 + k]).max() == 0
    assert np.abs(out["psi"]["attention"][:, 2 + k]).max() == 0
    assert np.abs(out["psi"]["trees"][:, 2 + k]).max() == 0


def test_command_stores_the_parts_and_compares_them_with_the_reasons(tmp_path, monkeypatch):
    from City_Margins import forecaster as F
    monkeypatch.setattr(F, "EPOCHS", 3)
    path = TOY / "signal.csv"
    runs.store("reasons", path, tmp_path, first_year=2019, last_quarter="2019Q2", repetitions=1, workers=1)
    record = runs.store("nested_reasons", path, tmp_path, first_year=2019, last_quarter="2019Q2", repetitions=1, workers=1,
                        origins="2019Q1", orders=2, reference=tmp_path / "reasons.npz")
    z = np.load(tmp_path / "nested_reasons.npz")
    origins = {k.split()[0] for k in z.files if k[0].isdigit()}
    assert origins == {str(2019 * 4 - int(runs.read(path).quarters[0]))}
    o = origins.pop()
    n, m = len(z["series"]), 23
    assert z[f"{o} phi"].shape[0] == 3 and z[f"{o} phi"].shape[2:] == (n, 2) and z[f"{o} dated"].shape[2:] == (2, 4, 2)
    assert record["settings"]["orders"] == 2 and record["difference from the stored reasons"]["phi, largest"] < 1e-6
    assert z[f"{o} phi"].shape[1] == m
