"""Level 2: one test for each claim of proposal r09 that the code relies on."""
import dataclasses
from itertools import permutations

import numpy as np
import pytest
import torch
from captum.attr import IntegratedGradients
from City_Margins import forecaster as F
from City_Margins import identity as I
from City_Margins import margins as M
from City_Margins import reasons as R
from City_Margins import scores as S
from so3_baselines.panel import PANDEMIC, own_means


def state(rng, n=500):
    p = rng.uniform(50, 75, n)
    return p * (1 - rng.uniform(4, 25, n) / 100), p


def test_identity_round_trip(rng):
    """Eq. (1): both forms are the same relation."""
    e, p = state(rng)
    assert np.allclose(I.employment(I.unemployment(e, p), p), e, atol=1e-10)
    assert abs(I.unemployment(54., 60.) - 10) < 1e-12


def test_margins_add_up(rng):
    """Eq. (5): the margins add up to the change of unemployment, and lost jobs raise it."""
    a, b = state(rng), state(rng)
    e, p = M.margins(*a, *b)
    assert np.abs(e + p - (I.unemployment(*b) - I.unemployment(*a))).max() < 1e-10
    e, p = M.margins(54., 60., 51., 60.)
    assert e > 0 and p == 0
    e, p = M.margins(54., 60., 54., 63.)
    assert e == 0 and p > 0
    assert M.dominant(np.array([2., 1.]), np.array([-1., -3.])).tolist() == [0, 1]


def test_margins_change_sign_with_order(rng):
    """Eq. (4) takes the mean of the two orders, so going back undoes each margin."""
    a, b = state(rng), state(rng)
    assert np.allclose(M.margins(*a, *b), -np.array(M.margins(*b, *a)), atol=1e-10)


# forecaster

def last_cases(panel):
    return F.cases(panel, [51])


def test_cases_hold_the_window_of_each_city(signal):
    c, i = F.cases(signal, [20, 30]), 23 + 4  # second origin, fifth city
    assert np.array_equal(c.history[i], signal.rates[[F.E, F.P]][:, 23:31, 4].T)
    assert np.array_equal(c.inputs[i], signal.inputs[:, 30, 4]) and c.city[i] == 4 and c.quarter[i] == 2
    assert np.allclose(F.states(c.history)[i, -1], signal.rates[:, 30, 4], atol=1e-4)


def test_forecast_employment_meets_identity(signal, fitted):
    """Eq. (3): the three forecast rates meet the identity."""
    c = last_cases(signal)
    d = [np.mean([m(c) for m in fitted[k].values()], 0) for k in (F.U, F.P)]
    u, e, p = F.rates(c, *d)
    assert np.abs(u - I.unemployment(e, p)).max() < 1e-10


def test_members_are_averaged_before_identity(signal, fitted):
    """Eq. (2): the mean of three coherent rates of each member would break the identity."""
    c = last_cases(signal)
    d = {m: [fitted[k][m](c) for k in (F.U, F.P)] for m in ("trees", "attention")}
    u, e, p = np.mean([F.rates(c, *v) for v in d.values()], 0)
    assert np.abs(u - I.unemployment(e, p)).max() > 1e-6
    joined = F.rates(c, *np.mean(list(d.values()), 0))
    assert np.allclose(joined[0], u) and np.allclose(joined[2], p) and np.abs(joined[0] - I.unemployment(joined[1], joined[2])).max() < 1e-10


def short(panel, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 6)
    return lambda q, **k: F.fit(q, 27, F.U, (1701,), **k)


def spoiled(panel, quarters):
    r = panel.rates.copy()
    r[:, quarters] += np.array([7., -4., 1.])[:, None, None]
    return dataclasses.replace(panel, rates=r)


@pytest.mark.parametrize("device", (None, "cpu"))
def test_no_forecast_uses_later_quarters(signal, monkeypatch, device):
    """The members of a refit are the same when every later quarter changes, and are not when an earlier one does."""
    fit, c = short(signal, monkeypatch), F.cases(signal, [27])
    a, b, z = (fit(q, device=device, signs=device is None) for q in (signal, spoiled(signal, slice(28, None)), spoiled(signal, slice(20, 22))))
    for m in a:
        assert np.array_equal(a[m](c), b[m](c)) and not np.allclose(a[m](c), z[m](c))


@pytest.mark.parametrize("device", (None, "cpu"))
def test_left_out_outcomes_do_not_reach_the_fit(signal, monkeypatch, device):
    """E3: the targets of the past origins, and every change that ends in their first outcome, are out of the training."""
    y = F.targets(signal, np.arange(7, 27), F.U, 27, (15, 19)).reshape(20, 23, 4)
    gone = {(o, h) for o, h in zip(*np.nonzero(np.isnan(y[:, 0])))}
    assert {(o + 7, h + 1) for o, h in gone if o + 7 + h + 1 <= 27} == {(r, h) for r in (15, 19) for h in range(1, 5)} | {(r + 1 - h, h) for r in (15, 19) for h in range(1, 5)}
    fit, c = short(signal, monkeypatch), F.cases(signal, [27])
    a, b = fit(signal, device=device, signs=device is None), fit(signal, left_out=(15, 19), device=device, signs=device is None)
    assert all(not np.allclose(a[m](c), b[m](c)) for m in a)


# reasons

def explained(panel, models, origin=51, cities=4):
    c = F.cases(panel, [origin])[np.arange(cities)]
    past = R.past_origins(panel, origin)
    back = F.cases(panel, past)[(np.arange(cities)[:, None] + 23 * np.arange(len(past))).ravel()]
    return c, back, R.owners(panel.input_names)


def test_forecast_margins_add_up(signal, fitted):
    """Eq. (6): F^e + F^p is the forecast change of unemployment."""
    c = last_cases(signal)
    d = [np.mean([m(c)[:, 0] for m in fitted[k].values()], 0) for k in (F.U, F.P)]
    assert np.abs(R.forecast_margins(c.history, *d).sum(1) - d[0]).max() < 1e-10


def test_parts_add_up_over_inputs_and_margins(signal, fitted):
    """Eq. (8), with the residual below 1e-8 that the protocol asks for."""
    c, back, owner = explained(signal, fitted)
    out = R.explain(fitted, c, back, owner)
    assert np.abs(out["base"] + out["phi"]["mean"].sum(1) - out["value"]).max() < 1e-8
    d = np.mean([m(c)[:, 0] for m in fitted[F.U].values()], 0)
    base = np.mean([m(back)[:, 0] for m in fitted[F.U].values()], 0)
    assert np.abs(out["value"].sum(1) - d).max() < 1e-8
    assert np.abs(out["phi"]["mean"].sum(-1) - (out["phi"]["trees"] + out["phi"]["attention"]).sum(-1) / 2).max() < 1e-8  # unemployment is linear in the members
    assert len(base) == 3 * len(c)


def test_shapley_equals_mean_over_orders(signal, rng):
    """Eq. (7) is the mean gain of a block over the 5,040 orders in which the seven can enter."""
    c, back, owner = explained(signal, None, cities=1)
    a = rng.normal(size=(2, R.J))

    def f(x):
        s = np.column_stack([x.history.mean(1), *(x.inputs[:, owner == j].mean(1) for j in range(2, R.J))])
        return {"f": np.tanh(s @ a.T / 50) + (s[:, 2] * s[:, 5])[:, None]}

    got, total = R.shapley(f, c, back, owner)["f"][0][0], np.zeros((R.J, 2))
    v = {tuple(s): f(R.mix(c[np.zeros(3, int)], back, np.tile(s, (3, 1)), owner))["f"].mean(0) for s in R.SETS}
    for order in permutations(range(R.J)):
        s = [False] * R.J
        for j in order:
            low = v[tuple(s)]
            s[j] = True
            total[j] += v[tuple(s)] - low
    assert np.allclose(got, total / 5040, atol=1e-10)


def test_path_parts_add_up(signal, fitted):
    """Eq. (9): the parts along the line add up to F(case) - F(past origins), within 0.02 points because both walk the line in steps."""
    c, back, owner = explained(signal, fitted)
    out = R.explain(fitted, c, back, owner)
    for m in ("trees", "attention"):
        assert np.abs(out["psi"][m].sum(1) - out["phi"][m].sum(1)).max() < .02


def test_path_network_equals_captum(signal, fitted):
    """The gradients along the line are those of captum, on F^e of the network."""
    c, back, owner = explained(signal, fitted, cities=1)
    net = lambda k: lambda h, x, q: fitted[k]["attention"].tensor(h, x, q)[:, 0]
    got = R.path_network(net(F.U), net(F.P), c, back, owner)[0, :, 0]
    total = np.zeros(R.J)
    for r in range(3):
        f = lambda h, x: R.forecast_margins(h, *(net(k)(h, x, c[np.zeros(len(h), int)]) for k in (F.U, F.P)))[:, 0]
        h, x = IntegratedGradients(f).attribute((torch.tensor(c.history), torch.tensor(c.inputs)), (torch.tensor(back.history[r:r + 1]), torch.tensor(back.inputs[r:r + 1])),
                                                n_steps=R.STEPS, method="riemann_middle")
        total += np.array([*h[0].sum(0).numpy(), *(x[0, owner == j].sum().item() for j in range(2, R.J))]) / 3
    assert np.allclose(got, total, atol=1e-5)


def test_reason_needs_four_equal_signs():
    """Eq. (10)."""
    a = np.array([1., -2., 1., 0.])
    assert R.confirmed(a, a, a, a).tolist() == [True, True, True, False]
    assert R.confirmed(a, a, a, -a).tolist() == [False] * 4


def test_past_origins_replace_the_pandemic(signal):
    """Protocol: same quarter of the three earlier years; one that falls or ends in 2020 or 2021 gives way to the next earlier year."""
    label = lambda t: [signal.label(k) for k in R.past_origins(signal, t)]
    assert label(23) == ["2011Q4", "2010Q4", "2009Q4"]
    assert signal.label(62) == "2022Q3" and label(62) == ["2019Q3", "2018Q3", "2017Q3"]
    assert signal.label(63) == "2022Q4" and label(63) == ["2018Q4", "2017Q4", "2016Q4"]  # 2019Q4 ends in 2020Q1
    assert all(len(R.past_origins(signal, t)) == 3 for t in range(23, 78))


# scores

def test_references_know_only_the_past(rng):
    x, q = rng.normal(size=(20, 2)), np.arange(20)
    y = x.copy()
    y[14:] = 99
    a, b = (S.references(v, q, 13) for v in (x, y))
    assert all(np.array_equal(a[k], b[k]) for k in S.REFERENCES)
    assert np.allclose(a["same quarter, last year"], x[10]) and np.allclose(a["seasonal mean"], x[[2, 6, 10]].mean(0))
    season = np.tile([1., 2., 3., 6.], 5)[:, None]  # a pure season is repeated by every reference that knows it
    assert all(np.allclose(S.references(season, q, 13)[k], 3.) for k in S.REFERENCES[1:])


def test_long_means_leave_the_pandemic_out(signal):
    """H2: values of 2020 and 2021 change the references of recent quarters only."""
    x, q = signal.rates[F.E], signal.quarters
    y = x.copy()
    y[np.isin(q, PANDEMIC)] += 9
    a, b = (S.references(v, q, 60) for v in (x, y))  # origin 2022Q1
    same = {k for k in S.REFERENCES if np.allclose(a[k], b[k])}
    assert same == set(S.REFERENCES[:2])


def test_graduates_are_divided_by_the_own_mean(signal):
    """Protocol: the mean of each city up to the end of the training, at least 0.1; the other inputs keep their level."""
    own = own_means(signal, 40)
    j = [k.startswith("graduates_") for k in signal.input_names]
    assert sum(j) == 3 and np.allclose(own[:, j], signal.inputs[j, :41].mean(1).T.clip(.1)) and (own[:, ~np.array(j)] == 1).all()
    x = signal.inputs.copy()
    x[:, 41:] += 5
    assert np.array_equal(own_means(dataclasses.replace(signal, inputs=x), 40), own)
    x[j] = 0.
    assert np.allclose(own_means(dataclasses.replace(signal, inputs=x), 40)[:, j], .1)


def test_size_of_a_city_in_graduates_does_not_change_a_forecast(signal):
    """A city with ten times the graduates in every quarter gives the same trees."""
    x = signal.inputs.copy()
    j = [k for k, name in enumerate(signal.input_names) if name.startswith("graduates_")]
    x[j, :, 3] *= 10
    a, b = (F.fit(p, 40, F.P, (), members=("trees",))["trees"](F.cases(p, [40])) for p in (signal, dataclasses.replace(signal, inputs=x)))
    assert (signal.inputs[j].mean(1)[:, 3] > .1).all() and np.allclose(a, b)


def test_perfect_forecast_names_every_margin(rng):
    """Eq. (11): the share is 1 for the outcome itself; changes below the limit do not count."""
    a, b = state(rng), state(rng)
    hit = S.named(*a, *b, *b)
    assert np.nanmin(hit) == 1
    assert np.isnan(S.named(54., 60., 54.01, 60., 54.01, 60.))


def test_divided_reason_beats_undivided_when_margins_differ():
    """Eq. (12): with one input behind each margin, only the divided reasons agree with both."""
    phi = np.zeros((1, R.J, 2))
    phi[0, 3], phi[0, 6] = (2., .1), (-.1, -1.)  # permits raise unemployment through employment, graduates lower it through participation
    moved, yes = np.array([[1., -1.]]), np.ones((1, R.J, 2), bool)
    out = S.agreement(phi, yes, yes[..., 0], moved, moved)
    assert out["lead"].tolist() == [[3, 6]] and out["lead whole"].tolist() == [3]
    assert out["divided"].tolist() == [[1., 1.]] and out["undivided"].tolist() == [[1., 0.]]
    yes[0, 6, 1] = False
    assert np.isnan(S.agreement(phi, yes, np.ones((1, R.J), bool), moved, moved)["divided"]).tolist() == [[False, True]]
    phi[0, :3] = 50.  # neither the labor history nor the local structure, both from the survey, may lead
    assert S.agreement(phi, yes, np.ones((1, R.J), bool), moved, moved)["lead"].tolist() == [[3, 6]]


def test_opposite_sign_needs_the_reason_of_employment(rng):
    """Eq. (12): the second comparison keeps the cases whose leading reason of employment is confirmed too."""
    phi, moved = np.zeros((1, R.J, 2)), np.array([[1., 1.]])
    phi[0, 3], phi[0, 6] = (2., .1), (.1, 1.)  # both margins rise, so one reason with its sign turned is right in one of them only
    yes, whole = np.ones((1, R.J, 2), bool), np.ones((1, R.J), bool)
    out = S.agreement(phi, yes, whole, moved, moved)
    assert out["divided"].tolist() == [[1., 1.]] and out["one reason, opposite sign"].tolist() == [[1., 0.]]
    yes[0, 3, 0] = False
    out = S.agreement(phi, yes, whole, moved, moved)
    assert np.isnan(out["divided"]).tolist() == [[True, False]] and np.isnan(out["one reason, opposite sign"]).all()
