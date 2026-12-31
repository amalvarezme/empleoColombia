"""E8 on invented cities: identity, fixed effects, planted effects, interval and the order of the checks."""
import csv

import numpy as np
import pytest
from City_Margins import wage as W

N, M = 23, 15


@pytest.fixture
def made():
    rng = np.random.default_rng(3)
    bite = .5 + .08 * rng.normal(size=(N, 1)) + .01 * rng.normal(size=(N, M))
    return rng, bite, rng.uniform(3, 16, M)


def test_effects_of_the_margins_add_up(made):
    rng, B, g = made
    parts = rng.normal(size=(N, M, 2))
    got = W.read_all(np.dstack([parts, parts.sum(-1)]), B, g, 1., draws=99)
    assert got["unemployment"]["estimate"] == pytest.approx(got["employment margin"]["estimate"] + got["participation margin"]["estimate"])


def test_what_is_common_to_a_year_or_a_city_changes_nothing(made):
    rng, B, g = made
    y, d = rng.normal(size=(N, M)), W.Dealt(B, g, draws=99)
    moved = y + 50 * rng.normal(size=(N, 1)) + 50 * rng.normal(size=(1, M))
    a, b = W.read_one(d, y, 1.), W.read_one(d, moved, 1.)
    assert a["estimate"] == pytest.approx(b["estimate"]) and a["p"] == b["p"] and a["interval"] == pytest.approx(b["interval"], abs=1e-6)


def test_a_planted_effect_is_found_and_a_control_removes_what_it_carries(made):
    rng, B, g = made
    y, d = 2 * B * g + 1e-6 * rng.normal(size=(N, M)), W.Dealt(B, g, draws=199)
    got = W.read_one(d, y, 1.)
    assert got["estimate"] == pytest.approx(2, abs=1e-3) and not got["zero inside"] and got["p"] <= .02
    other = rng.normal(size=(N, M))
    assert W.Dealt(B, g, (other,), draws=9).slope(y + 7 * other) == pytest.approx(2, abs=1e-3)


def test_interval_holds_the_values_not_rejected(made):
    rng, B, g = made
    y, d = rng.normal(size=(N, M)), W.Dealt(B, g, draws=199)
    for kind in ("years", "cities"):
        p, (low, high) = d.test(kind, y), W.read_one(d, y, 1.)[kind]["interval"]
        assert p(low)[0] > .05 and p(high)[0] > .05 and p(low - .01)[0] <= .05 and p(high + .01)[0] <= .05


def test_the_reported_interval_is_the_wider_and_its_probability_the_larger(made):
    rng, B, g = made
    r = W.read_one(W.Dealt(B, g, draws=199), rng.normal(size=(N, M)), 1.)
    width = {k: r[k]["interval"][1] - r[k]["interval"][0] for k in ("years", "cities")}
    assert r["interval"] == r[max(width, key=width.get)]["interval"] and r["p"] == max(r["years"]["p"], r["cities"]["p"])


def test_a_shock_common_to_each_year_does_not_pass_for_many_events(made):
    """Cities that answer to the bite by a random amount every year: dealing whole years keeps the size of the test."""
    rng, B, g = made
    d, x = W.Dealt(B, g, draws=199), B - B.mean(0)
    p = [d.test("years", 40 * x * rng.normal(size=(1, M)) + rng.normal(size=(N, M)))(0.)[0] for _ in range(200)]
    assert np.mean(np.array(p) <= .05) < .1


def test_coverage_does_not_depend_on_the_size_planted(made):
    rng, B, g = made
    got = W.coverage(rng.normal(size=(N, M, 3)), B, g, 1., samples=20, draws=99)
    assert all(len(set(v.values())) == 1 and min(v.values()) > .7 for v in got.values())


def files(tmp_path, rng):
    wage = {y: 100. * 1.05 ** (y - 2007) * (1 + .02 * (y % 3)) for y in range(2007, 2027)}
    with open(tmp_path / "n.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "minimum_wage", "december_inflation", "activity_growth"])
        [w.writerow([y, wage[y], 3 + y % 4, 2 + y % 5]) for y in wage]
    with open(tmp_path / "p.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["city", "region", "quarter", "employment", "participation", "relative_minimum_wage"])
        for i in range(8):
            for y in range(2007, 2027):
                top = 150. * 1.05 ** (y - 1 - 2007) * (1 + .05 * i)
                for q in range(1, 5 if y < 2026 else 4):
                    p = 60 + rng.normal()
                    w.writerow([f"c{i}", "Caribbean" if i < 2 else "Central", f"{y}Q{q}", p * (.9 + .01 * rng.normal()), p, "" if y == 2007 else wage[y] / top])
    return ["--panel", str(tmp_path / "p.csv"), "--national", str(tmp_path / "n.csv")], wage


def test_bite_uses_the_wages_of_the_year_before_the_rise(tmp_path):
    where, wage = files(tmp_path, np.random.default_rng(1))
    d = W.Data(where[1], where[3])
    assert d.bites([2010])[0, 0] == pytest.approx(wage[2009] / (150 * 1.05 ** 2)) and d.rise(2010) == pytest.approx(100 * (wage[2010] / wage[2009] - 1))


def test_the_effect_is_not_read_before_the_checks(tmp_path, capsys):
    where, _ = files(tmp_path, np.random.default_rng(1))
    with pytest.raises(SystemExit, match="checks are read before"):
        W.main(["estimate", *where])
    W.main(["check", *where, "--draws", "99", "--samples", "3", "--out", str(tmp_path / "c.json")])
    W.main(["estimate", *where, "--draws", "99", "--checked", str(tmp_path / "c.json"), "--out", str(tmp_path / "e.json")])
    got = __import__("json").loads((tmp_path / "e.json").read_text())
    assert set(got["main"]) == set(W.OUTCOMES) and len(got["each year out"]) == 15 and all("named" in v for v in got["main"].values())


def test_a_bite_that_never_changes_still_gives_limits(made):
    """Dealing the years leaves doses proportional by city; the interval has to close all the same."""
    rng, B, g = made
    B = np.repeat(B[:, :1], M, 1)
    low, high = W.read_one(W.Dealt(B, g, draws=199), .1 * rng.normal(size=(N, M)), W.spread(B) * g.mean())["years"]["interval"]
    assert np.isfinite([low, high]).all() and high - low < 2
