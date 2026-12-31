import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import so3_causal_evidence as C  # noqa: E402

SERIES = ["permits_growth", "activity_growth", "policy_rate", "graduates_university"]


def synthetic(flip=(), shape=(3, 5)):
    """Parts that follow each signed arrow (or oppose it for the series in `flip`)."""
    rng = np.random.default_rng(0)
    delta = rng.choice([-1., 1.], (*shape, len(SERIES)))
    parts = np.zeros((*shape, len(SERIES), 2))
    for j, s in enumerate(SERIES):
        for q, m in enumerate(("employment", "participation")):
            sign = C.E.sigma(s, m) or 0
            parts[..., j, q] = delta[..., j] * sign * (-1 if s in flip else 1)
    return parts, np.ones(parts.shape, bool), delta, np.full((len(SERIES), 2), .5)


def test_parts_of_the_expected_signs_agree_fully():
    got = C.agreement(*synthetic(), SERIES, draws=999)
    assert got["A"] == 1 and got["arrows with a reading"] == 4
    assert {c["reading"] for c in got["cards"].values()} == {"agrees"}
    assert got["cards"]["permits_growth, employment"]["expected"] == -1
    assert got["cards"]["graduates_university, participation"]["expected"] == 1
    assert 0 < got["p"] < 1


def test_opposite_parts_disagree():
    got = C.agreement(*synthetic(flip=SERIES), SERIES, draws=999)
    assert got["A"] == 0 and got["p"] == 1


def test_weak_or_unconfirmed_reasons_do_not_enter():
    parts, sure, delta, null = synthetic()
    assert C.agreement(parts, sure & False, delta, null, SERIES, draws=99)["A"] is None
    assert C.agreement(parts, sure, delta, null + 1, SERIES, draws=99)["arrows with a reading"] == 0


def test_every_arrow_weighs_the_same():
    parts, sure, delta, null = synthetic(flip=("policy_rate",))
    sure[1:, :, 0] = False  # permits keep a third of their cases
    assert C.agreement(parts, sure, delta, null, SERIES, draws=99)["A"] == pytest.approx(.75)


def test_wrong_shapes_are_refused():
    parts, sure, delta, null = synthetic()
    with pytest.raises(ValueError):
        C.agreement(parts, sure, delta[0], null, SERIES)


def test_signed_arrows_of_the_plan():
    assert len(C.SIGNED) == 9
    assert ("sena_enrolled_growth", "participation") not in C.SIGNED


def brute_separated(edges, a, b, given):
    return all(C.E.blocked(edges, p, given) for p in C.E.paths(edges, a, b))


def test_independences_are_d_separations_and_minimal():
    pytest.importorskip("networkx")
    rows = C.E.implications()
    assert rows and len({(a, b) for a, b, _ in rows}) == len(rows)
    assert C.networkx_check(rows).startswith(f"all {len(rows)} pairs")
    before = [e for e in C.E.EDGES if e[0] not in {s["dose"] for s in C.E.SHOCKS.values()}]
    for a, b, given in rows:
        assert brute_separated(before, a, b, given)
        assert not any(brute_separated(before, a, b, s) for k in range(len(given)) for s in itertools.combinations(given, k))


def test_grade_follows_the_written_table():
    assert C.grade(True, True, True, True, True, True) == "supported by several kinds"
    assert C.grade(True, True, False, True, True, True) == "estimate only"
    assert C.grade(False, True, True, True, True, True) == "documented only"
    assert C.grade(False, True, True, True, False, False) == "open"
    assert C.grade(None, True, True, True, True, True) == "open"
    assert C.grade(True, False, True, True, True, True) == "open"
    assert C.grade(False, True, True, True, True, True, opposite=True) == "open"
