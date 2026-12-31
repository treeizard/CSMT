"""Synthetic grids for the exact menu reachability diagnostic."""

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from csmt.prompts import WEIGHTS
from csmt.reachability import reachable

X, Y = WEIGHTS[:2]


def menu(*pairs):
    rows = list(pairs) + [(20, 20)] * (8 - len(pairs))
    return [
        {"candidate_id": f"P{i}", "costs": {**dict.fromkeys(WEIGHTS, 0), X: x, Y: y}}
        for i, (x, y) in enumerate(rows, 1)
    ]


def checked(paths):
    """Independently re-score each exported witness as exact rational numbers."""
    result = json.loads(json.dumps(reachable(paths), allow_nan=False))
    assert set(result) == {p["candidate_id"] for p in paths}
    for target, weights in result.items():
        if weights is None:
            continue
        assert set(weights) == set(WEIGHTS)
        w = {k: Fraction(str(v)) for k, v in weights.items()}
        assert all(1 <= v <= 8 and (100 * v).denominator == 1 for v in w.values())
        scores = {
            p["candidate_id"]: max(Fraction(str(cost)) * w[k] for k, cost in p["costs"].items())
            for p in paths
        }
        assert [k for k, score in scores.items() if score == min(scores.values())] == [target]
    return result


def test_single_and_tied_zero_paths():
    result = checked(menu((0, 0), (0, 1)))
    assert [k for k, w in result.items() if w is not None] == ["P1"]
    assert all(w is None for w in checked(menu((0, 0), (0, 0))).values())


def test_zero_cost_coordinate_can_be_raised_to_maximum_but_ties_fail():
    # At its most favorable legal ratio P1 can only tie P2.
    assert checked(menu((1, 0), (0, 0.125)))["P1"] is None
    # A separation smaller than binary64 precision still counts.
    winner = checked(menu((1, 0), (0, Decimal("0.12500000000000000000000000000000001"))))["P1"]
    assert winner[X] == 1 and winner[Y] == 8


def test_continuous_witness_outside_the_discrete_grid_is_rejected():
    # P1 would win at wX=2.0001 and wY=1. A legal ratio wX/wY above 2
    # is at least 2 + 1/800, already above the strict upper bound 2.0002.
    result = checked(menu((1, 2.0001), (0, 2.0002), (1.00001, 0)))
    assert result["P1"] is None
    assert result["P2"] and result["P3"]


def test_two_decimal_grid_has_a_narrow_reachable_interval():
    paths = menu((1, 2.01), (0, 2.01001), (1.00001, 0))
    winner = checked(paths)["P1"]
    assert winner[X] == 2.01 and winner[Y] == 1
    assert checked(paths[::-1]) == checked(paths)


def test_distinct_cost_patterns_can_win_while_dominated_and_duplicate_paths_cannot():
    result = checked(menu((1, 3), (3, 1), (2, 2), (4, 4), (4, 4)))
    assert {k for k, w in result.items() if w} == {"P1", "P2", "P3"}
    result = checked(menu((1, 3), (1, 3), (3, 1)))
    assert result["P1"] is result["P2"] is None
    assert result["P3"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, None])
def test_bad_costs_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        reachable(menu((bad, 0.1)))


def test_incomplete_or_duplicated_menu_rejected():
    with pytest.raises(ValueError):
        reachable(menu()[:7])
    with pytest.raises(ValueError):
        reachable([menu()[0]] * 8)
    paths = menu()
    del paths[0]["costs"][Y]
    with pytest.raises(ValueError):
        reachable(paths)
