"""Exact unique-winner witnesses for the seven-cost weighted-maximum scorer."""

from decimal import Decimal
from math import lcm

from csmt.prompts import WEIGHTS

LOW, HIGH = 100, 800  # Legal multipliers in hundredths.


def integer_costs(menu):
    if not isinstance(menu, (list, tuple)) or len(menu) != 8:
        raise ValueError("Expected eight candidate paths")
    rows = {}
    for path in menu:
        key = path.get("candidate_id") if isinstance(path, dict) else None
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError("Expected distinct candidate IDs")
        costs = path.get("costs")
        if not isinstance(costs, dict) or set(costs) != set(WEIGHTS):
            raise ValueError("Expected exactly seven named costs")
        ratios = []
        for name in WEIGHTS:
            value = costs[name]
            if not isinstance(value, (int, float, Decimal)) or isinstance(value, bool):
                raise TypeError(f"Expected numeric cost for {name}")
            number = Decimal(str(value))
            if not number.is_finite() or number < 0:
                raise ValueError(f"Expected finite nonnegative cost for {name}")
            ratios.append(number.as_integer_ratio())
        rows[key] = ratios
    scale = lcm(*(den for row in rows.values() for _, den in row))
    return {key: tuple(num * (scale // den) for num, den in row) for key, row in rows.items()}


def _score(costs, weights):
    return max(cost * w for cost, w in zip(costs, weights))


def _witness(target, competitors):
    # A componentwise no-more-expensive competitor always beats or ties us.
    if any(all(x <= y for x, y in zip(other, target)) for other in competitors):
        return None
    floor = LOW * max(target)
    scores = {cost * w for cost in set(target) for w in range(LOW, HIGH + 1) if cost * w >= floor}
    for t in sorted(scores):
        caps = tuple(min(HIGH, t // cost) if cost else HIGH for cost in target)
        # Since t is attainable by some target term and no smaller than the
        # unit-weight score, all caps are legal and the target attains t.
        # Every other vector at that score is componentwise <= caps. If a
        # rival still beats or ties t here, no such vector can make us win.
        if all(any(c * w > t for c, w in zip(other, caps)) for other in competitors):
            witness = {name: w / 100 for name, w in zip(WEIGHTS, caps)}
            # Recheck the returned decimal representation as a caller sees it.
            weights = tuple(round(w * 100) for w in witness.values())
            if (
                weights != caps
                or min(weights) < LOW
                or max(weights) > HIGH
                or _score(target, weights) != t
                or any(_score(other, weights) <= t for other in competitors)
            ):
                raise ArithmeticError("Invalid unique-winner witness")
            return witness
    return None


def reachable(menu):
    """Return one legal weight vector per uniquely reachable path, else None.

    All comparisons use exact integer scores after removing a common positive
    scale. The search covers every possible target maximum on the 1.00 through
    8.00 grid, including zero. A tied minimum never qualifies as a winner.
    """
    rows = integer_costs(menu)
    return {
        key: _witness(target, [row for other, row in rows.items() if other != key])
        for key, target in rows.items()
    }
