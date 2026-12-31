"""Score a frozen menu exactly, including ties at the minimum."""

from decimal import Decimal, InvalidOperation

from .prompts import WEIGHTS


def multipliers(values):
    """Convert seven admissible decimal multipliers to integer hundredths."""
    try:
        numbers = tuple(Decimal(str(values[key])) for key in WEIGHTS)
    except (KeyError, InvalidOperation) as exc:
        raise ValueError("Expected seven numeric weights") from exc
    if any(not w.is_finite() or not 1 <= w <= 8 or int(100 * w) != 100 * w for w in numbers):
        raise ValueError("Weights must lie on the 1.00 to 8.00 grid")
    return tuple(int(100 * w) for w in numbers)


def select(costs, weights):
    """Return the unique minimax path, or None for missing weights or a tie.

    Costs share the scale from reachability.integer_costs. Weights use hundredths.
    """
    if weights is None:
        return None
    scores = {
        path: max(c * w for c, w in zip(row, weights, strict=True)) for path, row in costs.items()
    }
    best = min(scores.values())
    winners = [path for path, value in scores.items() if value == best]
    return winners[0] if len(winners) == 1 else None
