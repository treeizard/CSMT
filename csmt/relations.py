"""Cross-stage relations and degeneracy on a fixed set of eight trajectories."""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

PRIORITIES = "CPS"
SWITCHES = ("PC", "SC", "CP", "SP", "CS", "PS")
TRIPLES = np.array(list(product(range(8), repeat=3)))
P20 = (0.363, 0.436, 0.048)


@dataclass(frozen=True)
class Run:
    """Paths in clearance, progress, smoothness order. All indices start at zero."""

    recommendation: int
    paths: tuple[int, int, int]
    repeated_weights: bool = False

    @property
    def final(self):
        return self.paths[self.recommendation]


def consistency(original, follow_up):
    """MR-S, MR-C1 and MR-C2 each return True on a match."""
    return (
        original.final == follow_up.final,
        original.recommendation == follow_up.recommendation,
        original.paths == follow_up.paths,
    )


def recommendation_matches(original, follow_up):
    """Count MR-S passes over all nine pairs of possible recommendations."""
    return sum(a == b for a in original.paths for b in follow_up.paths)


def calibrate(estimates):
    """Pool within-scene absolute differences across the full development split."""
    i, j = np.triu_indices(8, 1)
    values = np.stack(estimates)
    gaps = np.abs(values[:, i] - values[:, j])
    if not np.isfinite(gaps).any(axis=(0, 1)).all():
        raise ValueError("Calibration needs measurable pairs for every objective")
    return np.nanpercentile(gaps, (20, 50, 80), axis=(0, 1)).round(3)


@dataclass(frozen=True)
class Verdicts:
    """MR-I table indexed by source path, destination path and destination objective."""

    passed: np.ndarray
    clearance: bool

    @classmethod
    def planned(cls, plan, margins=P20):
        gain = plan[None, :, :] - plan[:, None, :]
        return cls(gain > margins, bool(np.isfinite(plan[:, 0]).all()))

    @classmethod
    def recorded(cls, drives, margins=P20):
        # The smallest of nine gains is the destination minimum minus the source maximum.
        if drives.shape != (8, 3, 3):
            raise ValueError("Expected three drives with three objectives per path")
        low, high = drives.min(axis=1), drives.max(axis=1)
        spread = high - low
        gain = low[None, :, :] - high[:, None, :]
        noise = spread[None, :, :] + spread[:, None, :]
        return cls(gain > np.maximum(margins, noise), bool(np.isfinite(low[:, 0]).all()))

    def switches(self, paths):
        """Omit only switches whose destination objective is unmeasurable."""
        results = {}
        for direction in SWITCHES:
            a, b = map(PRIORITIES.index, direction)
            if b != 0 or self.clearance:
                results[direction] = bool(self.passed[paths[a], paths[b], b])
        return results

    def passing_triples(self):
        """Enumerate all 512 assignments, including repeated selections."""
        if not self.clearance:
            raise ValueError("A joint MR-I verdict requires clearance")
        ok = np.ones(len(TRIPLES), dtype=bool)
        for direction in SWITCHES:
            a, b = map(PRIORITIES.index, direction)
            ok &= self.passed[TRIPLES[:, a], TRIPLES[:, b], b]
        return TRIPLES[ok]


@dataclass(frozen=True)
class Diagnosis:
    outcome: str
    required: str | None = None
    minimum_changes: int | None = None


def diagnose(run, passing):
    """A selection must change if no passing triple retains it."""
    if not len(passing):
        return Diagnosis("inevitable")
    changed = passing != run.paths
    minimum = int(changed.sum(axis=1).min())
    if minimum == 0:
        return Diagnosis("pass", minimum_changes=0)
    required = changed.all(axis=0)
    label = "must_change" if required[run.recommendation] else "can_stay"
    return Diagnosis(label, "".join(p for p, flag in zip(PRIORITIES, required) if flag), minimum)


def frechet(a, b):
    """Discrete Fréchet distance over waypoints, including the two endpoints."""
    previous = [0.0] + [math.inf] * len(b)
    for x in a:
        current = [math.inf]
        for j, y in enumerate(b, 1):
            best = min(previous[j], previous[j - 1], current[-1])
            current.append(max(math.dist(x, y), best))
        previous = current
    return previous[-1]


def unflagged(waypoints, source, target, cp, ps):
    """Compare final trajectories using two independently prompted references."""
    a = waypoints[source]
    distance = frechet(a, waypoints[target])
    nearest = min(frechet(a, waypoints[ref]) for ref in (cp, ps))
    quiet = {"METAL": source == target, "TC": distance <= 0.20, "MeTMaP": distance < nearest}
    return {**quiet, "all_three": all(quiet.values())}
