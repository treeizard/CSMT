"""Exercise strict gains, missing measurements and counterfactual assignments."""

from itertools import permutations

import numpy as np
import pytest

from csmt.relations import (
    P20,
    Run,
    Verdicts,
    consistency,
    diagnose,
    recommendation_matches,
    unflagged,
)
from csmt.selection import outcomes, paired_gain


def test_hidden_change_and_universal_satisfaction():
    a = Run(0, (2, 2, 2))
    b = Run(1, (2, 2, 2))
    assert consistency(a, b) == (True, False, True)
    assert recommendation_matches(a, b) == 9
    c = Run(0, (2, 3, 4))
    assert consistency(a, c) == (True, True, False)
    assert recommendation_matches(a, c) == 3


def test_destination_objective_strict_margin_and_missing_clearance():
    plan = np.zeros((8, 3))
    plan[:, 0] = np.nan
    plan[1, 1] = P20[1]
    plan[2, 2] = -0.2
    table = Verdicts.planned(plan)
    checks = table.switches((0, 1, 2))
    assert checks == {"CP": False, "SP": False, "CS": False, "PS": False}
    with pytest.raises(ValueError, match="clearance"):
        table.passing_triples()
    with pytest.raises(ValueError, match="six"):
        outcomes(checks)
    plan[1, 1] += 0.001
    assert Verdicts.planned(plan).switches((0, 1, 2))["CP"]


def test_repeated_drive_noise_and_worst_pairing():
    drives = np.zeros((8, 3, 3))
    drives[0, :, 1] = [0, 0.5, 1]
    drives[1, :, 1] = [2.5, 2.5, 3]
    # Minimum gain 1.5 equals the summed range, so this switch fails.
    assert not Verdicts.recorded(drives).switches((0, 1, 2))["CP"]
    drives[1, :, 1] += 0.01
    assert Verdicts.recorded(drives).switches((0, 1, 2))["CP"]
    with pytest.raises(ValueError, match="three drives"):
        Verdicts.recorded(drives[:, :2])


def test_passing_triples_match_independent_enumeration():
    plan = np.random.default_rng(3).normal(size=(8, 3))
    plan[:3] = 3 * np.eye(3)
    table = Verdicts.planned(plan)
    expected = {
        v
        for v in permutations(range(8), 3)
        if all(plan[v[b], b] - plan[v[a], b] > P20[b] for a, b in permutations(range(3), 2))
    }
    assert expected
    assert set(map(tuple, table.passing_triples())) == expected
    assert not any(table.switches((0, 0, 0)).values())


def test_inevitable_and_conditional_failures():
    run = Run(1, (0, 1, 1))
    assert diagnose(run, np.empty((0, 3))).outcome == "inevitable"
    assert diagnose(run, np.array([[0, 2, 1]])).outcome == "must_change"
    held = diagnose(run, np.array([[0, 1, 2]]))
    assert held.outcome == "can_stay" and held.required == "S"
    # Either the P or the S selection could change. Neither one is mandatory.
    either = diagnose(run, np.array([[0, 1, 2], [0, 2, 1]]))
    assert either.required == "" and either.minimum_changes == 1
    assert diagnose(Run(0, (0, 1, 2)), np.array([[0, 1, 2]])).outcome == "pass"


def test_end_to_end_tolerance_and_nearest_reference_tie():
    paths = np.array([[(x, y) for y in range(4)] for x in (0.0, 0.2, 1.0, -0.2)])
    flags = unflagged(paths, 0, 1, 2, 3)
    assert flags == {"METAL": False, "TC": True, "MeTMaP": False, "all_three": False}
    assert unflagged(paths, 0, 0, 1, 2)["all_three"]
    assert not unflagged(paths, 0, 0, 0, 2)["MeTMaP"]


def test_paired_bootstrap_keeps_scenes_from_one_site_together():
    report = paired_gain(["same", "same"], [1, -1])
    assert report["ci95_pp"] == [0, 0]
    assert report["gain_pp"] == 0
