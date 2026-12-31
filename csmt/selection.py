"""Select a request on development plans and evaluate it on separate sites."""

from collections import Counter

import numpy as np

from .prompts import VARIANTS
from .relations import PRIORITIES, Verdicts


def outcomes(checks):
    """Summarise a complete run by destination objective and unordered pair."""
    if len(checks) != 6:
        raise ValueError("Expected all six measurable switches")
    return {
        "C": checks["PC"] and checks["SC"],
        "P": checks["CP"] and checks["SP"],
        "S": checks["CS"] and checks["PS"],
        "CP": checks["CP"] and checks["PC"],
        "CS": checks["CS"] and checks["SC"],
        "PS": checks["PS"] and checks["SP"],
        "all_six": all(checks.values()),
    }


def choose(training, model):
    """Rank only the original scene question. Break ties in the fixed form order."""
    predicted = Counter()
    distinct = Counter()
    for scene in training:
        table = Verdicts.planned(scene.plan)
        for form in VARIANTS:
            paths = scene.runs[model, "A", form].paths
            predicted[form] += all(table.switches(paths).values())
            distinct[form] += len(set(paths)) == 3
    return {
        "selected": max(VARIANTS, key=predicted.get),
        "distinct_choice": max(VARIANTS, key=distinct.get),
        "predicted": predicted,
        "distinct": distinct,
    }


def paired_gain(sites, differences):
    """Bootstrap percentage point differences, jointly resampling all runs at a site."""
    unique, labels = np.unique(sites, return_inverse=True)
    totals = np.bincount(labels, weights=differences)
    counts = np.bincount(labels)
    rng = np.random.default_rng(1948)
    draws = rng.integers(len(unique), size=(10000, len(unique)))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "gain_pp": float(np.mean(differences) * 100),
        "ci95_pp": (np.percentile(means, [2.5, 97.5]) * 100).tolist(),
    }


def evaluate(training, evaluation, models):
    """Keep the evaluation roster fixed across all models, forms and wordings."""
    choices = {model: choose(training, model) for model in models}
    sites = [scene.site for scene in evaluation]
    report = {"development": choices, "evaluation": {}}
    for wording in "AB":
        results = {}
        pooled = Counter()
        deltas = []
        for model, choice in choices.items():
            selected = choice["selected"]
            counts = {form: Counter() for form in VARIANTS}
            delta = []
            changed = Counter()
            for scene in evaluation:
                table = Verdicts.recorded(scene.drives)
                wins = {}
                for form, totals in counts.items():
                    paths = scene.runs[model, wording, form].paths
                    outcome = outcomes(table.switches(paths))
                    totals.update({k: int(v) for k, v in outcome.items()})
                    wins[form] = outcome["all_six"]
                    totals["CP_and_PS"] += outcome["CP"] and outcome["PS"]
                difference = wins[selected] - wins["plain"]
                delta.append(difference)
                if difference == 1:
                    old = scene.runs[model, wording, "plain"].paths
                    new = scene.runs[model, wording, selected].paths
                    changed["".join(p for p, a, b in zip(PRIORITIES, old, new) if a != b)] += 1
            summary = {
                "n": len(evaluation),
                "plain": counts["plain"]["all_six"],
                "selected": counts[selected]["all_six"],
                "gained": delta.count(1),
                "lost": delta.count(-1),
                "distinct_passes": counts[choice["distinct_choice"]]["all_six"],
            }
            pooled.update(summary)
            deltas.append(delta)
            results[model] = {
                **summary,
                **paired_gain(sites, delta),
                "passes": counts,
                "changes_on_gain": changed,
            }
        # All models share the same scenes. Average within each scene before resampling.
        results["pooled"] = {**pooled, **paired_gain(sites, np.mean(deltas, axis=0))}
        report["evaluation"][wording] = results
    return report
