"""Analyse recommendations, selections, objective gains and feasible alternatives."""

from collections import Counter

from . import selection
from .relations import (
    P20,
    SWITCHES,
    Verdicts,
    calibrate,
    consistency,
    diagnose,
    recommendation_matches,
    unflagged,
)

CONTRASTS = {
    "scene_question": ("B", "plain"),
    "weight_request": ("A", "paraphrase"),
    "both": ("B", "paraphrase"),
}


def calibration_report(development):
    """Reproduce the threshold check independently of model response coverage."""
    margins = calibrate([s.calibration for s in development])
    result = {}
    for label, eps in zip(("P20", "P50", "P80"), margins):
        counts = [
            len(Verdicts.recorded(s.drives, eps).passing_triples())
            for s in development
            if s.measurable
        ]
        result[label] = {
            "margins": eps.tolist(),
            "scenes": len(counts),
            "feasible": sum(n > 0 for n in counts),
            "triples": sum(counts),
        }
    return result


def hidden_changes(scenes, models):
    """RQ1. Separate component violations behind an unchanged final choice."""
    contrasts = {name: Counter() for name in CONTRASTS}
    benchmarks = {name: Counter() for name in ("METAL", "TC", "MeTMaP", "all_three")}
    matched = 0
    for scene in scenes:
        drives = Verdicts.recorded(scene.drives)
        for model in models:
            original = scene.runs[model, "A", "plain"]
            for name, condition in CONTRASTS.items():
                follow_up = scene.runs[model, *condition]
                same, c1, c2 = consistency(original, follow_up)
                hidden = same and not (c1 and c2)
                counts = contrasts[name]
                counts["comparisons"] += 1
                counts["same_final"] += same
                counts["hidden"] += hidden
                counts["C1_only"] += hidden and c2
                counts["C2_only"] += hidden and c1
                counts["both"] += hidden and not c1 and not c2
                if not scene.measurable:
                    continue
                before = drives.switches(original.paths)
                after = drives.switches(follow_up.paths)
                changed = {
                    "any_switch_changed": int(hidden and before != after),
                    "joint_changed": int(hidden and all(before.values()) != all(after.values())),
                }
                counts["measurable_hidden"] += hidden
                counts.update(changed)
                if name != "both":
                    continue
                refs = [scene.references.get((model, task)) for task in ("CP", "PS")]
                if None in refs:
                    continue
                matched += 1
                quiet = unflagged(scene.waypoints, original.final, follow_up.final, *refs)
                for method, no_alert in quiet.items():
                    if no_alert:
                        benchmarks[method].update(no_alert=1, hidden=int(hidden), **changed)
    return {"contrasts": contrasts, "matched": matched, "unflagged": benchmarks}


def _confusion(counts, predicted, measured):
    counts["n"] += 1
    counts["recorded_pass"] += measured
    counts["agreement"] += predicted == measured
    label = ("correct_" if predicted == measured else "false_") + ("pass" if predicted else "fail")
    counts[label] += 1


def objective_gains(scenes, models):
    """RQ2. Each individual switch retains its own measurable sample."""
    tests = {
        k: Counter(correct_pass=0, correct_fail=0, false_pass=0, false_fail=0)
        for k in (*SWITCHES, "individual", "joint")
    }
    matched = {m: Counter() for m in models}
    for scene in scenes:
        planned = Verdicts.planned(scene.plan)
        recorded = Verdicts.recorded(scene.drives)
        for model in models:
            paths = scene.runs[model, "B", "paraphrase"].paths
            predicted = planned.switches(paths)
            measured = recorded.switches(paths)
            for direction, verdict in measured.items():
                _confusion(tests[direction], predicted[direction], verdict)
                _confusion(tests["individual"], predicted[direction], verdict)
            if not scene.measurable:
                continue
            outcome = selection.outcomes(measured)
            _confusion(tests["joint"], all(predicted.values()), outcome["all_six"])
            matched[model].update(n=1, **{k: int(v) for k, v in outcome.items()})
            if outcome["CP"] and not outcome["all_six"]:
                matched[model]["failed_after_CP"] += 1
                matched[model]["S_equals_C"] += paths[2] == paths[0]
                matched[model]["S_equals_P"] += paths[2] == paths[1]
                matched[model]["distinct"] += len(set(paths)) == 3
    pooled = Counter()
    for counts in matched.values():
        pooled.update(counts)
    return {"tests": tests, "matched": {**matched, "pooled": pooled}}


def degeneracy(scenes, models):
    """RQ4. Compare planned and recorded diagnoses for the rephrased runs."""
    system, scene_counts, required = Counter(), Counter(), Counter()
    classes = {label: Counter() for label in ("inevitable", "must_change", "can_stay", "pass")}
    for scene in scenes:
        if scene.measurable:
            planned = Verdicts.planned(scene.plan).passing_triples()
            recorded = Verdicts.recorded(scene.drives).passing_triples()
            scene_counts["inevitable"] += len(recorded) == 0
            scene_counts["identified"] += len(recorded) == 0 and len(planned) == 0
            any_pass = False
        for model in models:
            original = scene.runs[model, "A", "plain"]
            run = scene.runs[model, "B", "paraphrase"]
            matches = recommendation_matches(original, run)
            system["universal_pass"] += matches == 9
            system["universal_failure"] += matches == 0
            system["non_degenerate"] += 0 < matches < 9
            system["hidden_C1"] += matches == 9 and original.recommendation != run.recommendation
            if not scene.measurable:
                continue
            actual = diagnose(run, recorded)
            predicted = diagnose(run, planned)
            classes[actual.outcome][predicted.outcome] += 1
            any_pass |= actual.outcome == "pass"
            if matches == 9:
                system["measurable"] += 1
                if actual.required is not None:
                    system["avoidable"] += 1
                    system["repeated_weights" if run.repeated_weights else "distinct_weights"] += 1
            if actual.required is not None:
                required[actual.required or "none"] += 1
                required["exact_agreement"] += actual.required == predicted.required
        if scene.measurable and not any_pass:
            scene_counts["all_models_failed"] += 1
            scene_counts["avoidable"] += len(recorded) > 0
    return {
        "system": system,
        "scenes": scene_counts,
        "recorded_by_predicted": classes,
        "required": required,
    }


def analyze(development, complete, evaluation, models):
    training = [s for s in complete if s.measurable]
    return {
        "sample": {
            "development": len(development),
            "complete": len(complete),
            "measurable": len(training),
            "evaluation": len(evaluation),
            "models": list(models),
        },
        "margins_CPS": P20,
        "calibration": calibration_report(development),
        "RQ1": hidden_changes(complete, models),
        "RQ2": objective_gains(complete, models),
        "RQ3": selection.evaluate(training, evaluation, models),
        "RQ4": degeneracy(complete, models),
    }
