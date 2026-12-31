"""Cross-stage metamorphic testing for VLM-guided trajectory selection."""

import argparse
import json
import os
from pathlib import Path

from . import models, prompts
from .experiment import collect, inputs, roster
from .io import atomic_json


def demo():
    """A repeated final choice can hide a lost gain in progress."""
    import numpy as np

    from .relations import Run, Verdicts, consistency, diagnose

    # Each row gives clearance, progress and negative acceleration load.
    plan = np.array(
        [
            [4, 1, -0.5],
            [1, 5, -0.6],
            [2, 2, -0.1],
            [1, 1, -0.7],
            [1, 2, -0.4],
            [2, 1, -0.3],
            [1, 1, -0.8],
            [1, 1, -0.9],
        ]
    )
    original = Run(0, (0, 1, 2))
    follow_up = Run(0, (0, 2, 2))
    table = Verdicts.planned(plan)
    same, c1, c2 = consistency(original, follow_up)
    print("Synthetic example with clearance recommended in both runs")
    print(f"MR-S: {same}   MR-C1: {c1}   MR-C2: {c2}")
    for label, run in [("Original", original), ("Rephrased", follow_up)]:
        paths = " ".join(f"P{i + 1}" for i in run.paths)
        passed = sum(table.switches(run.paths).values())
        print(f"{label}: {paths} (C P S), {passed}/6 planned MR-I switches pass")
    result = diagnose(follow_up, table.passing_triples())
    print(f"Priorities that must change: {result.required}")


def main():
    os.umask(0o077)
    os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub"))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run a synthetic CPU example")
    for name in ("check", "collect"):
        command = commands.add_parser(name)
        command.add_argument("inputs", type=Path, help="directory containing manifest.json")
        command.add_argument("--model", required=True, choices=models.MODELS)
        command.add_argument("--start", type=int, default=0)
        command.add_argument("--stop", type=int, help="exclusive upper bound")
        if name == "collect":
            command.add_argument("--runs", type=Path, required=True)
            command.add_argument("--references", action="store_true", help="also collect CP and PS")
    command = commands.add_parser("analyze", help="replay decisions and recorded drives on CPU")
    command.add_argument("data", type=Path, help="directory containing the driving tables")
    command.add_argument("--evaluation", type=Path, required=True, help="CSV of evaluation indices")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--references", type=Path, help="CP and PS references for archived CSVs")
    source.add_argument("--runs", type=Path, help="cached collection directory")
    command.add_argument("--models", nargs="+", choices=models.MODELS, default=list(models.MODELS))
    command.add_argument("--out", type=Path, required=True, help="new JSON report")
    args = parser.parse_args()
    if args.command == "demo":
        return demo()
    if args.command == "analyze":
        from .analysis import analyze
        from .data import cohorts, load_cache, load_scenes, load_tables

        if args.out.exists():
            parser.error("Use a new report filename")
        if len(set(args.models)) != len(args.models):
            parser.error("Specify each model once")
        scenes = load_scenes(args.data)
        if args.runs:
            load_cache(args.runs, scenes, args.models)
        else:
            load_tables(args.data, scenes, args.models, args.references)
        sample = cohorts(scenes, args.models, args.evaluation)
        report = analyze(*sample, args.models)
        atomic_json(args.out, report)
        print(json.dumps(report["sample"], indent=2))
        return

    rows = roster(args.inputs, args.start, args.stop)
    if args.command == "check":
        cue = {"cue_type": "unclear", "region": "unclear", "detail": "Input check"}
        longest = ""
        for row in rows:
            image, menu = inputs(args.inputs, row)
            for _, _, text in prompts.requests(row, menu, cue, forms=prompts.VARIANTS):
                if len(text) > len(longest):
                    longest, example = text, image
        print(models.check_inputs(args.model, example, longest))
        print(f"Verified {len(rows)} menus")
        return
    model = models.Model(args.model)
    tasks = ("CPS", "CP", "PS") if args.references else ("CPS",)
    for i, row in enumerate(rows, 1):
        image, menu = inputs(args.inputs, row)
        for task in tasks:
            collect(row, image, menu, args.runs, model, task)
        print(f"{i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
