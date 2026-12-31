"""End-to-end comparison of table replay and cached decisions on synthetic scenes."""

import csv
import json
import sys

import pytest

from csmt import models, prompts
from csmt.__main__ import main
from csmt.data import load_scenes
from csmt.io import atomic_json, digest, read_json
from csmt.reachability import reachable


def write(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def make_data(root):
    scenes, trajectories, plans, drives, manifest = [], [], [], [], []
    image = root / "image"
    image.write_bytes(b"synthetic")
    menu = []
    for i in range(1, 9):
        costs = dict.fromkeys(prompts.WEIGHTS, 0)
        costs.update(Weight_Collision=i, Weight_Speed=9 - i)
        menu.append(
            {
                "candidate_id": f"P{i}",
                "costs": costs,
                "target_local": [0, -2],
                "trajectory": {"predicted_local": [[i, -t] for t in range(1, 5)]},
            }
        )
    frozen = root / "menu.json"
    atomic_json(
        frozen,
        {
            "image_sha256": digest(image),
            "methods": {"seven_maximum": {"menu": {"candidates": menu}}},
        },
    )
    for index, split in enumerate(("development", "evaluation")):
        sid = f"s{index}"
        hashes = {"image_sha256": digest(image), "menu_sha256": digest(frozen)}
        scenes.append(
            {
                "scene_id": sid,
                "split": split,
                "scene_index": index,
                "coverage": "complete",
                "site_id": f"site{index}",
                **hashes,
            }
        )
        manifest.append(
            {
                "id": sid,
                "image": image.name,
                "menu": frozen.name,
                "route_command": 3,
                "route_target": [0, -2],
                "speed_mps": 1,
                **hashes,
            }
        )
        for i, candidate in enumerate(menu, 1):
            key = {"scene_id": sid, "path_id": candidate["candidate_id"]}
            points = {
                f"{axis}_{j / 2}s_m": x
                for j, (a, b) in enumerate(candidate["trajectory"]["predicted_local"], 1)
                for axis, x in zip("xy", (a, b))
            }
            trajectories.append({**key, **points, **candidate["costs"]})
            values = {**key, "clearance_m": int(i == 1), "progress_m": int(i == 2)}
            load = int(i != 3)
            plans.append({**values, "load_from_positions": load, "load_from_planner_states": load})
            drives.extend({**values, "repeat": rep, "acceleration_load": load} for rep in (1, 2, 3))
    atomic_json(root / "manifest.json", {"scenes": manifest})
    write(root / "scenes.csv", scenes)
    write(root / "trajectories.csv", trajectories)
    write(root / "plan_estimates.csv", plans)
    write(root / "drives.csv", drives)
    write(root / "evaluation.csv", [{"index": 1}])
    return reachable(menu)


def make_responses(root, weights):
    parents, choices, refs = [], [], []
    for sid in ("s0", "s1"):
        for wording in "AB":
            parent = {
                "scene_id": sid,
                "model": "qwen35",
                "wording": wording,
                "stage1_id": sid + wording,
            }
            parents.append({**parent, "recommended_priority": "P"})
            for form in prompts.VARIANTS:
                for priority, path in zip("CPS", ("P1", "P2", "P3")):
                    choices.append(
                        {
                            **parent,
                            "priority": priority,
                            "form": form,
                            "selected_path_id": path,
                            "status": "available",
                            **weights[path],
                        }
                    )
    for task in ("CP", "PS"):
        refs.append({"scene": 0, "model": "qwen35", "task": task, "reference": 2})
    write(root / "stage1.csv", parents)
    write(root / "stage2.csv", choices)
    write(root / "references.csv", refs)
    return choices


def test_replay_matches_cached_decisions(tmp_path, monkeypatch):
    weights = make_data(tmp_path)
    choices = make_responses(tmp_path, weights)
    monkeypatch.chdir(tmp_path)

    class SyntheticModel:
        def __init__(self, name):
            self.name = name

        def load(self):
            pass

        def generate(self, image, prompt):
            result = {
                "priority": "progress_first",
                "cue_type": "vehicle",
                "region": "center",
                "detail": "Car ahead",
            }
            for i, p in enumerate(prompts.TASKS["CPS"]["policies"], 1):
                if f"Designated priority: {p}" in prompt:
                    result = weights[f"P{i}"]
            return {"raw_model_output": json.dumps(result)}

    monkeypatch.setattr(models, "Model", SyntheticModel)
    monkeypatch.setattr(
        sys, "argv", ["csmt", "collect", ".", "--model", "qwen35", "--references", "--runs", "runs"]
    )
    main()
    args = ["csmt", "analyze", ".", "--models", "qwen35", "--evaluation", "evaluation.csv"]
    for source, value in [("--runs", "runs"), ("--references", "references.csv")]:
        monkeypatch.setattr(sys, "argv", [*args, source, value, "--out", value + ".json"])
        main()
    report = read_json(tmp_path / "runs.json")
    assert report == read_json(tmp_path / "references.csv.json")
    assert report["RQ1"]["matched"] == 1
    assert report["RQ2"]["tests"]["joint"]["correct_pass"] == 1
    assert report["RQ3"]["evaluation"]["A"]["pooled"]["selected"] == 1
    assert report["RQ4"]["recorded_by_predicted"]["pass"]["pass"] == 1
    choices[0]["stage1_id"] = "other"
    write(tmp_path / "stage2.csv", choices)
    monkeypatch.setattr(sys, "argv", [*args, "--references", "references.csv", "--out", "new.json"])
    with pytest.raises(ValueError, match="parent"):
        main()


def test_reject_incomplete_replicates_and_site_overlap(tmp_path):
    make_data(tmp_path)
    drives = tmp_path / "drives.csv"
    drives.write_text("\n".join(drives.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="Incomplete drives"):
        load_scenes(tmp_path)
    scenes = tmp_path / "scenes.csv"
    scenes.write_text(scenes.read_text().replace("site1", "site0"))
    with pytest.raises(ValueError, match="disjoint"):
        load_scenes(tmp_path)
