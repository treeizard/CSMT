"""Load driving measurements and reconstruct decisions from the original weights."""

import csv
import re
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product

import numpy as np

from .io import read_json
from .prompts import VARIANTS, WEIGHTS
from .reachability import integer_costs, reachable
from .relations import PRIORITIES, Run
from .scoring import multipliers, select

PATHS = tuple(f"P{i}" for i in range(1, 9))
CONDITIONS = tuple(product("AB", VARIANTS))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


@dataclass
class Scene:
    index: int
    site: str
    split: str
    coverage: str
    image_hash: str
    menu_hash: str
    waypoints: np.ndarray = field(default_factory=lambda: np.empty((8, 4, 2)))
    plan: np.ndarray = field(default_factory=lambda: np.empty((8, 3)))
    calibration: np.ndarray = field(default_factory=lambda: np.empty((8, 3)))
    drives: np.ndarray = field(default_factory=lambda: np.empty((8, 3, 3)))
    costs: dict = field(default_factory=dict)
    runs: dict = field(default_factory=dict)
    references: dict = field(default_factory=dict)

    @property
    def measurable(self):
        return bool(np.isfinite(self.plan[:, 0]).all())


def _measurements(folder, scenes, name, repeats=1):
    seen = set()
    for row in rows(folder / f"{name}.csv"):
        sid = row["scene_id"]
        path = PATHS.index(row["path_id"])
        repeat = int(row["repeat"]) - 1 if repeats > 1 else 0
        key = sid, path, repeat
        if key in seen or not 0 <= repeat < repeats:
            raise ValueError(f"Duplicate or invalid {name} entry for {sid}")
        seen.add(key)
        yield scenes[sid], row, path, repeat
    if len(seen) != len(scenes) * len(PATHS) * repeats:
        raise ValueError(f"Incomplete {name} table")


def load_scenes(folder):
    scenes = {}
    indices = set()
    for row in rows(folder / "scenes.csv"):
        sid, index = row["scene_id"], int(row["scene_index"])
        if index in indices or sid in scenes or not re.fullmatch(r"[a-zA-Z0-9_-]+", sid):
            raise ValueError("Expected unique scene indices and safe scene IDs")
        if row["split"] not in ("development", "evaluation") or not row["site_id"]:
            raise ValueError(f"Missing split or site for {sid}")
        indices.add(index)
        scenes[sid] = Scene(
            index,
            row["site_id"],
            row["split"],
            row.get("coverage", ""),
            row.get("image_sha256", ""),
            row.get("menu_sha256", ""),
        )
    sites = {s.site for s in scenes.values() if s.split == "development"}
    if not sites or any(s.site in sites for s in scenes.values() if s.split == "evaluation"):
        raise ValueError("Expected disjoint development and evaluation sites")

    for scene, row, i, _ in _measurements(folder, scenes, "trajectories"):
        scene.costs[PATHS[i]] = {k: Decimal(row[k]) for k in WEIGHTS}
        scene.waypoints[i] = [
            [float(row[f"{axis}_{t}s_m"]) for axis in "xy"] for t in ("0.5", "1.0", "1.5", "2.0")
        ]
    for scene, r, i, _ in _measurements(folder, scenes, "plan_estimates"):
        scene.plan[i] = (
            float(r["clearance_m"] or "nan"),
            float(r["progress_m"]),
            -float(r["load_from_planner_states"]),
        )
        scene.calibration[i] = *scene.plan[i, :2], -float(r["load_from_positions"])
    for scene, r, i, j in _measurements(folder, scenes, "drives", repeats=3):
        scene.drives[i, j] = (
            float(r["clearance_m"] or "nan"),
            float(r["progress_m"]),
            -float(r["acceleration_load"]),
        )

    for sid, scene in scenes.items():
        menu = [{"candidate_id": k, "costs": v} for k, v in scene.costs.items()]
        if not all(reachable(menu).values()):
            raise ValueError(f"Unreachable candidate in {sid}")
        scene.costs = integer_costs(menu)
        clearance = np.r_[scene.plan[:, 0], scene.drives[:, :, 0].ravel()]
        if not (np.isfinite(clearance).all() or np.isnan(clearance).all()):
            raise ValueError(f"Partial clearance measurements in {sid}")
        if not all(
            np.isfinite(x).all()
            for x in (
                scene.waypoints,
                scene.plan[:, 1:],
                scene.calibration[:, 1:],
                scene.drives[:, :, 1:],
            )
        ):
            raise ValueError(f"Missing or non-finite values in {sid}")
    return scenes


def _run(recommendation, choices):
    paths, vectors = zip(*(choices[p] for p in PRIORITIES))
    return Run(PRIORITIES.index(recommendation), paths, len(set(vectors)) < 3)


def load_tables(folder, scenes, models, references):
    """Check parent links and unique minima for all complete scene records."""
    parents, choices = {}, {}
    for row in rows(folder / "stage1.csv"):
        sid, model, wording = row["scene_id"], row["model"], row["wording"]
        if scenes[sid].coverage != "complete" or model not in models:
            continue
        key = sid, model, wording
        if (
            key in parents
            or not row["stage1_id"]
            or row["recommended_priority"] not in tuple(PRIORITIES)
        ):
            raise ValueError(f"Missing or duplicate recommendation for {key}")
        parents[key] = row["stage1_id"], row["recommended_priority"]
    for row in rows(folder / "stage2.csv"):
        sid, model, wording = row["scene_id"], row["model"], row["wording"]
        scene = scenes[sid]
        if scene.coverage != "complete" or model not in models:
            continue
        key = sid, model, wording
        if (
            key not in parents
            or row["stage1_id"] != parents[key][0]
            or row["status"] != "available"
        ):
            raise ValueError(f"Invalid Stage 2 response or parent for {key}")
        w = multipliers(row)
        winner = select(scene.costs, w)
        if winner is None or winner != row["selected_path_id"]:
            raise ValueError(f"Unresolved or inconsistent selection for {key}")
        group = choices.setdefault((*key, row["form"]), {})
        priority = row["priority"]
        if priority in group:
            raise ValueError(f"Duplicate choice for {key}")
        group[priority] = PATHS.index(winner), w
    for sid, scene in scenes.items():
        if scene.coverage != "complete":
            continue
        for model, (wording, form) in product(models, CONDITIONS):
            key = sid, model, wording
            group = choices.get((*key, form), {})
            if set(group) != set(PRIORITIES):
                raise ValueError(f"Incomplete choice set for {key}, {form}")
            scene.runs[model, wording, form] = _run(parents[key][1], group)

    by_index = {s.index: s for s in scenes.values()}
    for r in rows(references):
        task = r["task"].upper()
        if (
            r["model"] not in models
            or r.get("form", "plain") != "plain"
            or task not in ("CP", "PS")
        ):
            continue
        scene = by_index[int(r["scene"])]
        key = r["model"], task
        if key in scene.references:
            raise ValueError(f"Duplicate {task} reference for scene {scene.index}")
        scene.references[key] = PATHS.index("P" + r["reference"]) if r["reference"] else None


def load_cache(root, scenes, models):
    """Score each cached vector against the measurement table for its scene."""
    for sid, scene in scenes.items():
        for model in models:
            for task in ("CPS", "CP", "PS"):
                path = root / model / sid / task / "answers.json"
                if not path.exists():
                    continue
                record = read_json(path)
                info = record["input"]
                expected = (sid, model, task, scene.image_hash, scene.menu_hash)
                if (
                    info["scene_id"],
                    info["model"],
                    info["task"],
                    info["image_sha256"],
                    info["menu_sha256"],
                ) != expected:
                    raise ValueError(f"Input mismatch for {sid}, {model}, {task}")
                for wording, answer in record["answers"].items():
                    if answer is None:
                        continue
                    rec = answer["recommendation"]
                    for form, vectors in answer["weights"].items():
                        if task != "CPS":
                            w = vectors[rec]
                            winner = select(scene.costs, multipliers(w) if w else None)
                            if winner:
                                scene.references[model, task] = PATHS.index(winner)
                            continue
                        choices = {}
                        for priority, vector in vectors.items():
                            if vector is not None:
                                w = multipliers(vector)
                                winner = select(scene.costs, w)
                                if winner:
                                    choices[priority] = PATHS.index(winner), w
                        if set(choices) == set(PRIORITIES):
                            scene.runs[model, wording, form] = _run(rec, choices)


def cohorts(scenes, models, evaluation):
    """Use an explicit evaluation roster, independent of observed test outcomes."""
    required = {(m, *c) for m, c in product(models, CONDITIONS)}
    indices = {int(r["index"]) for r in rows(evaluation)}
    dev = [s for s in scenes.values() if s.split == "development"]
    complete = [s for s in dev if required <= s.runs.keys()]
    matched = [s for s in scenes.values() if s.split == "evaluation" and s.index in indices]
    if not any(s.measurable for s in complete):
        raise ValueError("No complete development scenes with measurable clearance")
    if (
        not indices
        or len(matched) != len(indices)
        or any(not s.measurable or not required <= s.runs.keys() for s in matched)
    ):
        raise ValueError("Evaluation roster requires complete, measurable evaluation scenes")
    return dev, complete, sorted(matched, key=lambda s: s.index)
