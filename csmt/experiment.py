"""Collect two scene wordings and seven weight requests on a frozen menu."""

import re
from functools import partial

from . import models, prompts
from .extraction import extract_weights
from .io import atomic_json, cached_call, digest, locked, read_json, signature
from .reachability import reachable


def roster(folder, start=0, stop=None):
    rows = read_json(folder / "manifest.json")["scenes"]
    names = [r["id"] for r in rows]
    if len(set(names)) != len(rows) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in names):
        raise ValueError("Scene identifiers must be unique and safe directory names")
    if stop is None:
        stop = len(rows)
    if not 0 <= start < stop <= len(rows):
        raise ValueError(f"Expected 0 <= start < stop <= {len(rows)}")
    return rows[start:stop]


def inputs(folder, row):
    files = []
    for key in ("image", "menu"):
        path = (folder / row[key]).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path) != row[key + "_sha256"]:
            raise ValueError(f"Invalid {key} path or checksum for {row['id']}")
        files.append(path)
    image, menu_file = files
    frozen = read_json(menu_file)
    if frozen["image_sha256"] != row["image_sha256"]:
        raise ValueError("Image and menu disagree")
    menu = frozen["methods"]["seven_maximum"]["menu"]["candidates"]
    if not all(reachable(menu).values()):
        raise ValueError("The study requires eight uniquely reachable candidates")
    return image, menu


def collect(row, image, menu, root, model, task="CPS"):
    """Share replies only for identical inputs within a scene, model and task."""
    info = {
        "scene_id": row["id"],
        "model": model.name,
        "task": task,
        "image_sha256": row["image_sha256"],
        "menu_sha256": row["menu_sha256"],
        "revision": models.MODELS[model.name][1],
        "settings": models.INFERENCE,
    }
    folder = root / model.name / row["id"] / task
    wordings = ("A", "B") if task == "CPS" else ("A",)
    forms = prompts.VARIANTS if task == "CPS" else ("plain",)
    answers = {}
    with locked(folder / "lock"):
        for wording in wordings:
            question = prompts.scene_prompt(row, wording, task)
            reply = cached_call(
                folder / "calls",
                wording,
                info,
                model,
                image,
                question,
                partial(prompts.parse_scene, task=task),
            )
            cue = reply["parsed"]
            if cue is None or cue["priority"] == "undetermined":
                answers[wording] = None
                continue
            weights = {form: {} for form in forms}
            for priority, form, text in prompts.requests(row, menu, cue, task, forms):
                call = cached_call(
                    folder / "calls",
                    signature(text),
                    info,
                    model,
                    image,
                    text,
                    prompts.parse_weights,
                )
                result = extract_weights(call["raw_model_output"], model.name)
                weights[form][priority[0].upper()] = result["parsed"]
            answers[wording] = {"recommendation": cue["priority"][0].upper(), "weights": weights}
        atomic_json(folder / "answers.json", {"input": info, "answers": answers})
    return answers
