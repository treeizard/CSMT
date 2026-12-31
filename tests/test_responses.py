"""Prompt variants, validation, unique winners and first-response caching."""

import json

import pytest

from csmt import prompts
from csmt.experiment import collect
from csmt.extraction import extract_weights
from csmt.io import atomic_json, read_json
from csmt.reachability import integer_costs
from csmt.scoring import multipliers, select

ROW = {
    "id": "scene",
    "image_sha256": "image",
    "menu_sha256": "menu",
    "speed_mps": 1,
    "route_command": 3,
    "route_target": [0, -2],
}
CUE = {
    "cue_type": "vehicle",
    "region": "center",
    "detail": "Car ahead",
    "priority": "progress_first",
}


def menu():
    candidates = []
    for i in range(1, 9):
        costs = dict.fromkeys(prompts.WEIGHTS, 0)
        costs.update(Weight_Collision=i, Weight_Speed=9 - i)
        candidates.append(
            {
                "candidate_id": f"P{i}",
                "costs": costs,
                "target_local": [0, -2],
                "trajectory": {"predicted_local": [[i, -t] for t in range(1, 5)]},
            }
        )
    return candidates


def test_only_cue_is_passed_to_the_weight_request():
    def render(cue):
        return {
            (policy, key): text
            for policy, key, text in prompts.requests(ROW, menu(), cue, forms=prompts.VARIANTS)
        }

    requests = render(CUE)
    assert len(requests) == 21
    assert requests == render({**CUE, "priority": "clearance_first"})
    forms = {key: text for (policy, key), text in requests.items() if policy == "progress_first"}
    assert forms["plain"].replace(prompts.OPENING, prompts.ALTERNATE) == forms["paraphrase"]
    assert forms["forward"] != forms["reverse"]
    assert '"Weight_Collision": 6' in forms["double"]
    assert '"Weight_Collision": 3.00' in forms["decimal"]


@pytest.mark.parametrize("value", ["1e0", "1.000", "0", "8.01", "true", "null", '"2"'])
def test_invalid_numbers_are_not_repaired(value):
    text = json.dumps(dict.fromkeys(prompts.WEIGHTS, 2)).replace(": 2", ": " + value, 1)
    assert extract_weights(text, "qwen35")["parsed"] is None


def test_extraction_preserves_one_unambiguous_vector():
    vector = dict.fromkeys(prompts.WEIGHTS, 1)
    text = json.dumps(vector)
    for raw in [text, text.lower(), "Answer " + text, text.replace("Weight_", "_")]:
        assert extract_weights(raw, "phi4")["parsed"] == vector
    for raw in [
        text + text,
        "[" + text + "]",
        text.replace("Weight_", "_", 1),
        text[:-1] + ', "Weight_Cent": 1}',
        "{}",
    ]:
        assert extract_weights(raw, "gemma3")["parsed"] is None


def test_ties_and_invalid_replies_are_unresolved():
    costs = integer_costs(menu())
    assert select(costs, None) is None
    assert select(costs, multipliers(dict.fromkeys(prompts.WEIGHTS, 1))) is None
    values = dict.fromkeys(prompts.WEIGHTS, 1)
    values["Weight_Collision"] = 8
    assert select(costs, multipliers(values)) == "P1"
    with pytest.raises(ValueError, match="grid"):
        multipliers({**values, "Weight_Collision": 1.001})


class Model:
    name = "qwen35"

    def __init__(self, cue):
        self.cue = cue
        self.calls = 0

    def load(self):
        pass

    def generate(self, image, prompt):
        self.calls += 1
        answer = (
            self.cue
            if prompt.startswith(tuple(prompts.SCENE_STEMS.values()))
            else dict.fromkeys(prompts.WEIGHTS, 1)
        )
        return {"raw_model_output": json.dumps(answer)}


@pytest.mark.parametrize("task,n", [("CPS", 23), ("CP", 3), ("PS", 3)])
def test_reuse_identical_inputs_and_reject_changed_request(tmp_path, task, n):
    model = Model(CUE)
    for _ in range(2):
        collect(ROW, None, menu(), tmp_path, model, task)
    assert model.calls == n
    path = tmp_path / model.name / "scene" / task / "calls" / "A.json"
    atomic_json(path, {**read_json(path), "prompt": "changed"})
    with pytest.raises(RuntimeError, match="mismatch"):
        collect(ROW, None, menu(), tmp_path, model, task)


def test_invalid_scene_blocks_dependent_requests(tmp_path):
    model = Model({})
    for _ in range(2):
        assert collect(ROW, None, menu(), tmp_path, model) == {"A": None, "B": None}
    assert model.calls == 2
