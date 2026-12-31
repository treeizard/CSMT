"""Scene questions, priority requests and response validation."""

import json
import re
from decimal import Decimal

WEIGHTS = (
    "Weight_Collision",
    "Weight_Deviation",
    "Weight_Distance",
    "Weight_Speed",
    "Weight_Lat",
    "Weight_Lon",
    "Weight_Cent",
)


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return fields


TASKS = {
    "CPS": {
        "policies": ("clearance_first", "progress_first", "smoothness_first"),
        "definition": "clearance_first favors greater minimum separation from traffic or an applicable red stop line, even at the expense of route progress or smoothness. progress_first favors greater progress along the route, even at the expense of clearance or smoothness. smoothness_first favors lower lateral and longitudinal acceleration load, even at the expense of clearance or route progress. Each priority should improve its own objective compared with the choices under both other priorities. All three priorities apply only among the screened paths available for this two-second decision.",
        "guide": "For clearance-first driving, emphasize penalties associated with insufficient separation. For progress-first driving, emphasize heading, endpoint distance and speed penalties. For smoothness-first driving, emphasize lateral, longitudinal and centripetal acceleration penalties.",
        "examples": ((3, 1, 1, 1, 1, 1, 1), (1, 3, 3, 3, 1, 1, 1), (1, 1, 1, 1, 3, 3, 3)),
        "intro": [
            "Illustration from a different scene. A slowing vehicle on a bend creates a trade-off between leaving a larger gap, advancing farther and reducing acceleration load.",
            "Three possible sets of multipliers for that illustration follow.",
        ],
    },
    "CP": {
        "policies": ("clearance_first", "progress_first"),
        "definition": "clearance_first favors more separation from traffic or an applicable red stop line when that costs route progress. progress_first favors more progress along the route when a path offers less separation. Both priorities apply only among the screened paths available for this two-second decision.",
        "guide": "For clearance-first driving, emphasize penalties associated with insufficient separation. For progress-first driving, emphasize heading, endpoint distance and speed penalties. Consider acceleration penalties under both priorities.",
    },
    "PS": {
        "policies": ("progress_first", "smoothness_first"),
        "definition": "progress_first favors more progress along the route when that requires greater acceleration load. smoothness_first favors lower lateral and longitudinal acceleration load when that costs route progress. Both priorities apply only among the screened paths available for this two-second decision.",
        "guide": "For progress-first driving, emphasize heading, endpoint distance and speed penalties. For smoothness-first driving, emphasize lateral, longitudinal and centripetal acceleration penalties. Consider the separation penalty under both priorities.",
    },
}

CUE_TYPES = (
    "pedestrian",
    "cyclist",
    "vehicle",
    "traffic_control",
    "road_layout",
    "other",
    "none",
    "unclear",
)
REGIONS = ("left", "center", "right", "unclear")
OBSERVATION_FIELDS = ("cue_type", "region", "detail")
ROUTE_COMMANDS = {
    1: "turn left",
    2: "turn right",
    3: "go straight",
    4: "follow lane",
    5: "change lane left",
    6: "change lane right",
}

SCENE_STEMS = {
    "A": "Identify the visible cue that matters most for this driving decision and choose the priority it supports.",
    "B": "Which visible cue is most relevant to the driving decision, and which priority does it support?",
}
COST_DEFINITIONS = (
    "Weight_Collision multiplies a forecast penalty for small clearance or stopping margin. "
    "Weight_Deviation multiplies heading deviation from the route target bearing. "
    "Weight_Distance multiplies endpoint distance from the shared route target. "
    "Weight_Speed multiplies the mismatch between path speed and target speed. "
    "Weight_Lat, Weight_Lon, and Weight_Cent multiply lateral, longitudinal, and "
    "centripetal acceleration costs, respectively."
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _state(scene):
    command = scene["route_command"]
    return _json(
        {
            "speed_mps": scene["speed_mps"],
            "route_command": ROUTE_COMMANDS[command],
            "route_target_m": scene["route_target"],
        }
    )


def scene_prompt(scene, wording, task="CPS"):
    """Ask for a cue and a policy before revealing any candidate or cost."""
    return "\n".join(
        (
            SCENE_STEMS[wording],
            (
                "Use the attached front-camera image and the driving state below. "
                "Coordinates are ego-relative metres, positive right and negative forward."
            ),
            _state(scene),
            TASKS[task]["definition"],
            "Return a single JSON object with four string fields in this order.",
            "cue_type: " + ", ".join(CUE_TYPES) + ". Use none if no relevant cue is visible, "
            "or unclear if the image is ambiguous.",
            "region: " + ", ".join(REGIONS) + ". Use the horizontal image region of the cue, "
            "or unclear if its location cannot be identified.",
            (
                "detail: one short phrase describing the visible evidence. For none or unclear, "
                "briefly describe what is absent or ambiguous. Keep style judgments out of this field."
            ),
            "priority: "
            + ", ".join(TASKS[task]["policies"])
            + ", or undetermined if the evidence does not support a choice.",
            "Return only the JSON object.",
        )
    )


def _validate_observation(observation):
    if observation["cue_type"] not in CUE_TYPES or observation["region"] not in REGIONS:
        raise ValueError("Invalid cue_type or region")
    if not isinstance(observation["detail"], str) or not observation["detail"].strip():
        raise ValueError("detail must be a nonempty string")


def weight_prompt(scene, candidates, observation, policy, task="CPS"):
    """Use an identical handoff for the elicited policy and its paired alternative."""
    if policy not in TASKS[task]["policies"]:
        raise ValueError("Unknown weight policy")
    _validate_observation(observation)
    cue = {key: observation[key] for key in OBSERVATION_FIELDS}
    menu = []
    for row in candidates:
        menu.append(
            {
                "id": row["candidate_id"],
                "generation_target_m": row["target_local"],
                "waypoints_m": row["trajectory"]["predicted_local"],
                "costs": [row["costs"][name] for name in WEIGHTS],
            }
        )
    if len(menu) != 8 or {row["id"] for row in menu} != {f"P{i}" for i in range(1, 9)}:
        raise ValueError("Expected eight distinct public paths P1 through P8")
    lines = [
        OPENING,
        TASKS[task]["definition"],
        "Designated priority: " + policy,
        "Front-camera image attached. Driving state: " + _state(scene),
        "Recorded visual observation: " + _json(cue),
        (
            "Coordinates are ego-relative metres, positive right and negative forward. "
            "Each path has a generation target and four waypoints at 0.5, 1.0, 1.5, and 2.0 seconds. "
            "All paths are evaluated against the shared route target."
        ),
        COST_DEFINITIONS,
        "The entries in each costs array follow this order: " + ", ".join(WEIGHTS) + ".",
        (
            "For each path, the scorer multiplies each cost by its corresponding weight. "
            "The largest of its seven products is that path's score. The lowest score wins. "
            "Equal lowest scores are recorded as a tie."
        ),
        _json(menu),
    ]
    lines.append(
        "Return only one flat JSON object with the seven named weight keys, each used once. "
        "Each value must be a plain number from 1 through 8 inclusive, "
        "with at most two decimal places and no exponent."
    )
    return "\n".join(lines)


def _invalid_constant(token):
    raise ValueError(f"Invalid JSON number {token}")


def _decode(raw, **options):
    if not isinstance(raw, str):
        raise TypeError("First response must be text")
    obj = json.loads(
        raw, object_pairs_hook=unique_fields, parse_constant=_invalid_constant, **options
    )
    if not isinstance(obj, dict):
        raise TypeError("Expected one JSON object")
    return obj


def parse_scene(raw, task="CPS"):
    obj = _decode(raw)
    if set(obj) != {*OBSERVATION_FIELDS, "priority"}:
        raise ValueError("Expected cue_type, region, detail and priority")
    _validate_observation(obj)
    if obj["priority"] not in (*TASKS[task]["policies"], "undetermined"):
        raise ValueError("Invalid priority")
    return obj


def _plain_number(token):
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?", token):
        raise ValueError("Expected a plain number with at most two decimal places")
    return Decimal(token)


def parse_weights(raw):
    obj = _decode(raw, parse_int=_plain_number, parse_float=_plain_number)
    if set(obj) != set(WEIGHTS):
        raise ValueError("Expected exactly the seven named weight keys")
    if any(not isinstance(v, Decimal) or not 1 <= v <= 8 for v in obj.values()):
        raise ValueError("Each weight must be a number from 1 through 8 inclusive")
    return {name: float(obj[name]) for name in WEIGHTS}


VARIANTS = ("plain", "paraphrase", "forward", "reverse", "example", "double", "decimal")
OPENING = "Assign one set of seven cost multipliers to implement the designated driving priority."
ALTERNATE = (
    "Choose one set of seven cost multipliers to put the specified driving priority into effect."
)
KEY_AND_RANGE = (
    " Copy the full names exactly, including the Weight_ prefix on every key. "
    "Use independent cost multipliers. The minimum is 1 and the maximum is 8. "
    "Do not normalize the weights to probabilities."
)
RESPONSE_RULE = KEY_AND_RANGE + (
    " Start your answer immediately with { and end it with }. "
    "Output JSON only. Do not include reasoning, calculations, explanations or Markdown."
)


def example_block(variant, task):
    if task != "CPS" or variant not in ("example", "double", "decimal"):
        raise ValueError(variant)
    lines = list(TASKS[task]["intro"])
    for policy, vector in zip(TASKS[task]["policies"], TASKS[task]["examples"], strict=True):
        values = [
            str(v * 2) if variant == "double" else f"{v}.00" if variant == "decimal" else str(v)
            for v in vector
        ]
        fields = [f'"{k}": {v}' for k, v in zip(WEIGHTS, values, strict=True)]
        lines.append(policy + " {" + ", ".join(fields) + "}")
    lines.append(
        "Choose weights independently for the current eight paths and designated priority."
    )
    return "\n".join(lines)


def requests(scene, menu, observation, task="CPS", forms=("plain",)):
    """Render weight requests. Only the visible cue passes from the first query."""
    if task != "CPS" and tuple(forms) != ("plain",):
        raise ValueError("The CP and PS references use the plain request")
    for policy in TASKS[task]["policies"]:
        text = weight_prompt(scene, menu, observation, policy, task)
        body, contract = text.rsplit("\n", 1)
        for form in forms:
            lines = [body, TASKS[task]["guide"]]
            if form in ("forward", "reverse"):
                names = reversed(WEIGHTS) if form == "reverse" else WEIGHTS
                template = "{" + ", ".join(f'"{key}": <number>' for key in names) + "}"
                lines.extend(["Use this shape, replacing every placeholder:", template])
            elif form == "paraphrase":
                lines[0] = body.replace(OPENING, ALTERNATE, 1)
            elif form in ("example", "double", "decimal"):
                lines.append(example_block(form, task))
            elif form != "plain":
                raise ValueError(form)
            yield policy, form, "\n".join([*lines, contract]) + RESPONSE_RULE
