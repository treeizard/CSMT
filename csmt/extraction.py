"""Separate a usable weight vector from compliance with the answer format."""

import re

from .io import unwrap_reply
from .prompts import WEIGHTS, parse_weights

KEYS = {key.lower(): key for key in WEIGHTS}
SHORT_KEYS = {key.removeprefix("Weight").lower(): key for key in WEIGHTS}
FIELD = re.compile(r'"([A-Za-z_]+)"(?=\s*:)')


def embedded_weights(text):
    """Read one flat object without selecting answers or rewriting any value."""
    if not isinstance(text, str) or text.count("{") != 1 or text.count("}") != 1:
        raise ValueError("Expected exactly one flat JSON object")
    start, end = text.index("{"), text.index("}") + 1
    before, after = text[:start], text[end:]
    if (
        start >= end
        or before.count("[") != before.count("]")
        or after.count("[") != after.count("]")
    ):
        raise ValueError("Malformed object or enclosing array")
    # Accept the shortened _Collision etc. convention only as a complete
    # seven-key set. Never infer a key from its position or mix conventions.
    # Preserve every number lexeme and key occurrence for strict validation.
    obj = text[start:end]
    names = [name.lower() for name in FIELD.findall(obj)]
    shortened = len(names) == len(WEIGHTS) and set(names) == SHORT_KEYS.keys()
    mapping = SHORT_KEYS if shortened else KEYS
    canonical = FIELD.sub(lambda m: '"' + mapping.get(m[1].lower(), m[1]) + '"', obj)
    kind = "short_keys" if shortened else "key_case" if canonical != obj else "embedded"
    return parse_weights(canonical), kind


def extract_weights(raw, model):
    """Distinguish exact JSON from a recoverable vector in a single object."""
    text, wrapper = unwrap_reply(raw, model)
    result = {
        "strict_plain_json": False,
        "transport_wrapper": wrapper,
        "format_accepted": False,
        "extraction": "invalid",
        "status": "invalid",
        "parsed": None,
    }
    try:
        weights = parse_weights(text)
    except (TypeError, ValueError) as error:
        result["format_error"] = str(error)
        try:
            weights, kind = embedded_weights(text)
        except (TypeError, ValueError) as problem:
            result["error"] = str(problem)
            return result
        result["extraction"] = kind
    else:
        result.update(
            strict_plain_json=wrapper is None,
            format_accepted=True,
            extraction="wrapped" if wrapper else "plain",
        )
    result.update(status="valid", parsed=weights)
    return result
