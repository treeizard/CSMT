"""Cache the first reply to each request and resume interrupted calls."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def now():
    return datetime.now(UTC).isoformat()


def signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def unwrap_reply(raw, model):
    if not isinstance(raw, str):
        return raw, None
    text = raw.strip()
    wrappers = []
    first, newline, rest = text.partition("\n")
    if model == "qwen-drive" and newline and first.strip() == "</think>":
        text = rest.strip()
        wrappers.append("leading_think_close")
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].strip() in {"```json", "```"} and lines[-1].strip() == "```":
        wrappers.append("markdown_json" if lines[0].strip() == "```json" else "markdown")
        text = "\n".join(lines[1:-1])
    return text, "+".join(wrappers) or None


def parse_reply(raw, model, parse):
    text, wrapper = unwrap_reply(raw, model)
    return parse(text), wrapper is None, wrapper


def cached_call(folder, label, info, model, image, prompt, parse):
    path = folder / (label + ".json")
    request_hash = signature({"input": info, "label": label, "prompt": prompt})
    record = read_json(path) if path.exists() else None
    history = []
    if record is not None:
        if (
            record["request_sha256"] != request_hash
            or record["call_id"] != request_hash
            or record["prompt"] != prompt
        ):
            raise RuntimeError(
                f"Stored request mismatch: {path}. Use a different output directory."
            )
        if record["status"] in ("valid", "invalid"):
            return record
        if record["status"] in ("started", "error", "infrastructure_error"):
            if "raw_model_output" in record:
                raise RuntimeError(f"Inspect incomplete saved reply in {path}")
            history = list(record.get("previous_attempts", []))
            history.append(
                {
                    "started_utc": record["started_utc"],
                    "finished_utc": record.get("finished_utc"),
                    "status": "interrupted"
                    if record["status"] == "started"
                    else "infrastructure_error",
                    "error": record.get("error", "No model response was durably recorded"),
                }
            )
            record = None
        elif record["status"] != "generated":
            raise RuntimeError(f"Unknown cached attempt state in {path}")
    if record is None:
        record = {
            **info,
            "call_id": request_hash,
            "label": label,
            "request_sha256": request_hash,
            "prompt": prompt,
            "status": "started",
            "started_utc": now(),
            "parsed": None,
            "attempt": 1 + len(history),
            "previous_attempts": history,
        }
        atomic_json(path, record)
        try:
            model.load()
            record.update(model.generate(image, prompt))
        except Exception as error:
            record.update(
                status="infrastructure_error",
                error=type(error).__name__,
                finished_utc=now(),
            )
            atomic_json(path, record)
            raise
        record.update(status="generated", finished_utc=now())
        atomic_json(path, record)
    raw = record["raw_model_output"]
    try:
        parsed, strict, wrapper = parse_reply(raw, info["model"], parse)
        record.update(
            parsed=parsed, strict_plain_json=strict, transport_wrapper=wrapper, status="valid"
        )
    except (TypeError, ValueError) as error:
        _, wrapper = unwrap_reply(raw, info["model"])
        record.update(
            status="invalid", strict_plain_json=False, transport_wrapper=wrapper, error=str(error)
        )
    atomic_json(path, record)
    return record
