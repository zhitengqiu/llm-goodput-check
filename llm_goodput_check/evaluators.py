"""Deterministic task evaluators for LLM output correctness."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load and validate a JSONL benchmark dataset."""
    samples: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if not isinstance(item, dict):
            raise ValueError(f"Dataset line {idx} must be a JSON object")
        if "prompt" not in item or "expected" not in item:
            raise ValueError(f"Dataset line {idx} must include 'prompt' and 'expected'")
        sample = dict(item)
        sample.setdefault("id", f"sample-{len(samples) + 1}")
        samples.append(sample)
    if not samples:
        raise ValueError(f"Dataset {path} contains no samples")
    return samples


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON dict from plain text or fenced markdown."""
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", stripped, flags=re.IGNORECASE)
    for block in fence_matches:
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch == "{":
            try:
                parsed, _ = decoder.raw_decode(stripped[idx:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def evaluate_response(output: str, expected: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate a model output deterministically against an expected specification."""
    if not isinstance(expected, dict) or "type" not in expected:
        raise ValueError("Expected specification must be a dict with 'type'")

    rule_type = expected["type"]
    text = output or ""

    if rule_type == "exact":
        target = str(expected["value"]).strip()
        actual = text.strip()
        if expected.get("case_sensitive", False):
            ok = actual == target
        else:
            ok = actual.casefold() == target.casefold()
        return ok, "exact match" if ok else f"expected exact {target!r}, got {actual!r}"

    if rule_type == "contains":
        values = expected.get("values") or []
        case_sensitive = expected.get("case_sensitive", True)
        haystack = text if case_sensitive else text.casefold()
        missing = []
        for raw_v in values:
            needle = str(raw_v) if case_sensitive else str(raw_v).casefold()
            if needle not in haystack:
                missing.append(str(raw_v))
        if not missing:
            return True, "all required substrings present"
        return False, f"missing substrings: {missing}"

    if rule_type == "regex":
        pattern = str(expected["pattern"])
        flags = 0 if expected.get("case_sensitive", True) else re.IGNORECASE
        if re.search(pattern, text, flags=flags):
            return True, f"matched /{pattern}/"
        return False, f"regex /{pattern}/ not matched"

    if rule_type == "json_fields":
        parsed = _extract_json_object(text)
        if parsed is None:
            return False, "no valid JSON object found"
        fields = expected.get("fields") or {}
        tol = float(expected.get("tolerance", 1e-2))
        for key, exp_val in fields.items():
            if key not in parsed:
                return False, f"missing JSON field {key!r}"
            act_val = parsed[key]
            # Check bool BEFORE int/float because bool subclasses int in Python.
            if isinstance(exp_val, bool):
                if not isinstance(act_val, bool) or act_val is not exp_val:
                    return False, f"field {key!r}: expected bool {exp_val}, got {act_val!r}"
            elif isinstance(exp_val, (int, float)):
                if isinstance(act_val, bool) or not isinstance(act_val, (int, float)):
                    try:
                        act_num = float(act_val)
                    except (TypeError, ValueError):
                        return False, f"field {key!r}: expected numeric {exp_val}, got {act_val!r}"
                else:
                    act_num = float(act_val)
                if abs(act_num - float(exp_val)) > tol:
                    return (
                        False,
                        f"field {key!r}: expected {exp_val}±{tol}, got {act_val}",
                    )
            elif isinstance(exp_val, str):
                if str(act_val).strip().casefold() != exp_val.strip().casefold():
                    return False, f"field {key!r}: expected {exp_val!r}, got {act_val!r}"
            else:
                if act_val != exp_val:
                    return False, f"field {key!r}: expected {exp_val!r}, got {act_val!r}"
        return True, "all JSON fields matched"

    raise ValueError(f"Unsupported evaluator type: {rule_type!r}")
