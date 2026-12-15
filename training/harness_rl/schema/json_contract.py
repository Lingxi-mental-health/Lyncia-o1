"""JSON-object wire requests with the original schema enforced locally."""

from __future__ import annotations

import json
import copy
import threading
from typing import Any, Mapping, NoReturn, Sequence

import jsonschema

from harness_rl.schema.json_reply import _unique

# Older deployed jsonschema builds share a mutable meta-schema resolver. Concurrent
# check_schema calls can race its scope stack and try to fetch built-in refs online.
_SCHEMA_CHECK_LOCK = threading.RLock()


class JudgmentValidationError(ValueError):
    """Closed diagnostic metadata, without copying model-produced text."""

    def __init__(self, rule: str, **details: Any) -> None:
        super().__init__(rule)
        self.feedback = dict(kind="judgment_contract", rule=rule, **details)


def cloud_text_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Retain bounds while removing only the legacy nonblank grammar restriction."""
    result = copy.deepcopy(dict(schema))

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            pattern = node.get("pattern", "")
            if isinstance(pattern, str) and pattern.startswith("^[A-Za-z0-9一-鿿]"):
                # Only the exact bounded nonblank helper, not arbitrary business patterns.
                limit = node.get("maxLength")
                expected = (
                    r'^[A-Za-z0-9一-鿿][^\x00-\x1F"\\]{0,' + str(limit - 1) + "}$"
                    if type(limit) is int
                    else None
                )
                if pattern == expected:
                    node["pattern"] = r"\S"
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(result)
    return result


def prepare_request(
    messages: Sequence[Mapping[str, Any]],
    response_format: Mapping[str, Any],
    *,
    cloud_text: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Keep evaluation data intact; place format instructions in the system role."""
    kind = response_format.get("type")
    if kind not in {"json_object", "json_schema"}:
        raise ValueError("structured chat requires a JSON object contract")
    schema = response_format["json_schema"]["schema"] if kind == "json_schema" else None
    if schema is not None and cloud_text:
        schema = cloud_text_schema(schema)
    instruction = (
        "Output format requirement, not evaluation data. Return exactly one complete JSON object."
    )
    if schema is not None:
        with _SCHEMA_CHECK_LOCK:
            jsonschema.Draft202012Validator.check_schema(schema)
        instruction += " Match this JSON Schema: " + json.dumps(
            schema, ensure_ascii=False, separators=(",", ":")
        )
    copied = [dict(message) for message in messages]
    for message in copied:
        if message["role"] == "system":
            message["content"] += "\n" + instruction
            break
    else:
        copied.insert(0, {"role": "system", "content": instruction})
    return copied, schema


def _reject_constant(value: str) -> NoReturn:
    raise ValueError("non-finite constants are not JSON")


def _relevant_errors(error: jsonschema.ValidationError) -> list[jsonschema.ValidationError]:
    """Do not recommend a different finding because an unrelated anyOf branch failed."""
    if error.validator not in {"anyOf", "oneOf"} or not error.context:
        return [error]
    branches = error.schema[error.validator]
    candidates = set(range(len(branches)))
    if isinstance(error.instance, dict):
        for index, branch in enumerate(branches):
            for key, rule in branch.get("properties", {}).items():
                if (
                    key in error.instance
                    and "enum" in rule
                    and error.instance[key] not in rule["enum"]
                ):
                    candidates.discard(index)
    selected = [
        child for child in error.context if not candidates or child.schema_path[0] in candidates
    ]
    return [leaf for child in selected for leaf in _relevant_errors(child)]


def validation_feedback(error: ValueError) -> dict[str, Any]:
    """Describe only validation rules, never the rejected response or its values."""
    if isinstance(error, JudgmentValidationError):
        return error.feedback
    cause = error.__cause__
    if isinstance(cause, jsonschema.ValidationError):
        errors = _relevant_errors(cause)
        rules = []
        for item in errors[:12]:
            rule = {"rule": item.validator, "path": list(item.absolute_path)}
            if type(item.validator_value) is int:
                rule["limit"] = item.validator_value
            if item.validator == "enum":
                rule["allowed_values"] = item.validator_value
            if item.validator in {"additionalProperties", "required"}:
                rule["allowed_fields"] = list(item.schema.get("properties", {}))
            if rule not in rules:
                rules.append(rule)
        return {"kind": "schema", "rules": rules}
    if isinstance(error, json.JSONDecodeError) or isinstance(cause, json.JSONDecodeError):
        return {"kind": "json_object_syntax"}
    return {"kind": "validation", "rule": "response_contract"}


def regeneration_request(
    messages: Sequence[Mapping[str, Any]], feedback: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Keep the same evaluation target; request a fresh valid response once."""
    instruction = (
        "The previous response failed local format validation. Re-evaluate the SAME input "
        "under the SAME rubric and return a complete JSON object. Do not invent or omit "
        "fields or evidence. Follow the schema enums, allowed IDs and array bounds. "
        "Close every object and array. validation_feedback="
        + json.dumps(feedback, ensure_ascii=False, separators=(",", ":"))
    )
    copied = [dict(message) for message in messages]
    for message in copied:
        if message["role"] == "system":
            message["content"] += "\n" + instruction
            break
    else:
        copied.insert(0, {"role": "system", "content": instruction})
    return copied


def validate_response(raw: str, schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """Reject malformed or schema-invalid output without repairing or trimming it."""
    try:
        value = json.loads(raw, object_pairs_hook=_unique, parse_constant=_reject_constant)
        if not isinstance(value, dict):
            raise ValueError("structured response must be an object")
        if schema is not None:
            jsonschema.Draft202012Validator(schema).validate(value)
    except (ValueError, TypeError, jsonschema.ValidationError) as exc:
        raise ValueError("structured response violates JSON object/schema contract") from exc
    return value
