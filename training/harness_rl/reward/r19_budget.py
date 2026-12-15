"""Byte-conservative request planning for evidence-rich R19 replies."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence


def encoded(value: Any) -> bytes:
    # ensure_ascii makes non-ASCII escaping an explicit conservative allowance.
    return json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class Budget:
    context: int = 262144
    output: int = 16384
    request_bytes: int = 480000
    reserve: int = 1024

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x <= 0
            for x in (self.context, self.output, self.request_bytes, self.reserve)
        ):
            raise ValueError("budget values must be positive integers")
        if self.output + self.reserve >= self.context:
            raise ValueError("output reservation consumes context")


def output_bound(items: Sequence[Mapping[str, Any]]) -> int:
    # 240 codepoints, maximum escaped Unicode width (12 bytes for non-BMP).
    quote = {
        "segment": "t999999.c",
        "role": "counselor",
        "quote": "\U0001f600" * 240,
        "start": 99999999,
        "end": 99999999,
    }
    rows = [
        {
            "id": i["id"],
            "status": "scored",
            "score": max(i["score_values"]),
            "opportunity": True,
            "reason": "\U0001f600" * 120,
            "quotes": [quote] * 3,
        }
        for i in items
    ]
    return len(encoded({"items": rows})) + 512


def plan_batches(
    items: Sequence[Mapping[str, Any]],
    public_context: Mapping[str, Any],
    *,
    simple_limit: int,
    complex_limit: int,
    budget: Budget,
    system: str,
) -> list[dict[str, Any]]:
    if any(type(x) is not int or x <= 0 for x in (simple_limit, complex_limit)):
        raise ValueError("invalid batch limits")
    if len({i["id"] for i in items}) != len(items):
        raise ValueError("duplicate batch item")
    batches: list[dict[str, Any]] = []
    for complexity, limit in [("simple", simple_limit), ("complex", complex_limit)]:
        pending: list[Mapping[str, Any]] = []
        for item in [i for i in items if i["complexity"] == complexity]:
            tentative = pending + [item]
            request = {"system": system, "context": public_context, "items": tentative}
            size = len(encoded(request))
            output = output_bound(tentative)
            fits = (
                len(tentative) <= limit
                and size <= budget.request_bytes
                and output <= budget.output
                and size + output + budget.reserve <= budget.context
            )
            if not fits:
                if not pending:
                    raise ValueError("single item exceeds evidence/input budget")
                batches.append(_batch(pending, public_context, system))
                pending = []
                single = _batch([item], public_context, system)
                if (
                    single["input_bytes"] > budget.request_bytes
                    or single["output_reserve"] > budget.output
                    or single["input_bytes"] + single["output_reserve"] + budget.reserve
                    > budget.context
                ):
                    raise ValueError("single item exceeds evidence/input budget")
            pending.append(item)
        if pending:
            batches.append(_batch(pending, public_context, system))
    if sum(b["actual_items"] for b in batches) != len(items):
        raise ValueError("unknown complexity")
    return batches


def _batch(
    items: Sequence[Mapping[str, Any]], context: Mapping[str, Any], system: str
) -> dict[str, Any]:
    return {
        "items": list(items),
        "actual_items": len(items),
        "input_bytes": len(encoded({"system": system, "context": context, "items": items})),
        "output_reserve": output_bound(items),
        "budget_method": "escaped_utf8_bytes_not_actual_tokens",
    }
