"""Bound DR Tulu proposal inputs without dropping candidates or changing judge data."""

from __future__ import annotations

import json
import os
from typing import Any

from harness_rl.reward.v6_budget import configured_budget
from harness_rl.rubric_evo.contracts import ServiceUnknown
from harness_rl.schema.json_contract import prepare_request
from harness_rl.util.v6_quota import reservation_tokens

OUTPUT_TOKENS = 4096
# Covers json_call's 300-character feedback, including JSON escaping, plus the
# cloud transport's format regeneration instruction. Neither retry adds responses.
RETRY_RESERVE = 4096
MIN_RESPONSE_CHARS = 64


def bound_proposer_input(
    system: str, payload: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Preserve fitting requests; otherwise uniformly bound all candidate excerpts.

    Only the cloud backend uses this UTF-8 application cap. Shared context and
    active criteria remain intact; impossible inputs fail before a service call.
    """
    if os.environ.get("HARNESS_V6_BACKEND", "local") != "qianfan":
        return payload, {"budget_applied": False}
    limit = configured_budget().context_limit
    response_format = {"type": "json_object"}

    def reserved(candidate: dict[str, Any]) -> int:
        messages, _ = prepare_request(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(candidate, ensure_ascii=False)},
            ],
            response_format,
        )
        return reservation_tokens(messages, OUTPUT_TOKENS, response_format)

    responses = payload["responses"]
    before = reserved(payload)
    result = payload
    if before + RETRY_RESERVE >= limit:

        def clipped(chars: int) -> dict[str, Any]:
            rows = []
            for row in responses:
                text = row["transcript"]
                if len(text) > chars:
                    text = text[: chars // 2] + "\n…\n" + text[-(chars - chars // 2) :]
                rows.append({**row, "transcript": text})
            return {**payload, "responses": rows}

        low, high = MIN_RESPONSE_CHARS, max(len(row["transcript"]) for row in responses)
        result = clipped(low)
        if reserved(result) + RETRY_RESERVE >= limit:
            raise ServiceUnknown("DR Tulu shared input exceeds proposer context budget")
        while low < high:
            middle = (low + high + 1) // 2
            candidate = clipped(middle)
            if reserved(candidate) + RETRY_RESERVE < limit:
                low, result = middle, candidate
            else:
                high = middle - 1
    return result, {
        "budget_applied": True,
        "context_limit": limit,
        "retry_reserve": RETRY_RESERVE,
        "reserved_before": before,
        "reserved_after": reserved(result),
        "truncated_responses": sum(
            a["transcript"] != b["transcript"] for a, b in zip(responses, result["responses"])
        ),
        "response_chars": [len(row["transcript"]) for row in result["responses"]],
    }
