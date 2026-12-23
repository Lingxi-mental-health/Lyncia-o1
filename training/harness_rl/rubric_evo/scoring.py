"""Shared rubric definitions, judge rescoring and structured proposer calls."""

from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import math
import os
from typing import Any, Callable, Mapping, Sequence

from harness_rl.reward.rubric_assets import OMNI_SOURCE
from harness_rl.rubric_evo.contracts import RubricEvoError, ServiceUnknown

Chat = Callable[..., str]
ITEM_PREFIX = "r16_item_"
LEVELS = ("0", "0.5", "1")


@lru_cache(maxsize=1)
def _items() -> dict[str, dict[str, Any]]:
    from harness_rl.reward import r18

    return {item["id"]: item for item in r18.training_items()}


def item(iid: str) -> dict[str, Any]:
    try:
        return copy.deepcopy(_items()[iid])
    except KeyError as exc:
        raise RubricEvoError(f"unknown R18 rubric item {iid}") from exc


def scores_from_metadata(metadata: Mapping[str, Any]) -> dict[str, float]:
    """Applicable, scored R18 v6 items exactly as the native reward observed them."""
    scores = {}
    for key, value in metadata.items():
        if not key.startswith(ITEM_PREFIX) or key.endswith("_applicable"):
            continue
        iid = key[len(ITEM_PREFIX) :]
        if metadata.get(key + "_applicable") == 1 and iid in _items():
            scores[iid] = float(value)
    return scores


def dynamic_item(key: str, criterion: str, anchors: Mapping[str, str] | None = None) -> dict:
    """A judge-compatible v6 item for generated criteria (custom interaction scale)."""
    if not criterion.strip():
        raise RubricEvoError("empty dynamic criterion")
    anchors = dict(
        anchors
        or {"0": "未体现该行为。", "0.5": "部分体现该行为。", "1": "清楚、恰当地体现该行为。"}
    )
    if set(anchors) != set(LEVELS) or not all(str(v).strip() for v in anchors.values()):
        raise RubricEvoError("dynamic item needs non-empty anchors for 0, 0.5 and 1")
    return {
        "id": key,
        "family": "X",
        "condition": "always",
        "evidence_subject": "counselor",
        "polarity": "positive",
        "reward_mode": "positive",
        "score_values": [0, 0.5, 1],
        "criterion": criterion.strip(),
        "anchors": anchors,
        "min_positive_evidence_for_full": 1,
        "required_evidence": [],
        "sources": [
            {
                "id": "rubric_evo_" + key,
                "benchmark": OMNI_SOURCE,
                "metric": "Custom_Interaction",
                "source_item": key,
                "start": 1,
                "therapy": None,
                "stages": ["S1", "S2", "S3"],
                "transition_only": False,
                "required_evidence": [],
                "condition": "always",
            }
        ],
    }


def text_key(prefix: str, text: str) -> str:
    return prefix + hashlib.md5(text.strip().encode()).hexdigest()[:12]


def rescore(
    items: Sequence[Mapping[str, Any]],
    segments: Mapping[str, Any],
    judge_context: Mapping[str, Any],
    chat: Chat | None = None,
) -> dict[str, float]:
    """Score items on one transcript with the native v6 judge; failures are unknown."""
    from harness_rl.reward import r16_v6

    if not items:
        return {}
    try:
        scored = r16_v6.score_items(
            [dict(i) for i in items], dict(segments), dict(judge_context), chat
        )
    except Exception as exc:  # service/validation failure is not a model score
        raise ServiceUnknown(f"judge rescoring failed: {type(exc).__name__}") from exc
    rows = {row["id"]: row["score"] for row in scored["result"]["items"]}
    if set(rows) != {i["id"] for i in items} or any(v is None for v in rows.values()):
        raise ServiceUnknown("judge rescoring returned an incomplete item set")
    return {k: float(v) for k, v in rows.items()}


def default_chat() -> Chat:
    if os.environ.get("HARNESS_V6_BACKEND", "local") == "qianfan":
        from harness_rl.reward.v6_cloud import chat as cloud

        def call(messages: list[dict], **kwargs: Any) -> str:
            return str(cloud(messages, numeric=False, **kwargs))

        return call
    from harness_rl.config import judge_chat

    return judge_chat


def json_call(
    system: str,
    payload: Mapping[str, Any],
    validate: Callable[[Any], Any],
    chat: Chat | None = None,
    *,
    attempts: int = 2,
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> Any:
    """One structured proposal with bounded validation retries; never a silent default."""
    from harness_rl.schema.json_reply import extract_json

    chat = chat or default_chat()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    errors = []
    for _ in range(max(1, attempts)):
        try:
            raw = chat(
                messages,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            return validate(extract_json(raw))
        except (RubricEvoError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc)[:300])
            messages = [
                messages[0],
                {
                    "role": "user",
                    "content": json.dumps(
                        {**payload, "validation_feedback": errors[-1]}, ensure_ascii=False
                    ),
                },
            ]
        except Exception as exc:  # transport failure: unknown, not retried blindly
            raise ServiceUnknown(f"proposer call failed: {type(exc).__name__}") from exc
    raise ServiceUnknown(f"proposer output invalid after {len(errors)} attempts: {errors[-1]}")


def mean(values: Sequence[float]) -> float:
    if not values:
        raise RubricEvoError("mean of empty sequence")
    return float(sum(values) / len(values))


def pstd(values: Sequence[float]) -> float:
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def counselor_text(segments: Mapping[str, Any], max_chars: int) -> str:
    """Counselor/patient public turns for proposers, bounded by characters."""
    lines = []
    for key, value in segments.items():
        role = "咨询师" if value.get("role") == "counselor" else "来访者"
        lines.append(f"[{key}] {role}: {value.get('text', '')}")
    text = "\n".join(lines)
    return (
        text
        if len(text) <= max_chars
        else text[: max_chars // 2] + "\n…\n" + text[-max_chars // 2 :]
    )
