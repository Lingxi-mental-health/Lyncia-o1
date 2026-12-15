"""Decode a framed model JSON object without greedy brace matching."""

from __future__ import annotations
import json
import re
from typing import Any, Callable

_REPAIR_SYSTEM = (
    "你是一个 JSON 修复器。保持原有字段和内容不变，只输出修复后的合法 JSON，不输出其他内容。"
)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("model reply contains a duplicate JSON key")
        result[key] = value
    return result


def extract_json(text: str, chat: Callable[..., str] | None = None) -> dict[str, Any]:
    """Decode the first object after optional reasoning/fences; reject duplicate keys.

    One explicit repair call is allowed for malformed JSON. Errors contain no
    raw model text, which can include private reasoning or patient records.
    """
    clean = (text or "").strip()
    if clean.startswith("<think>"):
        framing = re.match(r"<think>.*?</think>\s*", clean, flags=re.S)
        if framing is None:
            raise ValueError("model reply has an incomplete reasoning envelope")
        clean = clean[framing.end() :]
    start = clean.find("{")
    if start < 0:
        raise ValueError("model reply contains no JSON object")
    try:
        value, _ = json.JSONDecoder(object_pairs_hook=_unique).raw_decode(clean[start:])
    except json.JSONDecodeError:
        if chat is None:
            raise
        fixed = chat(
            [
                {"role": "system", "content": _REPAIR_SYSTEM},
                {"role": "user", "content": clean[start:]},
            ]
        )
        return extract_json(fixed)
    if not isinstance(value, dict):
        raise ValueError("model reply must be a JSON object")
    return value
