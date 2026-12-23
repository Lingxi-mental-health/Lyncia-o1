"""Deterministic case splits and complete-round SFT context clipping."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import random
from typing import Any


def split_cases(case_ids: Sequence[str], seed: int = 42) -> dict[str, list[str]]:
    """Split a 35-case stratum before expanding any sessions or turns."""
    if len(case_ids) != 35 or len(set(case_ids)) != 35:
        raise ValueError("each stratum must contain exactly 35 unique cases")
    ordered = sorted(case_ids)
    validation = set(random.Random(seed).sample(ordered, 4))
    return {
        "train": [case for case in ordered if case not in validation],
        "eval": [case for case in ordered if case in validation],
    }


def validate_messages(messages: list[dict[str, Any]]) -> None:
    """Reject unsupported role layouts and supervision before tokenization."""
    if len(messages) < 3 or len(messages) % 2 != 1:
        raise ValueError("expected system followed by complete user/assistant rounds")
    for index, message in enumerate(messages):
        expected = "system" if index == 0 else ("user" if index % 2 else "assistant")
        if message.get("role") != expected:
            raise ValueError(f"invalid role at message {index}; expected {expected}")
        if not isinstance(message.get("content"), str) or not message["content"]:
            raise ValueError(f"empty/non-text content at message {index}")
        if message.get("learn", False) is not (index == len(messages) - 1):
            raise ValueError(f"invalid supervision at message {index}")


def clip_rounds(
    messages: list[dict[str, Any]],
    count: Callable[[list[dict[str, Any]]], int],
    limit: int = 16384,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Remove earliest whole rounds; never mutate system or target messages."""
    validate_messages(messages)
    if limit <= 0:
        raise ValueError("token limit must be positive")
    before = count(messages)
    clipped, removed, after = messages, 0, before
    while after > limit and len(clipped) > 3:
        removed += 1
        clipped = [messages[0], *messages[1 + 2 * removed :]]
        after = count(clipped)
    if after > limit:
        raise ValueError(f"minimum context exceeds limit: tokens={after}, limit={limit}")
    return clipped, removed, before, after
