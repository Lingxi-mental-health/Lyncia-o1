"""Explicit, bounded inference configuration shared by both HTTP applications."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException

_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


@dataclass(frozen=True)
class ArchiveSettings:
    endpoint: str
    model: str
    api_key: str
    timeout: float

    @classmethod
    def from_env(cls) -> ArchiveSettings:
        """Read one consistent request configuration; never use a cluster default."""
        endpoint = os.environ.get("HARNESS_CHAT_BASE_URL", "").rstrip("/")
        model = os.environ.get("HARNESS_CHAT_MODEL", "qwen3-omni").strip()
        try:
            parsed = urlsplit(endpoint)
            parsed.port  # Validate malformed/non-numeric ports as configuration errors.
        except ValueError as exc:
            raise HTTPException(503, "Invalid archive inference endpoint") from exc
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or not model
        ):
            raise HTTPException(503, "Archive inference endpoint must be explicitly configured")
        try:
            timeout = float(os.environ.get("HARNESS_CHAT_TIMEOUT", "60"))
            if not math.isfinite(timeout) or not 0 < timeout <= 300:
                raise ValueError("timeout outside range")
        except ValueError as exc:
            raise HTTPException(503, "Invalid archive inference timeout") from exc
        return cls(endpoint, model, os.environ.get("HARNESS_CHAT_API_KEY", ""), timeout)


def archive_chat(messages: list[dict]) -> str:
    """Call the configured archive model; expose no raw upstream errors."""
    settings = ArchiveSettings.from_env()
    headers = {"Authorization": "Bearer " + settings.api_key} if settings.api_key else {}
    try:
        with httpx.Client(trust_env=False, timeout=settings.timeout) as client:
            response = client.post(
                settings.endpoint + "/chat/completions",
                headers=headers,
                json={
                    "model": settings.model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 2048,
                },
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty archive completion")
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Archive inference timed out") from exc
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(502, "Archive inference returned an invalid response") from exc
    return _THINK_RE.sub("", content)
