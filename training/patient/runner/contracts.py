"""C1 validation. No service clients or training frameworks are imported here."""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any

PUBLIC_VERSION = "counselor.public/v1"
STATUSES = {"completed", "failed", "incomplete", "truncated"}
PRIVATE_MARKERS = re.compile(
    r"</?(?:think|assessment|client_state|emotion|skill|strategy|tool_call|end)(?:\s|>)",
    re.IGNORECASE,
)


class ContractError(ValueError):
    """An input cannot be used without changing its meaning."""


def fingerprint(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field}: expected nonblank text")
    return value


def require_int(value: Any, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{field}: expected integer >= {minimum}")
    return value


def fields(value: Any, required: set[str], optional: set[str], where: str) -> dict:
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected object")
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise ContractError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")
    return value


def public_text(value: Any, where: str = "content") -> str:
    text = require_text(value, where)
    if PRIVATE_MARKERS.search(text):
        raise ContractError(f"{where}: private reasoning or control marker in public speech")
    return text


def validate_public(bundle: Any, *, usable: bool = False) -> dict:
    """Validate ordered C1 without sorting, dropping fields or mutating its input.

    Session indices are zero-based; message indices are contiguous within a session.
    Noncompleted sessions are auditable but cannot enter training/evaluation by default.
    """
    fields(bundle, {"schema_version", "case_id", "course_id", "group_id", "profile_ref",
                    "profile_as_of", "provenance", "sessions"}, set(), "C1")
    if bundle["schema_version"] != PUBLIC_VERSION:
        raise ContractError("C1: unsupported schema_version")
    for key in ("case_id", "course_id", "group_id", "profile_ref", "profile_as_of"):
        require_text(bundle[key], key)
    provenance = fields(bundle["provenance"],
                        {"repo", "revision", "model", "config_hash", "source_hash", "tier"},
                        set(), "provenance")
    for key, value in provenance.items():
        require_text(value, f"provenance.{key}")
    for key in ("config_hash", "source_hash"):
        if not re.fullmatch(r"[0-9a-f]{64}", provenance[key]):
            raise ContractError(f"provenance.{key}: expected SHA-256")
    if not isinstance(bundle["sessions"], list) or not bundle["sessions"]:
        raise ContractError("C1: sessions must be a nonempty list")
    seen, previous = set(), -1
    for session in bundle["sessions"]:
        fields(session, {"session_id", "session_index", "status", "end_reason", "messages"},
               set(), "session")
        sid = require_text(session["session_id"], "session_id")
        index = require_int(session["session_index"], "session_index")
        if sid in seen or index <= previous:
            raise ContractError("C1: duplicate session ID or unordered session_index")
        seen.add(sid)
        previous = index
        if session["status"] not in STATUSES:
            raise ContractError("session.status: unsupported status")
        require_text(session["end_reason"], "end_reason")
        if usable and session["status"] != "completed":
            raise ContractError(f"session {sid}: {session['status']} is audit-only")
        messages = session["messages"]
        if not isinstance(messages, list):
            raise ContractError("messages: expected list")
        if not messages and session["status"] == "completed":
            raise ContractError("completed session has no public messages")
        for i, message in enumerate(messages):
            fields(message, {"turn_index", "role", "content"}, set(), "message")
            if require_int(message["turn_index"], "turn_index") != i:
                raise ContractError("turn_index must be contiguous from zero")
            if message["role"] not in {"counselor", "client"}:
                raise ContractError(f"unsupported public role: {message['role']!r}")
            public_text(message["content"])
    return deepcopy(bundle)
