"""Experiment-scoped judge circuit breaker; disabled outside guarded launches."""

import json
import os
from pathlib import Path
import re
import socket
import time
import uuid


class JudgeUnavailable(RuntimeError):
    pass


def control_dir():
    value = os.getenv("HARNESS_JUDGE_CONTROL_DIR")
    return Path(value) if value else None


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def first_json(path, value):
    """Publish complete content once using atomic link; no cross-node flock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        atomic_json(temporary, value)
        try:
            os.link(temporary, path)
            return True
        except FileExistsError:
            return False
    finally:
        temporary.unlink(missing_ok=True)


def read_stop(directory=None):
    directory = Path(directory) if directory is not None else control_dir()
    if directory is None:
        return None
    try:
        return json.loads((directory / "stop.json").read_text())
    except FileNotFoundError:
        return None


def ensure_available():
    stop = read_stop()
    if stop is not None:
        raise JudgeUnavailable("Training stop requested: " + stop["category"])


def publish_stop(category, *, directory=None, **details):
    directory = Path(directory) if directory is not None else control_dir()
    if directory is None:
        return False
    return first_json(
        directory / "stop.json",
        {
            "category": category,
            "timestamp": time.time(),
            "hostname": socket.gethostname(),
            "token": os.getenv("R17_JOB_TOKEN", ""),
            **details,
        },
    )


def is_content_refusal(exc: Exception) -> bool:
    """Recognize explicit provider identifiers, never arbitrary message words."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    body = body if isinstance(body, dict) else {}
    markers = {
        "content_filter",
        "content_filter_error",
        "content_policy",
        "content_policy_violation",
        "policy_violation",
        "unsafe_content",
        "content_safety_violation",
        "safety_violation",
    }
    return any(
        isinstance(value, str) and value.lower() in markers
        for value in (
            getattr(exc, "finish_reason", None),
            getattr(exc, "code", None),
            body.get("code"),
            body.get("type"),
        )
    )


def classify(exc):
    """Inspect provider fields; never persist raw error text or request payloads."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    body = body if isinstance(body, dict) else {}
    code = str(body.get("code") or getattr(exc, "code", "") or "")
    kind = str(body.get("type") or "")
    message = str(body.get("message") or "")
    text = (code + " " + kind + " " + message).lower()
    content_refusal = (
        is_content_refusal(exc)
        if _discard_policy_active()
        else any(x in text for x in ("unsafe", "content_filter", "content_policy"))
    )
    # Explicit billing words outrank 429. "insufficient_quota" alone is not
    # proof of an unpaid bill; label it quota_exhausted instead.
    if any(
        x in text
        for x in (
            "insufficient_balance",
            "insufficient balance",
            "balance is insufficient",
            "arrears",
            "欠费",
            "余额不足",
        )
    ):
        category, permanent = "billing_unavailable", True
    elif any(
        x in text
        for x in (
            "insufficient_quota",
            "quota_exhausted",
            "daily_quota_exceeded",
            "daily quota exceeded",
            "额度已用尽",
            "额度耗尽",
        )
    ):
        category, permanent = "quota_exhausted", True
    elif status == 402:
        category, permanent = "payment_required", True
    elif status == 401 or (status == 403 and not content_refusal):
        category, permanent = "authentication_or_permission", True
    elif (
        os.getenv("HARNESS_C7") == "1"
        and status == 400
        and "response_format" in text
        and any(word in text for word in ("unavailable", "unsupported", "not supported"))
    ):
        category, permanent = "response_format_unavailable", True
    elif status == 404:
        category, permanent = "model_or_endpoint_unavailable", True
    elif status == 429:
        category, permanent = "rate_limit_unavailable", False
    elif status is not None and status >= 500:
        category, permanent = "provider_unavailable", False
    elif type(exc).__name__ in ("APIConnectionError", "APITimeoutError") or isinstance(
        exc, (ConnectionError, TimeoutError)
    ):
        category, permanent = "transport_unavailable", False
    else:
        return None

    # Allow only short identifier-shaped fields into the alert. Exception text
    # may contain credentials or the provider's echoed prompt and is omitted.
    def identifier(value):
        value = str(value or "")
        return value if re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", value) else ""

    return dict(
        category=category,
        permanent=permanent,
        http_status=status,
        provider_code=identifier(code),
        request_id=identifier(getattr(exc, "request_id", None)),
        error_type=type(exc).__name__,
    )


def report_failure(exc, *, attempt, exhausted, channel):
    if control_dir() is None:
        return False
    info = classify(exc)
    if info is None or not (info["permanent"] or exhausted):
        return False
    publish_stop(
        **{k: v for k, v in info.items() if k != "permanent"}, attempt=attempt, channel=channel
    )
    return True


def _discard_policy_active() -> bool:
    from harness_rl.reward.json_policy import discard_policy_active

    return discard_policy_active()
