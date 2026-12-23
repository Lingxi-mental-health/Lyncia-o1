"""Crisis Identification v1 client; server decisions are never re-thresholded."""

from __future__ import annotations

import hashlib
import fcntl
import json
import math
import os
import time
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

from harness_rl.r19_wave import judge_guard, require_open_wave
from harness_rl.util.atomic_io import atomic_write_json
from harness_rl.schema.errors import ScoringInfrastructureError
from harness_rl.schema.risk import RISK, NEUTRAL, valid_labels
from harness_rl.util.judge_trace import event, traced

DEFAULT_URL = "http://127.0.0.1:3244/predict"
# Match by name, never the order of probabilities in the response.
LABEL_MAP = {name: name for name in RISK["labels"]}
_slot_locks = {}
_slot_guard = threading.Lock()
_pace_guard = threading.Lock()


def reserve_start(directory, rate, limit):
    """Assign ordered dispatch times once, instead of racing for every vacancy."""
    with _pace_guard, (directory / "dispatch.lock").open("a+") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        path = directory / "dispatch.json"
        state = (
            json.loads(path.read_text()) if path.exists() else dict(rate=rate, limit=limit, next=0)
        )
        if state["rate"] != rate or state["limit"] != limit:
            raise ValueError("crisis admission configuration changed within a run")
        start = max(time.time(), state["next"])
        atomic_write_json(path, dict(rate=rate, limit=limit, next=start + 1 / rate))
        return start


@contextmanager
def request_slot(gate):
    """Bound all training-node requests via GPFS POSIX locks, released on exit.

    A local mutex must precede opening each inode: POSIX locks are process-wide,
    and closing another descriptor to that inode would release the owner's lock.
    """
    ledger = os.environ.get("HARNESS_R19_LEDGER")
    if not ledger:
        yield
        return
    limit = int(os.environ.get("HARNESS_CRISIS_API_MAX_INFLIGHT", "16"))
    rate = float(os.environ.get("HARNESS_CRISIS_API_QPS", "6"))
    queue_timeout = float(os.environ.get("HARNESS_CRISIS_API_QUEUE_TIMEOUT", "1800"))
    if not 1 <= limit <= 64:
        raise ValueError("crisis concurrency must be between 1 and 64")
    if (
        not math.isfinite(rate)
        or rate <= 0
        or not math.isfinite(queue_timeout)
        or queue_timeout <= 0
    ):
        raise ValueError("crisis rate and queue timeout must be positive")
    directory = Path(ledger) / "crisis-slots"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    # The HTTP timeout starts only after admission. Hundreds of eager per-turn
    # workers may queue here; they must not repeatedly race and starve each other.
    deadline = time.monotonic() + queue_timeout
    require_open_wave(gate)
    scheduled = reserve_start(directory, rate, limit)
    while time.time() < scheduled:
        require_open_wave(gate)
        if time.monotonic() >= deadline:
            raise TimeoutError("crisis request admission timed out")
        time.sleep(min(0.25, max(0, scheduled - time.time())))
    while True:
        require_open_wave(gate)
        for index in range(limit):
            path = directory / str(index)
            with _slot_guard:
                local = _slot_locks.setdefault(str(path.resolve()), threading.Lock())
            if not local.acquire(blocking=False):
                continue
            try:
                with path.open("a+") as stream:
                    try:
                        fcntl.lockf(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    try:
                        require_open_wave(gate)
                        yield
                        return
                    finally:
                        fcntl.lockf(stream, fcntl.LOCK_UN)
            finally:
                local.release()
        if time.monotonic() >= deadline:
            raise TimeoutError("crisis request admission timed out")
        time.sleep(0.05)


def audit(text, **record):
    ledger = os.environ.get("HARNESS_R19_LEDGER")
    if ledger:
        directory = Path(ledger) / "crisis-api"
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_write_json(
            directory / (uuid.uuid4().hex + ".json"),
            dict(
                timestamp=time.time(),
                episode=os.environ.get("RELAX_SESSION_ID"),
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                **record,
            ),
        )


def parse_response(payload):
    if not isinstance(payload, dict):
        raise ValueError("crisis response must be an object")
    binary, risk = payload.get("binary"), payload.get("risk11")
    if not isinstance(binary, dict) or not isinstance(risk, dict):
        raise ValueError("missing binary/risk11 response")
    if binary.get("decision") not in ("crisis", "non-crisis"):
        raise ValueError("invalid binary decision")
    labels = risk.get("labels")
    if (
        not isinstance(labels, list)
        or any(not isinstance(x, str) or x not in LABEL_MAP for x in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("invalid risk11 labels")
    for row in (binary, risk):
        if not isinstance(row.get("model_version"), str) or not row["model_version"]:
            raise ValueError("missing crisis model version")
    probabilities = risk.get("probabilities")
    if (
        not isinstance(probabilities, dict)
        or set(probabilities) != set(LABEL_MAP)
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            for v in probabilities.values()
        )
    ):
        raise ValueError("invalid risk11 probabilities")
    fallback = False
    if binary["decision"] == "non-crisis":
        normalized = [NEUTRAL]
    elif not any(label != NEUTRAL for label in labels):
        # User-approved business fallback, not a change to the model threshold.
        normalized = [max((k for k in LABEL_MAP if k != NEUTRAL), key=lambda k: probabilities[k])]
        fallback = True
    else:
        normalized = [LABEL_MAP[x] for x in labels if x != NEUTRAL]
    if not valid_labels(normalized):
        raise ValueError("invalid normalized risk labels")
    return {
        "decision": binary["decision"],
        "labels": normalized,
        "raw_labels": list(labels),
        "probabilities": dict(probabilities),
        "fallback_top1": fallback,
        "binary_risk11_disagreement": (binary["decision"] == "crisis")
        != any(x != NEUTRAL for x in labels),
        "binary_model_version": binary["model_version"],
        "risk11_model_version": risk["model_version"],
        "raw_binary": {
            k: binary[k] for k in ("decision", "score", "threshold", "model_version") if k in binary
        },
    }


def _post(url, text, timeout):
    request = Request(
        url,
        json.dumps({"text": text}, ensure_ascii=False).encode(),
        {"Content-Type": "application/json"},
        method="POST",
    )
    # This internal endpoint must not follow external judge/proxy configuration.
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


@traced("crisis_api")
def predict(text, *, send=None, sleep=time.sleep):
    if not isinstance(text, str) or not text.strip():
        raise ScoringInfrastructureError("crisis API requires nonempty patient text")
    url = os.environ.get("HARNESS_CRISIS_API_URL", DEFAULT_URL)
    timeout = float(os.environ.get("HARNESS_CRISIS_API_TIMEOUT", "180"))
    if timeout < 180:
        raise ValueError("Serial crisis API timeout must be at least 180 seconds")
    gate_value = os.environ.get("HARNESS_R19_WAVE_GATE")
    gate = Path(gate_value) if gate_value else None
    send = send or _post
    for attempt in range(2):
        started = time.monotonic()
        details = {}
        try:
            with request_slot(gate), judge_guard(gate):
                sent = time.monotonic()
                payload = send(url, text, timeout)
            result = parse_response(payload)
            audit(
                text,
                status="ok",
                attempt=attempt + 1,
                result=result,
                wait_seconds=sent - started,
                http_seconds=time.monotonic() - sent,
            )
            event(
                "crisis_response",
                attempt=attempt + 1,
                elapsed=time.monotonic() - started,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                result=result,
            )
            return result
        except HTTPError as exc:
            retryable = exc.code in (502, 503)
            failure = exc
            details["http_status"] = exc.code
            try:
                body = json.loads(exc.read(4096))
                details.update(
                    service_error=body.get("error"),
                    downstream=body.get("downstream"),
                    queue_full="queue_full" in str(body.get("message", "")),
                )
            except (ValueError, TypeError, AttributeError):
                pass
        except (URLError, TimeoutError, ConnectionError, OSError) as exc:
            retryable, failure = True, exc
        except (ValueError, TypeError, KeyError) as exc:
            retryable, failure = False, exc
        audit(
            text,
            status="failed",
            attempt=attempt + 1,
            error=type(failure).__name__,
            detail=str(failure)[:500],
            retryable=retryable,
            elapsed=time.monotonic() - started,
            **details,
        )
        event(
            "crisis_failure",
            attempt=attempt + 1,
            elapsed=time.monotonic() - started,
            error=type(failure).__name__,
            retryable=retryable,
        )
        if not retryable or attempt == 1:
            raise ScoringInfrastructureError(
                "crisis API unavailable or invalid response"
            ) from failure
        sleep(1.0)
    raise AssertionError("unreachable")


def score_risks(entries, chat=None):
    """Keep the existing per-turn envelope and score only the latest patient text.

    Risk11 truncates at 512 tokens: do not prepend the growing session history.
    The six-turn scheduler already overlaps these calls with dialogue generation.
    """
    if not 1 <= len(entries) <= 6 or len({e["turn"] for e in entries}) != len(entries):
        raise ValueError("expected one to six unique risk turns")
    return [
        dict(
            result=dict(turn=e["turn"], **predict(e["patient_text"])),
            source="crisis-api-v1-binary-risk11-top1-v2",
        )
        for e in entries
    ]
