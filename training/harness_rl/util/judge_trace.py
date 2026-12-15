"""Full judge audit, local to an episode; never changes scoring or retries."""

from __future__ import annotations
import contextvars
import dataclasses
import functools
import inspect
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
import traceback
import uuid
import warnings
from urllib.parse import unquote_plus, urlsplit, urlunsplit
from concurrent.futures import ThreadPoolExecutor as _Pool
from contextlib import contextmanager

_context = contextvars.ContextVar("judge_trace_context", default={})
_episode_id = contextvars.ContextVar("judge_episode_id", default=None)
_lock = threading.Lock()
_warned = False


def enabled():
    return os.environ.get("HARNESS_JUDGE_TRACE", "0") == "1"


def episode_id():
    value = _episode_id.get()
    if value is None:
        value = new_episode()
    return value


def new_episode() -> str:
    """Start a fresh trace identity at an explicit episode boundary."""
    value = uuid.uuid4().hex
    _episode_id.set(value)
    return value


_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.I)
_CREDENTIAL_QUERY_KEY = re.compile(
    r"^(?:api[-_]?key|key|auth(?:orization)?|password|(?:access[-_]?|refresh[-_]?|id[-_]?)?token|secret|credential|signature|sig)$",
    re.I,
)


def _redact_url_parameters(parameters: str) -> str:
    """Replace credential values without re-encoding benign query content."""
    parts = []
    for part in parameters.split("&"):
        key, separator, value = part.partition("=")
        if separator and _CREDENTIAL_QUERY_KEY.fullmatch(unquote_plus(key)):
            parts.append(key + "=%5BREDACTED%5D")
        else:
            parts.append(part)
    return "&".join(parts)


def _redact_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    try:
        parsed = urlsplit(raw)
    except ValueError:
        # Preserve harmless malformed text; redact only when credentials might
        # be present and the malformed authority prevents safe reconstruction.
        keys = (part.partition("=")[0] for part in re.split(r"[?&#]", raw)[1:])
        if "@" in raw or any(_CREDENTIAL_QUERY_KEY.fullmatch(unquote_plus(key)) for key in keys):
            return "[REDACTED URL]"
        return raw
    netloc = parsed.netloc
    if "@" in netloc:
        netloc = "[REDACTED]@" + netloc.rsplit("@", 1)[1]
    query = _redact_url_parameters(parsed.query)
    fragment = _redact_url_parameters(parsed.fragment)
    if (netloc, query, fragment) == (parsed.netloc, parsed.query, parsed.fragment):
        return raw
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, fragment))


def clean(value):
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    elif hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        return {
            str(k): (
                "[REDACTED]"
                if re.search(
                    r"api[-_]?key|authorization|password|token$|token[-_]?secret|secret|credential",
                    str(k),
                    re.I,
                )
                else clean(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, str):
        value = _URL_RE.sub(_redact_url, value)
        return re.sub(r'bce-v3/[^\s"\']+|\bBearer\s+[^\s"\']+', "[REDACTED]", value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return repr(value)


def event(event_type, **fields):
    if not enabled():
        return
    global _warned
    try:
        ctx = _context.get()
        kind = re.sub(r"[^a-zA-Z0-9_-]", "_", ctx.get("judge_type", "unclassified"))
        mode = os.environ.get("RELAX_ROLLOUT_MODE", "train")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", mode):
            raise ValueError("Invalid RELAX_ROLLOUT_MODE path segment")
        root = (
            Path(os.environ.get("HARNESS_EPISODE_DIR", "artifacts/episodes"))
            / "judge_logs"
            / mode
            / episode_id()
        )
        row = dict(
            version=1,
            timestamp=time.time(),
            event=event_type,
            episode_id=episode_id(),
            group_id=os.environ.get("RELAX_GROUP_ID"),
            curriculum=os.environ.get("HARNESS_CURRICULUM"),
            rollout_step=os.environ.get("RELAX_ROLLOUT_ID"),
            host=socket.gethostname(),
            pid=os.getpid(),
            thread=threading.get_ident(),
            **ctx,
            **fields,
        )
        data = json.dumps(clean(row), ensure_ascii=False) + "\n"
        if len(data.encode("utf-8")) > 1024 * 1024:
            data = (
                json.dumps(
                    dict(
                        event=event_type,
                        episode_id=episode_id(),
                        payload_omitted="event exceeds 1 MiB",
                    )
                )
                + "\n"
            )
        # One process owns an episode directory; lock prevents thread interleaving.
        with _lock:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = root / (kind + ".jsonl")
            if path.exists() and path.stat().st_size + len(data.encode("utf-8")) > 16 * 1024 * 1024:
                os.replace(path, path.with_suffix(".previous.jsonl"))
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
                stream.write(data)
    except Exception as exc:
        # Logging failure must not invalidate good training samples.
        if not _warned:
            warnings.warn(f"judge trace write failed: {type(exc).__name__}")
            _warned = True


@contextmanager
def scope(**fields):
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def call_with_context(fields, fn, *args, **kwargs):
    with scope(**fields):
        return fn(*args, **kwargs)


class ThreadPoolExecutor(_Pool):
    """Propagate session/turn identity, including Executor.map submissions."""

    def submit(self, fn, /, *args, **kwargs):
        if not enabled():
            return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)
        submitted = time.monotonic()
        task_id = uuid.uuid4().hex
        function = (
            getattr(fn, "__module__", "") + "." + getattr(fn, "__qualname__", type(fn).__name__)
        )

        def measured():
            started = time.monotonic()
            event(
                "worker_task_start",
                task_id=task_id,
                function=function,
                queue_seconds=started - submitted,
            )
            try:
                return fn(*args, **kwargs)
            finally:
                event(
                    "worker_task_end",
                    task_id=task_id,
                    function=function,
                    execution_seconds=time.monotonic() - started,
                )

        return super().submit(contextvars.copy_context().run, measured)


def error_fields(exc):
    result = dict(
        error_type=type(exc).__name__,
        error=str(exc),
        traceback=traceback.format_exc(),
        http_status=getattr(exc, "status_code", None),
    )
    if isinstance(exc, json.JSONDecodeError):
        result.update(
            json_error_offset=exc.pos,
            json_error_line=exc.lineno,
            json_error_column=exc.colno,
            json_length=len(exc.doc),
            json_error_near_end=exc.pos >= len(exc.doc) - 5,
        )
    return result


def validation_error(exc, attempt):
    event("validation_error", validation_attempt=attempt, **error_fields(exc))


def traced(kind):
    def decorate(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            from harness_rl.util.scoring_timing import current, record

            if not enabled() and current.get() is None:
                return fn(*args, **kwargs)
            bound = signature.bind(*args, **kwargs).arguments
            entries = bound.get("entries")
            fields = dict(
                judge_type=kind,
                judgment_id=uuid.uuid4().hex,
                parent_judgment_id=_context.get().get("judgment_id"),
            )
            if entries is not None:
                fields["turn_ids"] = [e.get("_turn", e.get("turn", e.get("t"))) for e in entries]
                fields["batch_local_ids"] = (
                    [f"t{i}" for i in range(len(entries))]
                    if kind in ("readability", "skill_consistency", "emotion")
                    else fields["turn_ids"]
                )
            if kind == "session_rubric":
                fields["item_ids"] = [item.get("id") for item in bound.get("items", [])]
                fields["scope"] = (
                    "course" if "initial_history" in bound.get("context", {}) else "session"
                )
            start = time.monotonic()
            with scope(**fields):
                event(
                    "judgment_start",
                    inputs={k: v for k, v in bound.items() if k not in ("chat", "validate")},
                )
                try:
                    result = fn(*args, **kwargs)
                    if kind == "v6_positive_rubric" and current.get() is not None:
                        from harness_rl.reward.rubrics.v6 import benchmark_metrics

                        for key in benchmark_metrics(result.get("benchmark_observations", [])):
                            if not key.endswith(("_coverage", "_items")):
                                record("v6_dimensions/" + key, time.monotonic() - start)
                    event(
                        "judgment_result", result=result, elapsed_seconds=time.monotonic() - start
                    )
                    if (
                        entries is not None
                        and isinstance(result, list)
                        and len(result) == len(entries)
                    ):
                        for index, (turn, item) in enumerate(zip(fields["turn_ids"], result)):
                            event(
                                "turn_result",
                                turn_id=turn,
                                batch_local_id=fields["batch_local_ids"][index],
                                result=item,
                            )
                    if kind in ("emotion", "state_extractor") and not result:
                        event("empty_extraction", reason="parser returned no usable fields")
                    return result
                except Exception as exc:
                    event(
                        "judgment_error",
                        elapsed_seconds=time.monotonic() - start,
                        **error_fields(exc),
                    )
                    raise
                finally:
                    record(kind, time.monotonic() - start)

        return wrapped

    return decorate


def session_traced(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        state = kwargs.get("course_state")
        from harness_rl.util.scoring_timing import current, Collector

        collector = Collector() if os.environ.get("HARNESS_R16_RUBRICS") == "v6" else None
        token = current.set(collector)
        start = time.monotonic()
        with scope(
            session_id=uuid.uuid4().hex,
            session_index=getattr(state, "session_index", kwargs.get("session_index", 0)),
            case_id=getattr(state, "case_id", None),
        ):
            try:
                result = fn(*args, **kwargs)
                if collector is not None:
                    result.r16_timing.update(
                        episode_seconds=time.monotonic() - start, judges=collector.values
                    )
                return result
            finally:
                current.reset(token)

    return wrapped


def completion(client, *, trace_endpoint=None, trace_attempt=None, trace_api="chat", **request):
    """Keep full wire-level SDK response before callers strip thinking/text.

    SDK-internal HTTP retries remain inside this call; sdk_max_retries records
    their configured budget. transport_attempt refers to the caller's loop.
    """
    create = (
        client.completions.create if trace_api == "completions" else client.chat.completions.create
    )
    if not enabled():
        return create(**request)
    request_id = uuid.uuid4().hex
    start = time.monotonic()
    event(
        "request",
        request_id=request_id,
        endpoint=trace_endpoint,
        transport_attempt=trace_attempt,
        sdk_max_retries=getattr(client, "max_retries", None),
        timeout=str(getattr(client, "timeout", None)),
        api=trace_api,
        request=request,
    )
    try:
        response = create(**request)
        choice = response.choices[0] if response.choices else None
        finish = getattr(choice, "finish_reason", None)
        event(
            "response",
            request_id=request_id,
            endpoint=trace_endpoint,
            elapsed_seconds=time.monotonic() - start,
            response=response,
            server_request_id=getattr(response, "_request_id", None),
            finish_reason=finish,
            choice_finish_reasons=[getattr(c, "finish_reason", None) for c in response.choices],
            output_limit_reached=any(
                getattr(c, "finish_reason", None) == "length" for c in response.choices
            ),
            usage=getattr(response, "usage", None),
        )
        return response
    except Exception as exc:
        event(
            "transport_error",
            request_id=request_id,
            endpoint=trace_endpoint,
            elapsed_seconds=time.monotonic() - start,
            **error_fields(exc),
        )
        raise
