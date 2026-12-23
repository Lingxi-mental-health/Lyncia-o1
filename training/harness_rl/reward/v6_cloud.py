"""Quota-accounted DeepSeek transport for v6 and opt-in generic judges."""

from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import shlex
import time

from harness_rl.util.judge_trace import event, completion


class _SettledJSONError(ValueError):
    """Invalid JSON/schema after a validated receipt has been fully settled."""

    def __init__(self, feedback: dict) -> None:
        super().__init__("settled response violates JSON object/schema contract")
        self.feedback = feedback


class ScoringRefusedError(ValueError):
    """A provider refusal is invalid scoring data and must not be retried."""

    finish_reason = "content_filter"


def _chat_with_discard_policy(messages, *, max_tokens, response_format, numeric, temperature):
    """One shared retry allowance; every attempt retains its own budget outcome."""
    from openai import APIConnectionError, APITimeoutError, APIStatusError
    from harness_rl.schema.json_contract import regeneration_request
    from harness_rl.util.judge_health import (
        classify,
        ensure_available,
        is_content_refusal,
        report_failure,
    )

    from harness_rl.reward import json_policy

    retries = json_policy.scoring_retries()
    delay = 2.0 + (os.getpid() % 8) * 0.5
    for attempt in range(1, retries + 2):
        ensure_available()
        try:
            return _chat_once(
                messages,
                max_tokens=max_tokens,
                response_format=response_format,
                numeric=numeric,
                temperature=temperature,
                attempt=attempt,
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            info = classify(exc)
            if info is not None and info["permanent"]:
                report_failure(
                    exc,
                    attempt=attempt,
                    exhausted=True,
                    channel="numeric" if numeric else "generic",
                )
                raise
            if is_content_refusal(exc):
                event("judge_scoring_discard", attempt=attempt, category="content_refused")
                raise
            transport = isinstance(exc, (APIConnectionError, APITimeoutError)) or (
                isinstance(exc, APIStatusError) and (status == 429 or status >= 500)
            )
            malformed = isinstance(exc, _SettledJSONError)
            if attempt > retries or not (transport or malformed):
                event(
                    "judge_scoring_discard",
                    attempt=attempt,
                    category="retry_exhausted" if transport or malformed else "nonretryable",
                    error_type=type(exc).__name__,
                )
                raise
            # Unknown remote usage stays reserved. This is a new user-authorized
            # attempt, not a refund, receipt reconciliation, or success inference.
            event(
                "judge_scoring_retry",
                attempt=attempt,
                error_type=type(exc).__name__,
                http_status=status,
            )
            if malformed:
                event("json_validation_regeneration", attempt=attempt, feedback=exc.feedback)
                messages = regeneration_request(messages, exc.feedback)
            else:
                time.sleep(delay)
                delay = min(delay * 2, 30.0)


def _config_values(environ=None):
    env = os.environ if environ is None else environ
    values = {}
    path = Path(env.get("HARNESS_V6_ENV_FILE", str(Path(__file__).resolve().parents[2] / ".env")))
    if path.is_file():
        for line in path.read_text().splitlines():
            parts = shlex.split(line, comments=True)
            if parts and parts[0] == "export":
                parts = parts[1:]
            if len(parts) == 1 and "=" in parts[0]:
                key, value = parts[0].split("=", 1)
                values[key] = value
    return values


def judge_base_url() -> str:
    """Read endpoint and credentials from the same trusted worker configuration."""
    from urllib.parse import urlsplit

    url = _config_values().get("QIANFAN_BASE_URL", "https://qianfan.baidubce.com/v2").rstrip("/")
    parsed = urlsplit(url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or not (parsed.scheme == "https" or (local and parsed.scheme == "http"))
    ):
        raise ValueError("QIANFAN_BASE_URL requires HTTPS or a loopback HTTP endpoint")
    return url


def settings():
    values = _config_values()

    def get(key):
        return os.environ.get(key) or values.get(key)

    model = get("DEEPSEEK_4_1_FLASH_MODEL_NAME")
    key = get("BAIDU_API_KEY")
    if not model or not key:
        raise ValueError("v6 requires DEEPSEEK_4_1_FLASH_MODEL_NAME and BAIDU_API_KEY in its .env")
    return model, key


def quota_limits(environ=None):
    """Total job budgets: environment > shared .env > legacy defaults.

    These are application admission limits, not provider limits. Launchers pin
    them into child environments; changing an active ledger is still rejected.
    """
    env = os.environ if environ is None else environ
    values = _config_values(env)
    limits = []
    for name, default in [("HARNESS_V6_QUOTA_RPM", 1659), ("HARNESS_V6_QUOTA_TPM", 7733000)]:
        raw = env.get(name, values.get(name, str(default)))
        if not isinstance(raw, str) or not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
            raise ValueError(f"{name} must be a positive integer")
        limits.append(int(raw))
    return tuple(limits)


@lru_cache(maxsize=1)
def client():
    import httpx
    from openai import OpenAI

    _, key = settings()
    return OpenAI(
        base_url=judge_base_url(),
        api_key=key,
        max_retries=0,
        timeout=180,
        http_client=httpx.Client(
            trust_env=False,
            timeout=180,
            limits=httpx.Limits(max_connections=2048, max_keepalive_connections=256),
        ),
    )


def quota():
    from harness_rl.util.v6_quota import RollingQuota

    # All processes on a host share a ledger; total budgets are divided across hosts.
    # The launcher must declare every host that can originate cloud requests.
    hosts = [h.strip() for h in os.environ["HARNESS_V6_QUOTA_HOSTS"].split(",")]
    import socket

    if not all(hosts) or len(hosts) != len(set(hosts)) or socket.gethostname() not in hosts:
        raise ValueError("current host is missing from the unique v6 quota host allocation")
    model, key = settings()
    account = hashlib.sha256((key + "\0" + model).encode()).hexdigest()[:20]
    root = Path(os.environ.get("HARNESS_V6_QUOTA_DIR", "/dev/shm"))
    root.mkdir(parents=True, exist_ok=True)
    rpm, tpm = quota_limits()
    if min(rpm, tpm) < len(hosts):
        raise ValueError("quota totals must allocate at least one RPM and TPM per host")
    return RollingQuota(root / f"harness_v6_{account}.json", rpm // len(hosts), tpm // len(hosts))


def chat(
    messages,
    *,
    max_tokens,
    response_format,
    numeric=True,
    temperature=0,
    transport_retries=None,
    **kwargs,
):
    from openai import APIConnectionError, APITimeoutError, APIStatusError
    from harness_rl.util.judge_health import ensure_available, report_failure

    from harness_rl.reward import json_policy

    if json_policy.discard_policy_active():
        return _chat_with_discard_policy(
            messages,
            max_tokens=max_tokens,
            response_format=response_format,
            numeric=numeric,
            temperature=temperature,
        )

    retries = (
        int(os.environ.get("HARNESS_V6_TRANSPORT_RETRIES", "0"))
        if transport_retries is None
        else transport_retries
    )
    if retries < 0:
        raise ValueError("transport retries must be nonnegative")
    c7 = os.environ.get("HARNESS_C7") == "1"
    json_retries = 0
    if c7:
        json_retries = int(os.environ.get("HARNESS_C7_JSON_RETRIES", "0"))
        if json_retries not in (0, 1):
            raise ValueError("C7 JSON regeneration is limited to zero or one retry")
        # Unknown remote side effects require reconciliation, not another HTTP attempt.
        retries = 0
    delay = 2.0 + (os.getpid() % 8) * 0.5
    for attempt in range(1, retries + json_retries + 2):
        ensure_available()
        try:
            # Each actual HTTP attempt reserves quota and records its own outcome.
            return _chat_once(
                messages,
                max_tokens=max_tokens,
                response_format=response_format,
                numeric=numeric,
                temperature=temperature,
                attempt=attempt,
            )
        except _SettledJSONError as exc:
            if attempt > json_retries:
                raise
            from harness_rl.schema.json_contract import regeneration_request

            event("json_validation_regeneration", attempt=attempt, feedback=exc.feedback)
            messages = regeneration_request(messages, exc.feedback)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            retryable = isinstance(exc, (APIConnectionError, APITimeoutError, APIStatusError))
            exhausted = (
                c7
                or not retryable
                or attempt == retries + 1
                or (status is not None and status != 429 and status < 500)
            )
            fatal = report_failure(
                exc,
                attempt=attempt,
                exhausted=exhausted,
                channel="numeric" if numeric else "generic",
            )
            if fatal or exhausted:
                raise
            event(
                "judge_transport_retry",
                attempt=attempt,
                error_type=type(exc).__name__,
                http_status=status,
            )
            time.sleep(delay)
            delay = min(delay * 2, 90.0)


def _chat_once(messages, *, max_tokens, response_format, numeric, temperature, attempt):
    from harness_rl.reward.v6_budget import configured_budget

    from harness_rl.schema.json_contract import prepare_request, validate_response

    original_schema = None
    wire_format = None
    if response_format is not None:
        messages, original_schema = prepare_request(messages, response_format)
        wire_format = {"type": "json_object"}
    elif os.environ.get("HARNESS_C7") == "1":
        raise ValueError("C7 scoring requires an explicit JSON object contract")
    if numeric:
        if original_schema is None:
            raise ValueError("numeric judge requires a declared local schema")
        check = configured_budget().check(messages, original_schema, max_tokens)
    else:
        # Legacy safety/empathy/closure responses contain explanations and may
        # need 6144 output tokens; the numeric v6 4096 cap does not apply here.
        from harness_rl.util.v6_quota import reservation_tokens
        from harness_rl.reward.v6_budget import BudgetExceeded

        total = reservation_tokens(messages, max_tokens, response_format)
        if total >= configured_budget().context_limit:
            raise BudgetExceeded("generic cloud judge exceeds context budget")
        check = dict(total_reserved_tokens=total, input_tokens=total - max_tokens)
    model, _ = settings()
    limiter = quota()
    waited, reservation, snapshot = limiter.reserve(check["total_reserved_tokens"])
    # Another worker may have tripped the circuit while this one waited for quota.
    from harness_rl.util.judge_health import ensure_available

    ensure_available()
    c7_reservation = None
    if os.environ.get("HARNESS_C7") == "1":
        import uuid
        from harness_rl.c7_runtime import reserve_request

        c7_reservation = uuid.uuid4().hex
        reserve_request(
            Path(os.environ["HARNESS_C7_API_BUDGET_ROOT"]),
            os.environ["HARNESS_C7_WINDOW_ID"],
            c7_reservation,
            check["total_reserved_tokens"],
        )
    started = time.monotonic()
    sent_at = time.time()
    stat = dict(
        sent_at=sent_at,
        attempt=attempt,
        channel="numeric" if numeric else "generic",
        quota_wait_seconds=waited,
        reserved_tokens=check["total_reserved_tokens"],
        wire_max_tokens=max_tokens,
        input_bound_tokens=check["input_tokens"],
        admitted_window_requests=snapshot["requests"],
        admitted_window_tokens=snapshot["tokens"],
    )
    try:
        response = completion(
            client(),
            trace_endpoint="qianfan-v6",
            trace_attempt=attempt,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=wire_format,
            extra_body={"thinking": {"type": "disabled"}},
        )
        usage = response.usage
        if c7_reservation is not None and usage is None:
            raise ValueError("C7 requires a token-usage receipt; reconcile the reserved request")
        if usage is not None:
            stat.update(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
            if (
                usage.prompt_tokens > check["input_tokens"]
                or usage.total_tokens > check["total_reserved_tokens"]
            ):
                raise ValueError("provider token usage exceeded conservative v6 reservation")
        if usage is not None:
            if (
                type(usage.total_tokens) is not int
                or type(usage.prompt_tokens) is not int
                or type(usage.completion_tokens) is not int
                or usage.prompt_tokens < 0
                or usage.completion_tokens < 0
                or usage.total_tokens != usage.prompt_tokens + usage.completion_tokens
            ):
                raise ValueError("invalid provider token usage")
            limiter.settle(reservation, usage.total_tokens)
            if c7_reservation is not None:
                from harness_rl.c7_runtime import settle_request

                settle_request(
                    Path(os.environ["HARNESS_C7_API_BUDGET_ROOT"]),
                    os.environ["HARNESS_C7_WINDOW_ID"],
                    c7_reservation,
                    usage.total_tokens,
                )
        choice = response.choices[0]
        if choice.finish_reason == "content_filter" or getattr(choice.message, "refusal", None):
            raise ScoringRefusedError("provider refused this scoring request")
        from harness_rl.reward import json_policy

        # C7 settles against its ledger first; regenerate-v1 has no ledger, so the
        # receipt is the provider usage already settled with the rate limiter above.
        settled = usage is not None and (c7_reservation is not None or json_policy.regenerate())
        if choice.finish_reason == "length" and settled and json_policy.discard_policy_active():
            raise _SettledJSONError({"kind": "output_truncated"})
        if choice.finish_reason != "stop":
            raise ValueError("v6 output incomplete: " + str(choice.finish_reason))
        if wire_format is not None:
            try:
                validate_response(choice.message.content, original_schema)
            except ValueError as exc:
                if settled:
                    from harness_rl.schema.json_contract import validation_feedback

                    raise _SettledJSONError(validation_feedback(exc)) from exc
                raise
        stat["ok"] = True
        return choice.message.content
    except Exception as exc:
        stat.update(
            ok=False, error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None)
        )
        raise
    finally:
        stat["api_seconds"] = time.monotonic() - started
        from harness_rl.util.scoring_timing import record

        record("v6_api", stat["api_seconds"])
        record("v6_quota_wait", waited)
        event("v6_transport", **stat)
        # Numeric-only telemetry, one append under a process-shared file lock.
        path = os.environ.get("HARNESS_V6_TELEMETRY")
        if path:
            try:
                import fcntl

                Path(path).parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    f.write(json.dumps(stat) + "\n")
                    f.flush()
                    fcntl.flock(f, fcntl.LOCK_UN)
            except OSError as exc:
                logging.getLogger(__name__).warning("v6 telemetry write failed: %s", exc)
