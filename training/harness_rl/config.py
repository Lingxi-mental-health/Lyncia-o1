"""Central config: paths, closed-set artifacts, LLM providers.

Secrets are NEVER hardcoded — the qianfan key is read from the environment or
from the parent framework .env or Lyncia-OmniPsychoEval/.env (BAIDU_API_KEY). Compliance (plan D8): real
visitor data must never flow through external APIs; this module only wires
simulated-patient / judge traffic.
"""

from __future__ import annotations
import threading
from harness_rl.util.judge_trace import completion, traced, event
from harness_rl.util.retry_policy import attempts, sdk_retries, formal, judge_transport_retries
from harness_rl.util.judge_defaults import C3_JUDGE_MODEL, C5_JUDGE_MODEL, CLOUD_JUDGE_STAGES

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = REPO_ROOT.parent  # counselor_agent_framework/

# --- data assets (verified paths, plan §2.3) ---
PERSONA_POOL_DIR = Path(
    os.getenv("HARNESS_PERSONA_POOL_DIR", str(REPO_ROOT / "artifacts" / "personas"))
)
PSYCHEVAL_DATA_DIR = Path(
    os.getenv("HARNESS_PSYCHEVAL_DATA_DIR", str(FRAMEWORK_ROOT / "PsychEval" / "data"))
)
SAGE_DIR = FRAMEWORK_ROOT / "digitalhuman" / "SAGE"

# --- models ---
MODELS_DIR = Path(os.getenv("HARNESS_MODELS_DIR", str(REPO_ROOT / "artifacts" / "models")))
POLICY_MODEL = MODELS_DIR / "Qwen3.5-9B"  # D1
SMOKE_MODEL = MODELS_DIR / "Qwen3-4B"  # cheap stand-in for loop smoke tests

# --- external LLM (patient sim / judge; D2) ---
QIANFAN_BASE_URL = os.getenv("QIANFAN_BASE_URL", "https://qianfan.baidubce.com/v2")
QIANFAN_MODEL = os.getenv("QIANFAN_MODEL", "deepseek-v4-flash")
# reward-judge model (reward mode `rank_rubric`): skill top-5 ranking + session
# rubric scoring. Stronger than the patient sim on purpose — the judge defines
# the reward and must not be gameable by the policy.
_CLOUD_STAGE_JUDGE = formal() and os.getenv("HARNESS_CURRICULUM") in CLOUD_JUDGE_STAGES
_C5_LOCAL_JUDGE = formal() and os.getenv("HARNESS_CURRICULUM") == "C5"
JUDGE_MODEL = os.getenv(
    "HARNESS_JUDGE_MODEL",
    C3_JUDGE_MODEL
    if _CLOUD_STAGE_JUDGE
    else C5_JUDGE_MODEL
    if _C5_LOCAL_JUDGE
    else "deepseek-v4-pro",
)
JUDGE_BACKEND = os.getenv(
    "HARNESS_JUDGE_BACKEND",
    "qianfan" if _CLOUD_STAGE_JUDGE else "local" if _C5_LOCAL_JUDGE else "auto",
)
if JUDGE_BACKEND not in {"auto", "local", "qianfan"}:
    raise ValueError("HARNESS_JUDGE_BACKEND must be auto, local or qianfan")
# Optional LOCAL judge (r7 dev-cluster mode): when HARNESS_JUDGE_ENDPOINTS is a
# CSV of OpenAI-compatible base URLs (local SGLang), auto/local judge calls go
# there with model=JUDGE_MODEL; the qianfan backend ignores this endpoint pool.
# Local calls have no external API/rate limit and round-robin across
# endpoints per call for full parallelism. Empty (default) = qianfan, exactly
# the pre-r7 behavior.
JUDGE_ENDPOINTS = [
    u.strip().rstrip("/") for u in os.getenv("HARNESS_JUDGE_ENDPOINTS", "").split(",") if u.strip()
]

# --- shared OFFLINE patient/judge servers (no external API; user directive) ---
# SGLang Qwen3.5-9B dp=8 on the 4 nodes detached from the Ray cluster.
PATIENT_ENDPOINTS = [
    u.strip().rstrip("/")
    for u in os.getenv("HARNESS_PATIENT_ENDPOINTS", "").split(",")
    if u.strip()
]

PATIENT_MODEL = os.getenv("HARNESS_PATIENT_MODEL", "qwen3.5-9b")
USE_LOCAL_PATIENT = os.getenv("HARNESS_USE_LOCAL_PATIENT", "1") == "1"

# --- r13: patient simulator backend -----------------------------------------
# `local`   (default, r9-r12): SGLang qwen3.5-9b on PATIENT_ENDPOINTS.
# `qianfan` (r13): deepseek-v4-flash through the qianfan API — the SAME model
#           the PsychAgent eval drives its client simulator with, so the
#           patient distribution stops being a train/eval difference.
# HARNESS_USE_LOCAL_PATIENT=0 keeps meaning "go to qianfan" (pre-r13 knob).
PATIENT_BACKEND = os.getenv("HARNESS_PATIENT_BACKEND", "local" if USE_LOCAL_PATIENT else "qianfan")
# Eval-side口径, verbatim from configs/ours/runtime_ours.yaml. `client_backend`
# passes NO extra_body, so thinking stays at qianfan's default ON: measured
# ~2.5s and ~170 completion tokens (130 of them reasoning) per turn vs ~1.1s
# and ~38 with thinking disabled. Keeping it on is the parity choice.
PATIENT_QIANFAN_MODEL = os.getenv("HARNESS_PATIENT_QIANFAN_MODEL", "deepseek-v4-flash")


# --- r13: third-party hidden-state extractor (decision 4) -------------------
# The patient now speaks plain text only; emotion/intensity/alliance_delta/
# resistance_delta/crisis are read off the transcript afterwards by a separate
# model. `qianfan` = deepseek-v4-flash (the plan's choice); `local` = the
# rubric-judge SGLang cluster, which costs no qianfan RPM at all — see the r13
# readme §4 for when that trade is worth making.
EXTRACTOR_BACKEND = os.getenv("HARNESS_EXTRACTOR_BACKEND", "qianfan")
EXTRACTOR_MODEL = os.getenv("HARNESS_EXTRACTOR_MODEL", "deepseek-v4-flash")
# Optional r14 specialist: a separately served emotion-SFT model supplies only
# the ordered 14-class ``emotions`` prediction.  The generic extractor above
# remains authoritative for alliance/resistance/crisis, so specializing the
# emotion truth producer can never silently replace the patient or rubric
# judge. ``shared`` preserves the pre-r14 single-extractor path exactly.


EMOTION_EXTRACTOR_ENDPOINTS = [
    u.strip().rstrip("/")
    for u in os.getenv("HARNESS_EMOTION_EXTRACTOR_ENDPOINTS", "").split(",")
    if u.strip()
]
EMOTION_EXTRACTOR_MODEL = os.getenv("HARNESS_EMOTION_EXTRACTOR_MODEL", "qwen35-9b-emotion")

# 0 = full transcript
_DOTENV_CANDIDATES = [
    REPO_ROOT / ".env",
]


def _load_env_file(path: Path) -> dict[str, str]:
    from dotenv import dotenv_values

    if not path.is_file():
        return {}
    return {
        key: value
        for key, value in dotenv_values(path, interpolate=False).items()
        if value is not None
    }


def qianfan_api_key() -> str:
    key = os.getenv("BAIDU_API_KEY")
    if key:
        return key
    for p in _DOTENV_CANDIDATES:
        key = _load_env_file(p).get("BAIDU_API_KEY")
        if key:
            return key
    raise RuntimeError(
        "BAIDU_API_KEY not found in env or " + ", ".join(str(p) for p in _DOTENV_CANDIDATES)
    )


def qianfan_client(timeout: float | None = None, *, max_retries: int | None = None):
    """OpenAI-compatible sync client for qianfan (deepseek-v4-flash).

    `trust_env=False`: the hosts carry an Anthropic-only Squid proxy in
    http(s)_proxy and httpx cannot parse the CIDR no_proxy entries, so an
    env-trusting client routes qianfan through Squid and dies. Verified
    2026-08-17 that all 8 aibox nodes reach qianfan.baidubce.com directly."""
    import httpx
    from openai import OpenAI

    t = _setting("PATIENT_TIMEOUT") if timeout is None else timeout
    return OpenAI(
        max_retries=sdk_retries() if max_retries is None else max_retries,
        base_url=QIANFAN_BASE_URL,
        api_key=qianfan_api_key(),
        timeout=t,
        http_client=httpx.Client(trust_env=False, timeout=t),
    )


_PATIENT_CLIENTS: dict[tuple[str, int], object] = {}


def patient_client(*, base=None):
    """Client for the shared OFFLINE patient/judge servers (local SGLang).
    Endpoint chosen per process (pid-based) → cheap load spreading; falls
    back to qianfan when the backend is `qianfan` (r13)."""
    if PATIENT_BACKEND != "local":
        return qianfan_client()
    import httpx
    from openai import OpenAI

    if not base and not PATIENT_ENDPOINTS:
        raise ValueError("HARNESS_PATIENT_ENDPOINTS must configure local patient inference")
    base = base or PATIENT_ENDPOINTS[os.getpid() % len(PATIENT_ENDPOINTS)]
    retries = 0 if "HARNESS_PATIENT_TRANSPORT_RETRIES" in os.environ else sdk_retries()
    key = (base, retries)
    if key not in _PATIENT_CLIENTS:
        _PATIENT_CLIENTS[key] = OpenAI(
            max_retries=retries,
            base_url=base,
            api_key="EMPTY",
            timeout=300.0,
            http_client=httpx.Client(trust_env=False, timeout=300.0),
        )
    return _PATIENT_CLIENTS[key]


_THINK_STRIP = None


@traced("patient")
def patient_chat(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    client=None,
    max_retries: int = 6,
) -> str:
    """Chat against the offline patient servers (or qianfan, r13).
    Strips any <think> block from the response (patient roles speak plainly)."""
    global _THINK_STRIP
    if PATIENT_BACKEND != "local":
        # eval口径: deepseek-v4-flash, thinking left ON (the eval client sends
        # no extra_body), 180s timeout, 16 retries with a FLAT 1s sleep. The
        # flat sleep matters — qianfan's own retry budget is what absorbs a
        # 429, and exponential backoff to 90s would idle a rollout GPU for a
        # minute and a half over one throttled patient turn.
        return qianfan_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model=PATIENT_QIANFAN_MODEL,
            disable_thinking=False,
            client=client,
            max_retries=_setting("PATIENT_MAX_RETRIES"),
            backoff=False,
        )
    import re
    import time
    import random
    from openai import APIConnectionError, APITimeoutError, APIStatusError

    transport_budget = os.environ.get("HARNESS_PATIENT_TRANSPORT_RETRIES")
    if transport_budget is not None:
        transport_budget = int(transport_budget)
        if transport_budget < 0:
            raise ValueError("HARNESS_PATIENT_TRANSPORT_RETRIES must be nonnegative")

    if _THINK_STRIP is None:
        _THINK_STRIP = re.compile(r"^.*?</think>\s*", re.S)
    client = client or patient_client()
    endpoints = [str(base).rstrip("/") for base in PATIENT_ENDPOINTS]
    original_base = str(getattr(client, "base_url", "")).rstrip("/")
    endpoint_start = endpoints.index(original_base) if original_base in endpoints else None
    if transport_budget is not None:
        client = client.with_options(max_retries=0)
    delay = 1.0
    max_retries = 1 + transport_budget if transport_budget is not None else attempts(max_retries)
    for attempt in range(max_retries):
        active_client = client
        if transport_budget is not None and attempt and endpoint_start is not None:
            base = endpoints[(endpoint_start + attempt) % len(endpoints)]
            active_client = patient_client(base=base).with_options(max_retries=0)
        try:
            resp = completion(
                active_client,
                trace_endpoint=str(getattr(active_client, "base_url", "unknown")),
                trace_attempt=attempt + 1,
                model=PATIENT_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens + 512,  # headroom for think tokens
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            txt = resp.choices[0].message.content or ""
            return _THINK_STRIP.sub("", txt).strip() if "</think>" in txt else txt.strip()
        except Exception as exc:
            retryable = isinstance(exc, (APIConnectionError, APITimeoutError)) or (
                isinstance(exc, APIStatusError)
                and (exc.status_code == 429 or exc.status_code >= 500)
            )
            if attempt == max_retries - 1 or not retryable:
                raise
            wait = random.uniform(1.0, 2.0) * delay if transport_budget is not None else delay
            event(
                "patient_transport_retry",
                transport_attempt=attempt + 1,
                next_transport_attempt=attempt + 2,
                max_attempts=max_retries,
                error_type=type(exc).__name__,
                delay_seconds=wait,
            )
            time.sleep(wait)
            delay = min(delay * 2, 30.0)
    raise RuntimeError("unreachable")


def qianfan_chat(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    model: str | None = None,
    disable_thinking: bool = True,
    client=None,
    max_retries: int = 8,
    backoff: bool = True,
    response_format=None,
    transport_retries: int | None = None,
) -> str:
    """One chat call; thinking disabled by default (cbt_agent_demo convention).
    Retries on rate limits / transient errors — exponentially by default,
    or at a flat PATIENT_RETRY_SLEEP when `backoff=False` (eval口径).

    Every call first takes a token from the process-shared RPM bucket
    (util.ratelimit): qianfan's deepseek-v4-flash allows 500 requests/min and
    a training step wants thousands. The bucket fails open, so a broken
    /dev/shm degrades to "no limiter", not "no training"."""
    import os
    import time

    if os.environ.get("HARNESS_C7") == "1":
        raise ValueError("C7 rejects unbudgeted cloud transport; use the budgeted v6 judge route")

    from harness_rl.schema.json_contract import prepare_request, validate_response

    schema = None
    if response_format is not None:
        messages, schema = prepare_request(messages, response_format)
        response_format = {"type": "json_object"}

    from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError

    from harness_rl.util.ratelimit import qianfan_bucket

    # bucket is PER MODEL: the patient/extractor (flash) and the judge (pro)
    # have separate qianfan quotas, so they must not share a token bucket
    bucket = qianfan_bucket(model or QIANFAN_MODEL)
    if transport_retries is not None and transport_retries < 0:
        raise ValueError("transport_retries must be nonnegative")
    if client is None:
        client = qianfan_client(max_retries=0 if transport_retries is not None else None)
    elif transport_retries is not None:
        # This loop owns the entire judge budget, including injected clients.
        client = client.with_options(max_retries=0)
    extra = {"thinking": {"type": "disabled"}} if disable_thinking else None
    # stagger concurrent agent processes so retries don't synchronize
    delay = (2.0 + (os.getpid() % 8) * 0.5) if backoff else _setting("PATIENT_RETRY_SLEEP")
    max_retries = 1 + transport_retries if transport_retries is not None else attempts(max_retries)
    for attempt in range(max_retries):
        if bucket is not None:
            bucket.acquire()
        try:
            resp = completion(
                client,
                trace_endpoint=str(getattr(client, "base_url", "unknown")),
                trace_attempt=attempt + 1,
                model=model or QIANFAN_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra,
                **({"response_format": response_format} if response_format is not None else {}),
            )
            if response_format is not None:
                if resp.choices[0].finish_reason != "stop":
                    raise ValueError("structured output incomplete")
                validate_response(resp.choices[0].message.content, schema)
            return resp.choices[0].message.content or ""
        except (RateLimitError, APITimeoutError, APIConnectionError):
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            if backoff:
                delay = min(delay * 2, 90.0)
        except APIError as e:
            if attempt == max_retries - 1 or getattr(e, "status_code", 500) < 500:
                raise
            time.sleep(delay)
            if backoff:
                delay = min(delay * 2, 90.0)
    raise RuntimeError("unreachable")


_JUDGE_CLIENTS: dict[str, object] = {}
_JUDGE_RR = None
_EMOTION_EXTRACTOR_CLIENTS: dict[str, object] = {}
_EMOTION_EXTRACTOR_RR = None


def _judge_local_client(base: str):
    """One cached client per endpoint (judge threads reuse connections)."""
    cli = _JUDGE_CLIENTS.get(base)
    if cli is None:
        import httpx
        from openai import OpenAI

        retries = 0 if "HARNESS_JUDGE_TRANSPORT_RETRIES" in os.environ else sdk_retries()
        cli = OpenAI(
            max_retries=retries,
            base_url=base,
            api_key="EMPTY",
            timeout=300.0,
            http_client=httpx.Client(trust_env=False, timeout=300.0),
        )
        _JUDGE_CLIENTS[base] = cli  # benign race: last writer wins
    return cli


def _judge_chat_local(
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    response_format=None,
    transport_retries: int | None = None,
    model: str | None = None,
) -> str:
    """Judge against the local SGLang servers (JUDGE_ENDPOINTS). Per-call
    round-robin over endpoints; thinking disabled (same convention as the
    patient path) and any <think> block stripped."""
    import itertools
    import random
    import re
    import time
    from openai import APIConnectionError, APITimeoutError, APIStatusError
    from harness_rl.util.judge_health import ensure_available, report_failure

    # A separate transport budget does not retry invalid/truncated judgments.
    # Unconfigured legacy callers retain their existing retry behavior.
    if transport_retries is not None and transport_retries < 0:
        raise ValueError("transport_retries must be nonnegative")
    transport_budget = judge_transport_retries() if transport_retries is None else transport_retries
    transport_only = formal() or transport_budget is not None
    max_attempts = attempts(max_retries)
    if transport_budget is not None:
        max_attempts = 1 + transport_budget

    from harness_rl.schema.json_contract import prepare_request, validate_response

    schema = None
    if response_format is not None:
        messages, schema = prepare_request(messages, response_format)
        response_format = {"type": "json_object"}
    extra = {"chat_template_kwargs": {"enable_thinking": False}}

    global _JUDGE_RR
    if _JUDGE_RR is None:
        _JUDGE_RR = itertools.count(os.getpid())  # offset spreads processes
    endpoint_start = next(_JUDGE_RR)
    delay = 1.0
    for attempt in range(max_attempts):
        ensure_available()
        # Other judge threads must not make a retry select the failed endpoint again.
        base = JUDGE_ENDPOINTS[(endpoint_start + attempt) % len(JUDGE_ENDPOINTS)]
        try:
            client = _judge_local_client(base)
            if transport_retries is not None:
                client = client.with_options(max_retries=0)
            resp = completion(
                client,
                trace_endpoint=base,
                trace_attempt=attempt + 1,
                model=JUDGE_MODEL if model is None else model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens + 512,  # headroom for stray think tokens
                extra_body=extra,
                **({"response_format": response_format} if response_format is not None else {}),
            )
            if resp.choices[0].finish_reason == "length":
                raise ValueError("judge output truncated: finish_reason=length")
            if response_format is not None:
                if resp.choices[0].finish_reason != "stop":
                    raise ValueError("structured output incomplete")
                validate_response(resp.choices[0].message.content, schema)
                return resp.choices[0].message.content
            txt = resp.choices[0].message.content or ""
            if "</think>" in txt:
                txt = re.sub(r"^.*?</think>\s*", "", txt, flags=re.S)
            return txt.strip()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            retryable = isinstance(exc, (APITimeoutError, APIConnectionError)) or (
                transport_budget is not None
                and isinstance(exc, APIStatusError)
                and (status == 429 or status >= 500)
            )
            exhausted = attempt == max_attempts - 1 or (transport_only and not retryable)
            fatal = report_failure(exc, attempt=attempt + 1, exhausted=exhausted, channel="generic")
            if fatal or exhausted:
                raise
            wait = random.uniform(2.0, 5.0) * delay if transport_only else delay
            wait = min(wait, 30.0)
            event(
                "judge_transport_retry",
                transport_attempt=attempt + 1,
                next_transport_attempt=attempt + 2,
                max_attempts=max_attempts,
                endpoint=base,
                next_endpoint=JUDGE_ENDPOINTS[
                    (endpoint_start + attempt + 1) % len(JUDGE_ENDPOINTS)
                ],
                error_type=type(exc).__name__,
                backoff_seconds=wait,
            )
            time.sleep(wait)
            delay = min(delay * 2, 30.0)
    raise RuntimeError("unreachable")


def emotion_extractor_chat(messages: list[dict], *, max_retries: int = 4) -> str:
    """Call the independently served emotion-SFT model.

    This deliberately does not reuse ``_judge_chat_local``: sharing that path
    made ``HARNESS_EXTRACTOR_MODEL`` a no-op for local inference and would make
    pointing extraction at a specialist replace every rubric judge as well.
    """
    import itertools
    import re
    import time

    if not EMOTION_EXTRACTOR_ENDPOINTS:
        raise RuntimeError("HARNESS_EMOTION_EXTRACTOR_ENDPOINTS is empty")

    global _EMOTION_EXTRACTOR_RR
    if _EMOTION_EXTRACTOR_RR is None:
        _EMOTION_EXTRACTOR_RR = itertools.count(os.getpid())
    delay = 1.0
    max_retries = attempts(max_retries)
    for attempt in range(max_retries):
        base = EMOTION_EXTRACTOR_ENDPOINTS[
            next(_EMOTION_EXTRACTOR_RR) % len(EMOTION_EXTRACTOR_ENDPOINTS)
        ]
        cli = _EMOTION_EXTRACTOR_CLIENTS.get(base)
        if cli is None:
            import httpx
            from openai import OpenAI

            cli = OpenAI(
                max_retries=sdk_retries(),
                base_url=base,
                api_key="EMPTY",
                timeout=300.0,
                http_client=httpx.Client(trust_env=False, timeout=300.0),
            )
            _EMOTION_EXTRACTOR_CLIENTS[base] = cli
        try:
            resp = completion(
                cli,
                trace_endpoint=base,
                trace_attempt=attempt + 1,
                model=EMOTION_EXTRACTOR_MODEL,
                messages=messages,
                temperature=0.0,
                max_tokens=_setting("EMOTION_EXTRACTOR_MAX_TOKENS"),
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            txt = resp.choices[0].message.content or ""
            if "</think>" in txt:
                txt = re.sub(r"^.*?</think>\s*", "", txt, flags=re.S)
            return txt.strip()
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise RuntimeError("unreachable")


def judge_chat(
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    client=None,
    max_retries: int = 6,
    response_format=None,
    transport_retries: int | None = None,
) -> str:
    """One reward-judge call. Temperature 0: judging must be as deterministic
    as possible so GSPO in-group reward differences reflect the policy, not
    judge sampling noise. Routes to local SGLang when HARNESS_JUDGE_ENDPOINTS
    is set in auto/local mode. C3 defaults to Qianfan; C5 uses local Qwen."""
    if os.environ.get("HARNESS_R19") == "1":
        from harness_rl.reward.r19_online import native_chat

        return native_chat(messages, max_tokens=max_tokens, response_format=response_format)
    if transport_retries is not None and transport_retries < 0:
        raise ValueError("transport_retries must be nonnegative")
    if JUDGE_BACKEND == "local" and not JUDGE_ENDPOINTS:
        raise ValueError("local judge requires HARNESS_JUDGE_ENDPOINTS")
    if JUDGE_BACKEND != "qianfan" and JUDGE_ENDPOINTS:
        return _judge_chat_local(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            **({"transport_retries": transport_retries} if transport_retries is not None else {}),
            **({"response_format": response_format} if response_format is not None else {}),
        )
    if os.getenv("HARNESS_JUDGE_SHARED_V6_QUOTA") == "1":
        from harness_rl.reward import v6_cloud

        if JUDGE_BACKEND != "qianfan" or JUDGE_MODEL != v6_cloud.settings()[0]:
            raise ValueError("shared v6 quota requires the same Qianfan judge model")
        return v6_cloud.chat(
            messages,
            max_tokens=max_tokens,
            response_format=response_format,
            numeric=False,
            temperature=temperature,
            transport_retries=judge_transport_retries()
            if transport_retries is None
            else transport_retries,
        )
    return qianfan_chat(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        model=JUDGE_MODEL,
        client=client,
        max_retries=max_retries,
        transport_retries=judge_transport_retries()
        if transport_retries is None
        else transport_retries,
        **({"response_format": response_format} if response_format is not None else {}),
    )


_EMOTION_BATCH_TOKENIZER = None

_EMOTION_BATCH_LOCK = threading.Lock()


def _emotion_batch_prompts(messages_batch):
    """Render precisely the serving tokenizer's original SFT chat interface."""
    global _EMOTION_BATCH_TOKENIZER
    with _EMOTION_BATCH_LOCK:
        if _EMOTION_BATCH_TOKENIZER is None:
            from transformers import AutoTokenizer

            path = os.environ.get("HARNESS_EMOTION_EXTRACTOR_TOKENIZER")
            if not path:
                raise ValueError("HARNESS_EMOTION_EXTRACTOR_TOKENIZER must be configured")
            _EMOTION_BATCH_TOKENIZER = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return [
            _EMOTION_BATCH_TOKENIZER.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for messages in messages_batch
        ]


def emotion_extractor_batch(messages_batch, *, response_format):
    """One local /v1/completions request for K independent SFT sequences.

    The SDK accepts prompt:list[str]. Each choice.index identifies exactly one
    input; max_tokens applies per sequence, not across the whole batch.
    No transport or application retry, and no generic-judge fallback.
    """
    if not 1 <= len(messages_batch) <= 6:
        raise ValueError("emotion batch must contain 1..6 prompts")
    if not EMOTION_EXTRACTOR_ENDPOINTS:
        raise RuntimeError("HARNESS_EMOTION_EXTRACTOR_ENDPOINTS is empty")
    import itertools
    import httpx
    from openai import OpenAI
    from harness_rl.schema.scoped_schema import grammar_for

    prompts = _emotion_batch_prompts(messages_batch)
    extra = {"ebnf": grammar_for(response_format)}
    event(
        "schema_compiled",
        response_format=response_format,
        arbitrary_whitespace=False,
        transport="ebnf",
        batch_mode="independent_prompts",
    )
    global _EMOTION_EXTRACTOR_RR
    if _EMOTION_EXTRACTOR_RR is None:
        _EMOTION_EXTRACTOR_RR = itertools.count(os.getpid())
    base = EMOTION_EXTRACTOR_ENDPOINTS[
        next(_EMOTION_EXTRACTOR_RR) % len(EMOTION_EXTRACTOR_ENDPOINTS)
    ]
    # Separate zero-retry cache key from the unchanged legacy chat path.
    cache_key = base + "#batch"
    cli = _EMOTION_EXTRACTOR_CLIENTS.get(cache_key)
    if cli is None:
        cli = OpenAI(
            max_retries=0,
            base_url=base,
            api_key="EMPTY",
            timeout=300.0,
            http_client=httpx.Client(trust_env=False, timeout=300.0),
        )
        _EMOTION_EXTRACTOR_CLIENTS[cache_key] = cli
    resp = completion(
        cli,
        trace_api="completions",
        trace_endpoint=base,
        trace_attempt=1,
        model=EMOTION_EXTRACTOR_MODEL,
        prompt=prompts,
        n=1,
        temperature=0.0,
        max_tokens=_setting("EMOTION_EXTRACTOR_MAX_TOKENS"),
        extra_body=extra,
    )
    choices = resp.choices
    if len(choices) != len(prompts) or sorted(c.index for c in choices) != list(
        range(len(prompts))
    ):
        raise ValueError("emotion batch choice indices are missing, duplicated or out of range")
    ordered = sorted(choices, key=lambda c: c.index)
    if any(c.finish_reason != "stop" for c in ordered):
        raise ValueError("emotion batch output incomplete: finish_reason must be stop")
    return [c.text.strip() for c in ordered]


_LAZY_SETTINGS = {
    "PATIENT_TIMEOUT": "HARNESS_PATIENT_TIMEOUT",
    "PATIENT_MAX_RETRIES": "HARNESS_PATIENT_MAX_RETRIES",
    "PATIENT_RETRY_SLEEP": "HARNESS_PATIENT_RETRY_SLEEP",
    "EMOTION_EXTRACTOR_MODE": "HARNESS_EMOTION_EXTRACTOR_MODE",
    "EMOTION_EXTRACTOR_MAX_TOKENS": "HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS",
    "EMOTION_EXTRACTOR_CONTEXT_LINES": "HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES",
}


def __getattr__(name: str):
    if name in _LAZY_SETTINGS:
        from harness_rl.settings import read_setting

        return read_setting(_LAZY_SETTINGS[name])
    raise AttributeError(name)


def _setting(name: str):
    # Existing injected client tests/deployments can still override attributes.
    return globals()[name] if name in globals() else __getattr__(name)
