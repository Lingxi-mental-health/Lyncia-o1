"""Durable R19 HTTP execution; unknown submissions are never automatically repeated."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator, cast
import uuid

from harness_rl.r19_ledger import index_directory, pending_write
from harness_rl.r19_wave import judge_guard, require_open_wave
from harness_rl.reward.r16_judge import RISK_EVIDENCE_FORMAT
from harness_rl.reward.r19_judge import retry_allowed
from harness_rl.schema.errors import ScoringInfrastructureError
from harness_rl.reward.r19_patient_judge import KEvidenceError
from harness_rl.schema.json_contract import regeneration_request, validation_feedback
from harness_rl.util.v6_quota import reservation_tokens

reserve_tokens = cast(Callable[..., int], reservation_tokens)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def private_write(path: Path, value: Any) -> None:
    """Atomic, fsynced restricted record. Callers hold the request lock."""
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


class ContentFiltered(ScoringInfrastructureError):
    """Provider explicitly withheld its judgment."""


class Executor:
    """Single request transaction with injectable HTTP and shared quota boundaries."""

    def __init__(
        self,
        root: Path,
        send: Callable[[dict[str, Any]], dict[str, Any]],
        quota: Any,
        *,
        response_model: str | None = None,
    ):
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or root.stat().st_mode & 0o077:
            raise ValueError("R19 ledger must be a private directory (0700)")
        self.root, self.send, self.quota = root.resolve(), send, quota
        self.response_model = response_model
        index_directory(self.root, create=True)

    def _persist(self, path: Path, record: dict[str, Any]) -> None:
        with pending_write(self.root, path.name):
            private_write(path, record)

    def usage(self, identity: str) -> dict[str, int]:
        """Report actual ledger attempts, including retries and missing usage."""
        path = self.root / (fingerprint(identity) + ".json")
        attempts = json.loads(path.read_text())["attempts"] if path.exists() else []
        usage = [a.get("response", {}).get("total_tokens") for a in attempts]
        known = [n for n in usage if type(n) is int and n >= 0]
        return dict(
            attempts=len(attempts),
            reported_tokens=sum(known),
            missing_usage=len(attempts) - len(known),
        )

    def execute(
        self, identity: str, body: dict[str, Any], validate: Callable[[str, str], Any]
    ) -> Any:
        """Persist every attempt, reuse completed responses, refuse uncertain outcomes."""
        path = self.root / (fingerprint(identity) + ".json")
        lock_path = path.with_suffix(".lock")
        if path.is_symlink() or lock_path.is_symlink():
            raise ValueError("R19 ledger symlink refused")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ScoringInfrastructureError("R19 request already in flight") from exc
            try:
                gate = os.environ.get("HARNESS_R19_WAVE_GATE")
                return self._locked(path, identity, body, validate, Path(gate) if gate else None)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _locked(
        self,
        path: Path,
        identity: str,
        body: dict[str, Any],
        validate: Callable[[str, str], Any],
        gate: Path | None,
    ) -> Any:
        digest = fingerprint(body)
        record = (
            json.loads(path.read_text())
            if path.exists()
            else {"identity": identity, "body_hash": digest, "request": body, "attempts": []}
        )
        if record["body_hash"] != digest:
            raise ScoringInfrastructureError("R19 request identity reused with changed input")
        history = record["attempts"]
        if history:
            last = history[-1]
            if (
                last["status"] in ("refusal", "permanent_4xx")
                and last.get("response", {}).get("finish_reason") == "content_filter"
            ):
                raise ContentFiltered("R19 provider content filter")
            if last["status"] == "success":
                if last["response"].get("model") != (self.response_model or body["model"]):
                    raise ScoringInfrastructureError("R19 cached response model identity changed")
                return validate(last["response"]["content"], last["response"]["finish_reason"])
            if last["status"] == "inflight" or not retry_allowed(
                attempts=len(history), outcome=last["status"]
            ):
                raise ScoringInfrastructureError(
                    "R19 unresolved or exhausted request; reconcile ledger"
                )
        while len(history) < 2:
            request = dict(body)
            if history and history[-1].get("validation_feedback"):
                request["messages"] = regeneration_request(
                    body["messages"], history[-1]["validation_feedback"]
                )
            cost = reserve_tokens(
                request["messages"], request["max_tokens"], request["response_format"]
            )
            require_open_wave(gate)
            _, reservation, _ = self.quota.reserve(cost)
            with judge_guard(gate):
                attempt: dict[str, Any] = {
                    "status": "inflight",
                    "reservation": reservation,
                    "started_at": time.time(),
                    "request": request,
                }
                history.append(attempt)
                self._persist(path, record)  # Durable BEFORE the HTTP side effect.
                try:
                    response = self.send(request)
                except (TimeoutError, ConnectionError, OSError) as exc:
                    attempt["status"] = "unknown_transport"
                    self._persist(path, record)
                    raise ScoringInfrastructureError("R19 transport outcome unknown") from exc
                attempt["response"] = response
                attempt["finished_at"] = time.time()
                status = response.get("status_code", 200)
                if status >= 500:
                    outcome = "settled_5xx"
                elif status >= 400:
                    outcome = "permanent_4xx"
                elif response.get("finish_reason") == "content_filter":
                    attempt["status"] = "refusal"
                    self._persist(path, record)
                    raise ContentFiltered("R19 provider content filter")
                elif response.get("refusal"):
                    outcome = "refusal"
                elif response.get("model") != (self.response_model or body["model"]):
                    outcome = "permanent_4xx"  # Configuration drift, never a reward.
                elif response.get("finish_reason") != "stop":
                    outcome = "truncated"
                else:
                    try:
                        result = validate(response["content"], response["finish_reason"])
                    except (ValueError, TypeError, KeyError) as exc:
                        outcome = "schema_error"
                        attempt["validation_error"] = type(exc).__name__
                        if isinstance(exc, ValueError):
                            feedback = validation_feedback(exc)
                            if isinstance(exc, KEvidenceError):
                                feedback = {"kind": "patient_k_evidence", "rule": str(exc)}
                            if RISK_EVIDENCE_FORMAT in body["messages"][0]["content"] and any(
                                rule["rule"] == "pattern" and rule["path"][-2:-1] == ["evidence"]
                                for rule in feedback.get("rules", [])
                            ):
                                feedback["instruction"] = RISK_EVIDENCE_FORMAT
                            attempt["validation_feedback"] = feedback
                    else:
                        attempt["status"] = "success"
                        self._persist(path, record)
                        usage = response.get("total_tokens")
                        if type(usage) is int and usage > 0:
                            self.quota.settle(reservation, usage)
                        return result
                attempt["status"] = outcome
                self._persist(path, record)
            if not retry_allowed(attempts=len(history), outcome=outcome):
                break
        raise ScoringInfrastructureError("R19 scoring failed; see restricted request ledger")


@contextmanager
def runtime_executor() -> Iterator[Executor]:
    """Own the HTTP client; reuse the R18 account/model rate ledger across processes."""
    import httpx
    from harness_rl.reward.v6_cloud import settings, quota, quota_limits, judge_base_url
    from harness_rl.reward.r19_dispatch import load_profile

    profile = load_profile(Path(os.environ["HARNESS_R19_PROFILE"]))
    model, key = cast(Callable[[], tuple[str, str]], settings)()
    if model != profile["model"]:
        raise ValueError("R19 profile and quota model differ")
    read_limits: Callable[[], tuple[int, int]] = quota_limits
    make_quota: Callable[[], Any] = quota
    if tuple(read_limits()) != (profile["rpm"], profile["tpm"]):
        raise ValueError("R19 quota configuration differs from profile")
    root = Path(os.environ["HARNESS_R19_LEDGER"])
    endpoint = judge_base_url() + "/chat/completions"
    with httpx.Client(trust_env=False, timeout=180.0) as client:

        def send(body: dict[str, Any]) -> dict[str, Any]:
            try:
                response = client.post(
                    endpoint,
                    headers={"Authorization": "Bearer " + key},
                    json=body,
                )
            except httpx.TransportError as exc:
                raise ConnectionError("R19 HTTP transport uncertain") from exc
            if response.status_code >= 400:
                return {"status_code": response.status_code}
            try:
                raw = response.json()
                choice = raw["choices"][0]
                message = choice["message"]
                return {
                    "status_code": response.status_code,
                    "model": raw.get("model"),
                    "response_id": raw.get("id"),
                    "content": message.get("content") or "",
                    "refusal": bool(message.get("refusal")),
                    "finish_reason": choice["finish_reason"],
                    "total_tokens": (raw.get("usage") or {}).get("total_tokens"),
                }
            except (ValueError, KeyError, IndexError, TypeError):
                return {"status_code": 200, "model": model, "content": "", "finish_reason": "stop"}

        yield Executor(root, send, make_quota(), response_model=profile.get("response_model"))


def native_chat(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Existing native component judges use the same ledger and no nested retry."""
    from harness_rl.reward.r19_dispatch import load_profile
    from harness_rl.schema.json_contract import prepare_request, validate_response

    profile = load_profile(Path(os.environ["HARNESS_R19_PROFILE"]))
    messages, schema = prepare_request(
        messages, response_format or {"type": "json_object"}, cloud_text=True
    )
    body = dict(
        model=profile["model"],
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
    )
    # Same logical native judgment is reused within this exact episode only.
    identity = os.environ["RELAX_SESSION_ID"] + ":native:" + fingerprint(body)

    def validate(content: str, finish: str) -> str:
        validate_response(content, schema)
        return content

    with runtime_executor() as executor:
        return cast(str, executor.execute(identity, body, validate))
