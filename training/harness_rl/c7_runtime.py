"""C7 window state and admission journal; no implicit service or GPU retries.

Atomic directory creation serializes processes on a verified filesystem. A
crashed holder leaves a lock requiring reconciliation; no lease is stolen.
Multinode/PFS semantics still require the deployment probe; tests are L1 only.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Iterator, Mapping

from harness_rl.schema.rubric_training import finite_number
from harness_rl.util.atomic_io import atomic_write_json, contained_path

STATES = ("prepared", "admitted", "trained", "evaluated", "committed")


def _window_path(root: Path, window_id: str) -> Path:
    if not isinstance(window_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", window_id
    ):
        raise ValueError("invalid window id")
    return contained_path(root, window_id + ".json")


@contextmanager
def _locked(root: Path, window_id: str, *, timeout: float = 30) -> Iterator[Path]:
    path = _window_path(root, window_id)
    root.mkdir(parents=True, exist_ok=True)
    # Some PFS mounts accept flock but only enforce it on the originating host.
    # Namespace creation must be atomic across clients; the nine-node probe
    # checks both exclusion and visibility before any training side effect.
    lock = contained_path(root, window_id + ".lockdir")
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "C7 journal lock timed out; reconcile holder before retry"
                ) from None
            time.sleep(min(0.01, timeout))
    try:
        yield path
    finally:
        lock.rmdir()


def _hash(value: object) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("a content SHA256 is required")


def publish_window(root: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Exclusively prepare a new window without overwriting prior run evidence."""
    for key in ("bundle_sha256", "checkpoint_sha256", "reference_sha256"):
        _hash(manifest[key])
    if manifest["state"] != "prepared" or manifest["updates"] != 25:
        raise ValueError("new windows must be prepared with 25 updates")
    if type(manifest["start_update"]) is not int or manifest["start_update"] < 0:
        raise ValueError("invalid window starting update")
    if not isinstance(manifest["run_id"], str) or not manifest["run_id"]:
        raise ValueError("run id is required")
    for key in ("remaining_api_tokens", "remaining_gpu_hours"):
        finite_number(manifest[key], key, 0, float("inf"))
        if manifest[key] <= 0:
            raise ValueError("positive remaining budget is required")
    if type(manifest["remaining_api_tokens"]) is not int:
        raise ValueError("token budget must be an integer")
    result = dict(manifest)
    result.update(groups={}, requests={}, transitions=[])
    with _locked(root, manifest["window_id"]) as path:
        if path.exists():
            raise FileExistsError("window already exists; reconcile instead of overwriting")
        atomic_write_json(path, result)
    return result


def transition_window(
    root: Path,
    window_id: str,
    expected: str,
    target: str,
    *,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        expected not in STATES
        or target not in STATES
        or STATES.index(target) != STATES.index(expected) + 1
    ):
        raise ValueError("invalid window transition")
    proof = dict(evidence or {})
    if target == "trained":
        _hash(proof.get("checkpoint"))
        _hash(proof.get("recovery_state"))
    if target == "evaluated":
        if proof.get("passed") is not True:
            raise ValueError("development evaluation has not passed")
        _hash(proof.get("report"))
    with _locked(root, window_id) as path:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["state"] != expected:
            raise ValueError("window state changed; reconcile before retry")
        if target == "committed" and any(
            r["status"] == "reserved" for r in record["requests"].values()
        ):
            raise ValueError("unreconciled request prevents window commit")
        record["state"] = target
        record["transitions"].append({"from": expected, "to": target, "evidence": proof})
        atomic_write_json(path, record)
    return record


def reconcile_window(root: Path, window_id: str) -> dict[str, Any]:
    with _locked(root, window_id) as path:
        record = json.loads(path.read_text(encoding="utf-8"))
    state = record["state"]
    action = (
        "restore_committed"
        if state == "committed"
        else "ready_for_admission"
        if state == "prepared"
        else "needs_reconciliation"
    )
    return {"action": action, "manifest": record}


def admit_group(
    root: Path,
    *,
    window_id: str,
    group_id: str,
    update: int,
    bundle_sha256: str,
    policy_identity: str,
    applicability_sha256: str | None = None,
) -> dict[str, Any]:
    """Called at actual leased-batch admission, never during speculative prefetch."""
    if (
        not isinstance(group_id, str)
        or not group_id
        or not isinstance(policy_identity, str)
        or not policy_identity
    ):
        raise ValueError("group and synchronized policy identity are required")
    if type(update) is not int:
        raise ValueError("actual admitted update is required")
    group_key = hashlib.sha256(group_id.encode()).hexdigest()
    with _locked(root, window_id) as path:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record["state"] != "admitted"
            or not record["start_update"] <= update < record["start_update"] + record["updates"]
        ):
            raise ValueError("group is outside the admitted window")
        if bundle_sha256 != record["bundle_sha256"]:
            raise ValueError("bundle identity drift")
        binding = dict(
            group_id=group_id,
            update=update,
            bundle_sha256=bundle_sha256,
            policy_identity=policy_identity,
            window_id=window_id,
        )
        if applicability_sha256 is not None:
            _hash(applicability_sha256)
            binding["applicability_sha256"] = applicability_sha256
        prior = record["groups"].get(group_key)
        if prior is not None and prior != binding:
            raise ValueError("group identity drift between workers")
        record["groups"][group_key] = binding
        atomic_write_json(path, record)
    return binding


def reserve_request(root: Path, window_id: str, request_id: str, tokens: int) -> None:
    if not isinstance(request_id, str) or not request_id or type(tokens) is not int or tokens <= 0:
        raise ValueError("request needs an identity and positive token reservation")
    with _locked(root, window_id) as path:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["state"] in ("evaluated", "committed"):
            raise ValueError("window no longer accepts requests")
        previous = record["requests"].get(request_id)
        if previous is not None:
            if previous["reserved"] != tokens:
                raise ValueError("request identity reused with a different reservation")
            return
        if tokens > record["remaining_api_tokens"]:
            raise ValueError("insufficient API budget")
        record["remaining_api_tokens"] -= tokens
        record["requests"][request_id] = dict(status="reserved", reserved=tokens)
        atomic_write_json(path, record)


def settle_request(root: Path, window_id: str, request_id: str, actual_tokens: int) -> None:
    if type(actual_tokens) is not int or actual_tokens < 0:
        raise ValueError("actual tokens must be nonnegative")
    with _locked(root, window_id) as path:
        record = json.loads(path.read_text(encoding="utf-8"))
        request = record["requests"][request_id]
        if request["status"] == "settled":
            if request["actual"] != actual_tokens:
                raise ValueError("conflicting request receipt")
            return
        if actual_tokens > request["reserved"]:
            raise ValueError("receipt exceeds reservation; reconcile cost overrun")
        record["remaining_api_tokens"] += request["reserved"] - actual_tokens
        request.update(status="settled", actual=actual_tokens)
        atomic_write_json(path, record)
