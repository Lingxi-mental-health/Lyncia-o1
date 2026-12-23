"""Deployment port (architecture v0.2 §4.3): candidate → verify → model-service manifest → activate.

A ``DeploymentAdapter`` consumes a ``counselor.model-export/v1`` reference (or an
already verified ``counselor.model/v1`` manifest), prepares a candidate deployment
without touching live traffic, verifies the candidate endpoint with real identity,
protocol and response checks, and only then builds the existing ``counselor.model/v1``
service manifest (``check.status=passed``). ``activate`` accepts nothing but a manifest
whose hash matches fresh verification evidence; stand-in evidence (offline stubs,
``mode=replay``) can never activate a live deployment. The records below carry that
evidence; user sessions and memory stay inside the Web product.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Protocol

from registry.contracts import RegistryError, reject_secrets

from .jobs import ArtifactRef, PortError, RunContext, RunResult, RunSpec

JsonObject = Dict[str, Any]
CANDIDATE_SCHEMA = "counselor.candidate-deployment/v1"
VERIFICATION_SCHEMA = "counselor.verification/v1"
DEPLOYMENT_SCHEMA = "counselor.deployment/v1"
SERVICE_MANIFEST_SCHEMA = "counselor.model/v1"
MODEL_EXPORT_SCHEMA = "counselor.model-export/v1"
DEPLOYMENT_ROLES = ("subject", "serving", "consultation_harness", "web")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


class DeploymentError(ValueError):
    """A deployment record is malformed or activation is not allowed by its evidence."""


def _object(value: Any, where: str) -> JsonObject:
    if not isinstance(value, dict):
        raise DeploymentError(f"{where}: expected object")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeploymentError(f"{where}: expected nonblank text")
    return value


def _sha(value: Any, where: str) -> str:
    if not isinstance(value, str) or not SHA256.match(value):
        raise DeploymentError(f"{where}: expected SHA-256 hex")
    return value


def _keys(data: JsonObject, required: set, optional: set, where: str) -> None:
    missing, extra = required - data.keys(), data.keys() - required - optional
    if missing or extra:
        raise DeploymentError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")


def _ref(value: Any, where: str) -> ArtifactRef:
    try:
        return ArtifactRef.from_json(value, where)
    except PortError as exc:
        raise DeploymentError(str(exc)) from exc


def parse_time(value: str) -> float:
    try:
        return time.mktime(time.strptime(value, TIME_FORMAT))
    except (TypeError, ValueError) as exc:
        raise DeploymentError(f"timestamp {value!r} is not {TIME_FORMAT}") from exc


def now_text() -> str:
    return time.strftime(TIME_FORMAT)


def validate_candidate(record: Any) -> JsonObject:
    """A prepared candidate: configuration and native artifact checks, no endpoint claim."""
    data = _object(record, "candidate")
    _keys(data, {"schema_version", "candidate_id", "serving", "model", "endpoint", "environment", "native_check", "launch", "status",
                 "created_at", "gaps"}, {"stage_config", "source", "note"}, "candidate")
    if data["schema_version"] != CANDIDATE_SCHEMA:
        raise DeploymentError("candidate: unsupported schema_version")
    _text(data["candidate_id"], "candidate.candidate_id")
    serving = _object(data["serving"], "candidate.serving")
    _text(serving.get("id"), "candidate.serving.id")
    model = _object(data["model"], "candidate.model")
    _text(model.get("name"), "candidate.model.name")
    _text(model.get("path"), "candidate.model.path")
    _sha(model.get("files_hash"), "candidate.model.files_hash")
    if "export" in model and model["export"] is not None:
        _ref(model["export"], "candidate.model.export")
    if "reused_manifest" in model and model["reused_manifest"] is not None:
        _ref(model["reused_manifest"], "candidate.model.reused_manifest")
    endpoint = _object(data["endpoint"], "candidate.endpoint")
    _text(endpoint.get("base_url"), "candidate.endpoint.base_url")
    if endpoint.get("verified") is not False:
        raise DeploymentError("candidate.endpoint.verified: a candidate is never verified; verify produces the service manifest")
    _object(data["environment"], "candidate.environment")
    launch = _object(data["launch"], "candidate.launch")
    if launch.get("started") not in (False, True):
        raise DeploymentError("candidate.launch.started: expected boolean")
    if data["status"] != "prepared":
        raise DeploymentError("candidate.status: expected 'prepared'")
    _text(data["created_at"], "candidate.created_at")
    if not isinstance(data["gaps"], list) or any(not isinstance(g, str) for g in data["gaps"]):
        raise DeploymentError("candidate.gaps: expected list of text")
    try:
        reject_secrets(data, "candidate")
    except RegistryError as exc:
        raise DeploymentError(str(exc)) from exc
    return data


def validate_verification(record: Any) -> JsonObject:
    """Evidence of real probes against one candidate endpoint, bound to the manifest hash."""
    data = _object(record, "verification")
    _keys(data, {"schema_version", "candidate_id", "manifest_sha256", "checked_at", "mode", "stand_in", "max_age_s", "endpoint",
                 "served_model", "probes", "status"}, {"note", "native_smoke"}, "verification")
    if data["schema_version"] != VERIFICATION_SCHEMA:
        raise DeploymentError("verification: unsupported schema_version")
    _text(data["candidate_id"], "verification.candidate_id")
    _sha(data["manifest_sha256"], "verification.manifest_sha256")
    parse_time(_text(data["checked_at"], "verification.checked_at"))
    if data["mode"] not in {"live", "replay"}:
        raise DeploymentError("verification.mode: expected live|replay")
    if not isinstance(data["stand_in"], bool):
        raise DeploymentError("verification.stand_in: expected boolean")
    if type(data["max_age_s"]) is not int or data["max_age_s"] <= 0:
        raise DeploymentError("verification.max_age_s: expected positive integer (recipe verification_max_age_s)")
    _text(data["endpoint"], "verification.endpoint")
    _text(data["served_model"], "verification.served_model")
    probes = _object(data["probes"], "verification.probes")
    if not probes:
        raise DeploymentError("verification.probes: at least one real probe is required")
    if data["status"] not in {"passed", "failed"}:
        raise DeploymentError("verification.status: expected passed|failed")
    return data


def validate_deployment(record: Any) -> JsonObject:
    """A deployment binding: which verified service the Web now routes new sessions to."""
    data = _object(record, "deployment")
    _keys(data, {"schema_version", "deployment_id", "mode", "test_deployment", "service_manifest", "service_manifest_sha256", "verification",
                 "web", "harness", "activated_at", "session_binding", "previous"}, {"rollback_of", "note"}, "deployment")
    if data["schema_version"] != DEPLOYMENT_SCHEMA:
        raise DeploymentError("deployment: unsupported schema_version")
    _text(data["deployment_id"], "deployment.deployment_id")
    if data["mode"] not in {"live", "replay"}:
        raise DeploymentError("deployment.mode: expected live|replay")
    if not isinstance(data["test_deployment"], bool):
        raise DeploymentError("deployment.test_deployment: expected boolean")
    if data["mode"] == "replay" and not data["test_deployment"]:
        raise DeploymentError("deployment: a replay deployment is a test deployment")
    _ref(data["service_manifest"], "deployment.service_manifest")
    _sha(data["service_manifest_sha256"], "deployment.service_manifest_sha256")
    _ref(data["verification"], "deployment.verification")
    web = _object(data["web"], "deployment.web")
    for key in ("base_url", "model_id", "release_id"):
        _text(web.get(key), f"deployment.web.{key}")
    harness = _object(data["harness"], "deployment.harness")
    for key in ("release_id", "harness_profile", "harness_digest"):
        _text(harness.get(key), f"deployment.harness.{key}")
    parse_time(_text(data["activated_at"], "deployment.activated_at"))
    _text(data["session_binding"], "deployment.session_binding")
    if data["previous"] is not None:
        _object(data["previous"], "deployment.previous")
    try:
        reject_secrets(data, "deployment")
    except RegistryError as exc:
        raise DeploymentError(str(exc)) from exc
    return data


def activation_allowed(manifest_sha256: str, verification: JsonObject, *, mode: str, max_age_s: int,
                       now: Optional[float] = None) -> List[str]:
    """Reasons activation must be refused; empty means the manifest may be activated in ``mode``."""
    reasons: List[str] = []
    record = validate_verification(verification)
    if record["status"] != "passed":
        reasons.append("verification_failed: the candidate did not pass its checks")
    if record["manifest_sha256"] != manifest_sha256:
        reasons.append("manifest_mismatch: the manifest is not the one that was verified")
    if type(max_age_s) is not int or max_age_s <= 0:
        reasons.append("max_age_invalid: verification_max_age_s must be a positive integer")
    else:
        age = (now if now is not None else time.time()) - parse_time(record["checked_at"])
        if age > max_age_s:
            reasons.append(f"verification_expired: evidence is {int(age)}s old, older than {max_age_s}s; verify again")
    if mode == "live" and (record["stand_in"] or record["mode"] != "live"):
        reasons.append("stand_in_evidence: offline or replay verification cannot activate a live deployment")
    if mode == "live":
        identity = record["probes"].get("runtime_identity")
        if not isinstance(identity, dict) or identity.get("status") != "passed" or identity.get("authenticated") is not True:
            reasons.append("runtime_identity_unavailable: live activation requires authenticated loaded-checkpoint evidence; legacy model-name checks are insufficient")
    if mode not in {"live", "replay"}:
        reasons.append(f"mode_invalid: {mode}")
    return reasons


class DeploymentAdapter(Protocol):
    def prepare(self, spec: RunSpec, context: RunContext) -> ArtifactRef: ...
    def verify(self, manifest: ArtifactRef, context: RunContext) -> ArtifactRef: ...
    def activate(self, manifest: ArtifactRef, context: RunContext) -> RunResult: ...
