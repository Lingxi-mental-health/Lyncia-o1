"""Training port (architecture v0.2 §4.3): native backends behind prepare/submit/collect/reconcile.

A ``TrainingBackend`` wraps one native trainer (Relax or VeRL-Omni). It never offers a
unified ``optimizer.step``: ``prepare`` hands the native builder its tasks, ``submit``
returns the native job id, ``collect`` and ``reconcile`` read the native job and its
checkpoints, ``export_model`` runs the backend's own exporter. The records defined
here (training job, submission, progress, checkpoint, model export) are the only
things that cross the boundary; tokens, masks, rewards and weights stay native.

A ``counselor.model-export/v1`` record is deliberately not a ``counselor.model/v1``
service manifest: it has no endpoint and no passed check, so ``validate_release``
rejects it and a deployment must verify a real candidate first.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Protocol

from registry.contracts import RegistryError, reject_secrets

from .jobs import ArtifactRef, PortError, RunContext, RunResult, RunSpec

JsonObject = Dict[str, Any]
TRAINING_JOB_SCHEMA = "counselor.training-job/v1"
SUBMISSION_SCHEMA = "counselor.training-submission/v1"
PROGRESS_SCHEMA = "counselor.training-progress/v1"
CHECKPOINT_SCHEMA = "counselor.checkpoint/v1"
MODEL_EXPORT_SCHEMA = "counselor.model-export/v1"
BACKENDS = ("relax", "verl_omni")
JOB_STATUSES = ("pending", "running", "succeeded", "failed", "stopped", "unknown")
CHECKPOINT_FORMATS = ("megatron-dist", "relax-lora", "hf-safetensors", "fsdp-shards", "unknown")
EXPORT_FORMATS = ("hf-peft-lora", "hf-safetensors")
# Keys that only a verified service manifest may carry; an export must never pretend to be one.
SERVICE_ONLY_KEYS = ("endpoint", "check", "protocol", "inference_config", "model_id", "auth_env")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
TRAINING_ROLES = ("policy_model", "patient", "trainer", "engine", "training_harness", "reward")


class TrainingError(ValueError):
    """A training record is malformed or claims more than its evidence supports."""


def _object(value: Any, where: str) -> JsonObject:
    if not isinstance(value, dict):
        raise TrainingError(f"{where}: expected object")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TrainingError(f"{where}: expected nonblank text")
    return value


def _sha(value: Any, where: str) -> str:
    if not isinstance(value, str) or not SHA256.match(value):
        raise TrainingError(f"{where}: expected SHA-256 hex")
    return value


def _keys(data: JsonObject, required: set, optional: set, where: str) -> None:
    missing, extra = required - data.keys(), data.keys() - required - optional
    if missing or extra:
        raise TrainingError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")


def _file_entries(value: Any, where: str) -> List[JsonObject]:
    if not isinstance(value, list):
        raise TrainingError(f"{where}: expected list")
    seen = set()
    for index, item in enumerate(value):
        entry = _object(item, f"{where}[{index}]")
        _keys(entry, {"path", "bytes", "sha256"}, set(), f"{where}[{index}]")
        path = _text(entry["path"], f"{where}[{index}].path")
        if path.startswith("/") or ".." in path.split("/"):
            raise TrainingError(f"{where}[{index}].path: must be relative and clean")
        if type(entry["bytes"]) is not int or entry["bytes"] < 0:
            raise TrainingError(f"{where}[{index}].bytes: expected non-negative integer")
        _sha(entry["sha256"], f"{where}[{index}].sha256")
        if path in seen:
            raise TrainingError(f"{where}: duplicate path {path}")
        seen.add(path)
    return value


def validate_training_job(record: Any) -> JsonObject:
    """Prepared native tasks plus the frozen identities of every training role."""
    data = _object(record, "training-job")
    _keys(data, {"schema_version", "backend", "prompt_data", "tasks", "identities", "native", "gaps", "submittable"},
          {"policy"}, "training-job")
    if data["schema_version"] != TRAINING_JOB_SCHEMA:
        raise TrainingError("training-job: unsupported schema_version")
    if data["backend"] not in BACKENDS:
        raise TrainingError(f"training-job.backend: expected one of {BACKENDS}")
    prompt = _object(data["prompt_data"], "training-job.prompt_data")
    _keys(prompt, {"uri", "sha256", "rows"}, set(), "training-job.prompt_data")
    _text(prompt["uri"], "training-job.prompt_data.uri")
    _sha(prompt["sha256"], "training-job.prompt_data.sha256")
    if type(prompt["rows"]) is not int or prompt["rows"] < 0:
        raise TrainingError("training-job.prompt_data.rows: expected non-negative integer")
    tasks = _object(data["tasks"], "training-job.tasks")
    _keys(tasks, {"uri", "sha256", "split_manifest_hash", "count", "state_hashes"}, set(), "training-job.tasks")
    _sha(tasks["sha256"], "training-job.tasks.sha256")
    _sha(tasks["split_manifest_hash"], "training-job.tasks.split_manifest_hash")
    if not isinstance(tasks["state_hashes"], list) or any(not SHA256.match(str(h)) for h in tasks["state_hashes"]):
        raise TrainingError("training-job.tasks.state_hashes: expected list of SHA-256")
    if type(tasks["count"]) is not int or tasks["count"] != len(tasks["state_hashes"]):
        raise TrainingError("training-job.tasks.count: must equal the number of state hashes")
    identities = _object(data["identities"], "training-job.identities")
    for role in TRAINING_ROLES:
        ref = _object(identities.get(role), f"training-job.identities.{role}")
        for key in ("id", "source_revision", "adaptor_hash", "config_hash"):
            _text(ref.get(key), f"training-job.identities.{role}.{key}")
    _object(data["native"], "training-job.native")
    if not isinstance(data["gaps"], list) or any(not isinstance(g, str) for g in data["gaps"]):
        raise TrainingError("training-job.gaps: expected list of text")
    if not isinstance(data["submittable"], bool):
        raise TrainingError("training-job.submittable: expected boolean")
    try:
        reject_secrets(data, "training-job")
    except RegistryError as exc:
        raise TrainingError(str(exc)) from exc
    return data


def validate_submission(record: Any) -> JsonObject:
    data = _object(record, "submission")
    _keys(data, {"schema_version", "backend", "run_id", "attempt", "request_id", "state", "launcher", "exp_home"},
          {"job_id", "dashboard", "started_at", "resolved_at", "resolution", "marker"}, "submission")
    if data["schema_version"] != SUBMISSION_SCHEMA:
        raise TrainingError("submission: unsupported schema_version")
    if data["state"] not in {"pending", "submitted", "not_submitted"}:
        raise TrainingError("submission.state: expected pending|submitted|not_submitted")
    if data["state"] == "submitted" and not isinstance(data.get("job_id"), str):
        raise TrainingError("submission: a submitted record needs its native job_id")
    return data


def validate_checkpoint(record: Any) -> JsonObject:
    """A native checkpoint manifest: shards hashed in place, weights never copied into the run."""
    data = _object(record, "checkpoint")
    _keys(data, {"schema_version", "backend", "job_id", "global_step", "format", "path", "shards", "shards_hash"},
          {"policy_revision", "produced_at", "note", "weights_dir"}, "checkpoint")
    if data["schema_version"] != CHECKPOINT_SCHEMA:
        raise TrainingError("checkpoint: unsupported schema_version")
    if data["backend"] not in BACKENDS:
        raise TrainingError("checkpoint.backend: unknown backend")
    _text(data["job_id"], "checkpoint.job_id")
    if type(data["global_step"]) is not int or data["global_step"] < 0:
        raise TrainingError("checkpoint.global_step: expected non-negative integer")
    if data["format"] not in CHECKPOINT_FORMATS:
        raise TrainingError(f"checkpoint.format: expected one of {CHECKPOINT_FORMATS}")
    _text(data["path"], "checkpoint.path")
    shards = _file_entries(data["shards"], "checkpoint.shards")
    if not shards:
        raise TrainingError("checkpoint.shards: a checkpoint without files is not a checkpoint")
    _sha(data["shards_hash"], "checkpoint.shards_hash")
    if "weights_dir" in data and data["weights_dir"] is not None:
        weights_dir = _text(data["weights_dir"], "checkpoint.weights_dir")
        if weights_dir.startswith("/") or ".." in weights_dir.split("/"):
            raise TrainingError("checkpoint.weights_dir: must be relative to the checkpoint path")
    return data


def validate_progress(record: Any) -> JsonObject:
    data = _object(record, "progress")
    _keys(data, {"schema_version", "backend", "job_id", "job_status", "global_step", "checkpoints", "episodes", "queried_at"},
          {"native_status", "message", "exp_home"}, "progress")
    if data["schema_version"] != PROGRESS_SCHEMA:
        raise TrainingError("progress: unsupported schema_version")
    if data["job_status"] not in JOB_STATUSES:
        raise TrainingError(f"progress.job_status: expected one of {JOB_STATUSES}")
    if data["global_step"] is not None and (type(data["global_step"]) is not int or data["global_step"] < 0):
        raise TrainingError("progress.global_step: expected non-negative integer or null")
    if not isinstance(data["checkpoints"], list):
        raise TrainingError("progress.checkpoints: expected list")
    _object(data["episodes"], "progress.episodes")
    return data


def validate_model_export(record: Any) -> JsonObject:
    """``counselor.model-export/v1``: real weight files with hashes, no endpoint, no check."""
    data = _object(record, "model-export")
    for key in SERVICE_ONLY_KEYS:
        if key in data:
            raise TrainingError(f"model-export: {key!r} belongs to a verified service manifest, not to an export")
    _keys(data, {"schema_version", "export_id", "backend", "checkpoint", "global_step", "format", "destination", "weights",
                 "export_revision", "tokenizer_revision", "template_hash", "base_model", "engine", "config_refs",
                 "native_command", "exported_at"}, {"native_output", "note"}, "model-export")
    if data["schema_version"] != MODEL_EXPORT_SCHEMA:
        raise TrainingError("model-export: unsupported schema_version")
    _text(data["export_id"], "model-export.export_id")
    if data["backend"] not in BACKENDS:
        raise TrainingError("model-export.backend: unknown backend")
    try:
        ArtifactRef.from_json(data["checkpoint"], "model-export.checkpoint")
    except PortError as exc:
        raise TrainingError(str(exc)) from exc
    if type(data["global_step"]) is not int or data["global_step"] < 0:
        raise TrainingError("model-export.global_step: expected non-negative integer")
    if data["format"] not in EXPORT_FORMATS:
        raise TrainingError(f"model-export.format: expected one of {EXPORT_FORMATS}")
    _text(data["destination"], "model-export.destination")
    if not _file_entries(data["weights"], "model-export.weights"):
        raise TrainingError("model-export.weights: an export without weight files is not a model")
    for key in ("export_revision", "tokenizer_revision", "template_hash"):
        _sha(data[key], f"model-export.{key}")
    base = _object(data["base_model"], "model-export.base_model")
    _text(base.get("path"), "model-export.base_model.path")
    _sha(base.get("files_hash"), "model-export.base_model.files_hash")
    _object(data["engine"], "model-export.engine")
    _object(data["config_refs"], "model-export.config_refs")
    if not isinstance(data["native_command"], list) or not data["native_command"] or any(not isinstance(a, str) for a in data["native_command"]):
        raise TrainingError("model-export.native_command: expected the argv of the native exporter")
    _text(data["exported_at"], "model-export.exported_at")
    try:
        reject_secrets(data, "model-export")
    except RegistryError as exc:
        raise TrainingError(str(exc)) from exc
    return data


class TrainingBackend(Protocol):
    """One native trainer; the stage runner calls these in order and never fabricates a step."""

    def prepare(self, spec: RunSpec, context: RunContext) -> ArtifactRef: ...
    def submit(self, spec: RunSpec, context: RunContext) -> str: ...
    def collect(self, job_id: str, context: RunContext) -> RunResult: ...
    def reconcile(self, context: RunContext) -> RunResult: ...
    def export_model(self, checkpoint: ArtifactRef, context: RunContext) -> ArtifactRef: ...
