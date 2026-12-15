"""Stage ports (architecture v0.2 §4.2–§4.3): run specs, artifact references, run context and results.

Plain dataclasses with strict JSON round-trips. Adapters implement ``StageAdapter``;
the runtime never imports member code to do so.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from registry.contracts import MODES, STAGES, RegistryError, reject_secrets

JsonObject = Dict[str, Any]
RUN_SPEC_SCHEMA = "counselor.run-spec/v1"
ARTIFACT_REF_SCHEMA = "counselor.artifact-ref/v1"
VISIBILITIES = ("public", "internal", "restricted")
RUN_STATUSES = ("planned", "running", "succeeded", "failed", "cancelled", "unknown")
END_REASONS = ("counselor_end", "patient_farewell", "turn_cap", "context_budget", "crisis_stop", "service_error")
# Roles every live run of a stage must bind (architecture v0.2 §5.1).
REQUIRED_BINDINGS: Dict[str, Dict[str, List[str]]] = {
    "synthesis": {"live": ["counselor", "patient", "pipeline", "dialogue_harness"],
                  "replay": ["pipeline"]},
    "training": {"live": ["policy_model", "patient", "trainer", "engine", "training_harness", "reward"],
                 "replay": ["trainer"]},
    "evaluation": {"live": ["subject", "patient", "dialogue_harness", "benchmark", "judge"],
                   "replay": ["subject", "benchmark", "judge"]},
    "deployment": {"live": ["subject", "serving", "consultation_harness", "web"],
                   "replay": ["subject", "serving"]},
}
# The binding whose component executes the stage through the process protocol.
EXECUTOR_ROLE = {"synthesis": "pipeline", "training": "trainer", "evaluation": "benchmark", "deployment": "serving"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PortError(ValueError):
    """A port value is malformed or violates a stage rule."""


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PortError(f"{where}: expected nonblank text")
    return value


def _fields(data: Any, required: set, optional: set, where: str) -> dict:
    if not isinstance(data, dict):
        raise PortError(f"{where}: expected object")
    missing, extra = required - data.keys(), data.keys() - required - optional
    if missing or extra:
        raise PortError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")
    return data


@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str
    uri: str
    sha256: str
    schema_version: str
    producer_run_id: str
    visibility: str

    @classmethod
    def from_json(cls, data: Any, where: str = "artifact") -> "ArtifactRef":
        _fields(data, {"artifact_id", "uri", "sha256", "schema_version", "producer_run_id", "visibility"}, set(), where)
        for key in ("artifact_id", "uri", "schema_version", "producer_run_id"):
            _text(data[key], f"{where}.{key}")
        if not SHA256.match(str(data["sha256"])):
            raise PortError(f"{where}.sha256: expected SHA-256 hex")
        if data["visibility"] not in VISIBILITIES:
            raise PortError(f"{where}.visibility: expected one of {VISIBILITIES}")
        return cls(**data)

    def to_json(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True)
class RunSpec:
    stage: str
    mode: str
    bindings: Dict[str, str]
    inputs: List[ArtifactRef]
    config: JsonObject
    parent_run_ids: List[str] = field(default_factory=list)
    schema_version: str = RUN_SPEC_SCHEMA

    @classmethod
    def from_json(cls, data: Any, where: str = "run-spec") -> "RunSpec":
        _fields(data, {"schema_version", "stage", "mode", "bindings", "inputs", "config"}, {"parent_run_ids"}, where)
        if data["schema_version"] != RUN_SPEC_SCHEMA:
            raise PortError(f"{where}: unsupported schema_version")
        if data["stage"] not in STAGES:
            raise PortError(f"{where}.stage: expected one of {STAGES}")
        if data["mode"] not in MODES:
            raise PortError(f"{where}.mode: expected one of {MODES}")
        bindings = data["bindings"]
        if not isinstance(bindings, dict) or not bindings:
            raise PortError(f"{where}.bindings: expected nonempty object role -> component id")
        for role, component in bindings.items():
            _text(role, f"{where}.bindings role")
            _text(component, f"{where}.bindings.{role}")
        if not isinstance(data["inputs"], list):
            raise PortError(f"{where}.inputs: expected list")
        inputs = [ArtifactRef.from_json(item, f"{where}.inputs[{i}]") for i, item in enumerate(data["inputs"])]
        if not isinstance(data["config"], dict):
            raise PortError(f"{where}.config: expected object")
        try:
            reject_secrets(data["config"], f"{where}.config")
        except RegistryError as exc:
            raise PortError(str(exc)) from exc
        parents = data.get("parent_run_ids", [])
        if not isinstance(parents, list) or any(not isinstance(p, str) for p in parents):
            raise PortError(f"{where}.parent_run_ids: expected list of run ids")
        return cls(stage=data["stage"], mode=data["mode"], bindings=dict(bindings), inputs=inputs,
                   config=dict(data["config"]), parent_run_ids=list(parents))

    def to_json(self) -> JsonObject:
        return {"schema_version": self.schema_version, "stage": self.stage, "mode": self.mode,
                "bindings": dict(self.bindings), "inputs": [a.to_json() for a in self.inputs],
                "config": dict(self.config), "parent_run_ids": list(self.parent_run_ids)}

    def missing_bindings(self) -> List[str]:
        return [role for role in REQUIRED_BINDINGS[self.stage][self.mode] if role not in self.bindings]

    def missing_live_bindings(self) -> List[str]:
        """Roles a live run would need; a replay may omit them but then is never ``complete``."""
        return [role for role in REQUIRED_BINDINGS[self.stage]["live"] if role not in self.bindings]

    def executor(self) -> str:
        role = EXECUTOR_ROLE[self.stage]
        if role not in self.bindings:
            raise PortError(f"{self.stage}: executor binding {role!r} is missing")
        return self.bindings[role]


@dataclass(frozen=True)
class RunContext:
    run_id: str
    attempt: int
    run_dir: str
    manifest_path: str
    event_path: str

    def to_json(self) -> JsonObject:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Any) -> "RunContext":
        _fields(data, {"run_id", "attempt", "run_dir", "manifest_path", "event_path"}, set(), "run-context")
        if type(data["attempt"]) is not int or data["attempt"] < 0:
            raise PortError("run-context.attempt: expected non-negative integer")
        return cls(**data)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    attempt: int
    status: str
    artifacts: List[ArtifactRef]
    error: Optional[JsonObject] = None

    def __post_init__(self) -> None:
        if self.status not in RUN_STATUSES:
            raise PortError(f"run-result.status: expected one of {RUN_STATUSES}")

    def to_json(self) -> JsonObject:
        return {"run_id": self.run_id, "attempt": self.attempt, "status": self.status,
                "artifacts": [a.to_json() for a in self.artifacts], "error": self.error}


@dataclass(frozen=True)
class DialogueSpec:
    """Composition of one counselor and one patient for synthesis or evaluation dialogue."""
    counselor_id: str
    patient_id: str
    first_speaker: str
    max_counselor_turns: int
    max_sessions: int
    timeout_s: int
    purpose: str
    crisis_policy: str

    def __post_init__(self) -> None:
        for key in ("max_counselor_turns", "max_sessions", "timeout_s"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise PortError(f"dialogue.{key}: expected positive integer")
        if self.first_speaker not in {"counselor", "client"}:
            raise PortError("dialogue.first_speaker: expected counselor|client")
        if self.purpose not in {"synthesis", "evaluation"}:
            raise PortError("dialogue.purpose: expected synthesis|evaluation")
        if self.crisis_policy not in {"record", "stop"}:
            raise PortError("dialogue.crisis_policy: must be declared as record|stop in the recipe")

    @classmethod
    def from_json(cls, data: Any) -> "DialogueSpec":
        _fields(data, {"counselor_id", "patient_id", "first_speaker", "max_counselor_turns", "max_sessions",
                       "timeout_s", "purpose", "crisis_policy"}, set(), "dialogue")
        return cls(**data)

    def to_json(self) -> JsonObject:
        return asdict(self)


class StageAdapter(Protocol):
    def validate(self, spec: RunSpec) -> None: ...
    def execute(self, spec: RunSpec, context: RunContext) -> RunResult: ...
    def reconcile(self, context: RunContext) -> RunResult: ...
