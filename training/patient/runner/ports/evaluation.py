"""Evaluation port (architecture v0.2 §4.3): backends consume evaluation input bundles and emit results.

An ``EvaluationBackend`` is a ``StageAdapter`` whose artifacts are native evaluation
inputs, raw native scores and ``counselor.result/v1`` records. Native method files
remain the authoritative scoring evidence; the workspace only indexes them. Judge
configuration never carries secrets (env references only) and must say when the
judge is a stand-in so results can never be mistaken for a real scoring run.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from registry.contracts import RegistryError, reject_secrets

from .jobs import RunContext, RunResult, RunSpec, StageAdapter

JsonObject = Dict[str, Any]
INPUT_SCHEMAS = ("counselor.public/v1", "counselor.omni-input/v1", "counselor.psycheval-input/v1")
MODES = ("text", "audio", "video")


class EvaluationError(ValueError):
    """Evaluation inputs or judge configuration cannot be used as given."""


@dataclass(frozen=True)
class JudgeConfig:
    """Effective judge identity; ``stand_in`` marks offline stand-ins so evidence is labelled mock."""
    model: str
    temperature: float = 0.1
    api_base_url: Optional[str] = None
    api_key: Optional[JsonObject] = None  # {"env": NAME}
    aux_model: Optional[str] = None
    rps: Optional[float] = None
    api_concurrency: Optional[int] = None
    stand_in: bool = False
    extra: JsonObject = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: Any) -> "JudgeConfig":
        if not isinstance(data, dict) or not isinstance(data.get("model"), str) or not data["model"].strip():
            raise EvaluationError("judge.model is required")
        try:
            reject_secrets(data, "judge")
        except RegistryError as exc:
            raise EvaluationError(str(exc)) from exc
        known = {"model", "temperature", "api_base_url", "api_key", "aux_model", "rps", "api_concurrency", "stand_in"}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(model=data["model"], temperature=float(data.get("temperature", 0.1)), api_base_url=data.get("api_base_url"),
                   api_key=data.get("api_key"), aux_model=data.get("aux_model"), rps=data.get("rps"),
                   api_concurrency=data.get("api_concurrency"), stand_in=bool(data.get("stand_in", False)), extra=extra)

    def identity(self) -> JsonObject:
        """What a result records about the judge: no secret values, explicit stand-in flag."""
        data = asdict(self)
        data.pop("api_key", None)
        return {k: v for k, v in data.items() if v not in (None, {}, [])} | {"stand_in": self.stand_in}


@dataclass(frozen=True)
class EvaluationRequest:
    benchmark: str
    mode: str
    metrics: List[str]
    judge: JudgeConfig
    subject_revision: str
    inputs: List[JsonObject]

    def __post_init__(self) -> None:
        if self.benchmark not in {"OmniPsychoEval", "PsychEval"}:
            raise EvaluationError(f"unsupported benchmark {self.benchmark!r}")
        if self.mode not in MODES:
            raise EvaluationError(f"unsupported mode {self.mode!r}")
        if not isinstance(self.metrics, list):
            raise EvaluationError("metrics must be a list of method names")
        if not isinstance(self.subject_revision, str) or not self.subject_revision.strip():
            raise EvaluationError("subject_revision (the evaluated model identity) is required")
        for item in self.inputs:
            if not isinstance(item, dict) or item.get("schema_version") not in INPUT_SCHEMAS:
                raise EvaluationError(f"unsupported evaluation input: {item.get('schema_version') if isinstance(item, dict) else item!r}")


class EvaluationBackend(StageAdapter, Protocol):
    def validate(self, spec: RunSpec) -> None: ...
    def execute(self, spec: RunSpec, context: RunContext) -> RunResult: ...
    def reconcile(self, context: RunContext) -> RunResult: ...
