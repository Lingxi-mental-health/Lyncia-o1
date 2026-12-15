"""Injected workspace contracts and the failures the workspace adaptor translates.

Standard library only: the adaptor process may run before any harness dependency is
importable, and the workspace must never become an import of this repository.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Type

Handler = Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], Dict[str, Any]]

TRAINING_CONTRACT = (
    "CHECKPOINT_SCHEMA",
    "MODEL_EXPORT_SCHEMA",
    "PROGRESS_SCHEMA",
    "SUBMISSION_SCHEMA",
    "TRAINING_JOB_SCHEMA",
    "TRAINING_ROLES",
    "TrainingError",
    "validate_checkpoint",
    "validate_model_export",
    "validate_submission",
    "validate_training_job",
)


class BackendFailure(Exception):
    """A deterministic failure the backend can explain; ``retryable`` is an honest hint only."""

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


class BackendUnknown(BackendFailure):
    """The native side may have acted; the caller must reconcile instead of retrying."""


@dataclass(frozen=True)
class WorkspacePort:
    """What the workspace lends this backend for one adaptor call.

    ``training`` is the workspace training contract (``TRAINING_CONTRACT`` names: schemas,
    roles, ``TrainingError`` and validators). ``prepare_training_tasks`` / ``synthesis_error``
    are the visitor-split task builder and its failure type. ``source_identity(workspace,
    component_id)`` returns ``{"source_root": Path, "revision", "tree_hash", "dirty"}`` as the
    registry would freeze it and raises ``LookupError`` when it cannot be established.
    ``resolve_role(payload, role, operation, context)`` runs one declared configuration
    operation (e.g. the training patient's ``init_environment``) of the bound role in its own
    process on its frozen component configuration and returns that operation's result.
    """

    fingerprint: Callable[[Any], str]
    env_value: Callable[[Any, str], str]
    training: Any = None
    prepare_training_tasks: Optional[Callable[..., Dict[str, Any]]] = None
    synthesis_error: Type[Exception] = Exception
    source_identity: Optional[Callable[[Path, str], Dict[str, Any]]] = None
    resolve_role: Optional[Callable[[Dict[str, Any], str, str, Dict[str, Any]], Dict[str, Any]]] = (
        None
    )

    def require_training(self, who: str) -> Any:
        missing = [name for name in TRAINING_CONTRACT if not hasattr(self.training, name)]
        if missing or self.prepare_training_tasks is None:
            raise BackendFailure(
                "workspace_port",
                f"{who}: the workspace port lacks {missing or ['prepare_training_tasks']}",
            )
        return self.training


@contextmanager
def translated(failure: Type[Exception], unknown: Type[Exception]) -> Iterator[None]:
    """Re-raise backend failures as the adaptor protocol's ``failed`` / ``unknown`` exceptions."""
    try:
        yield
    except BackendUnknown as exc:
        raise unknown(exc.code, exc.message) from exc
    except BackendFailure as exc:
        raise failure(exc.code, exc.message, retryable=exc.retryable) from exc
