"""Patient role providers (architecture v0.3).

Facade::

    from user.providers import select_patient
    live = select_patient(registry, "platform_patient", "respond", streaming=True)
    env = select_patient(registry, "o1_patient", "init_environment", variant={"version": "v2"}, training_backend="verl_omni")
    session = select_patient(registry, "relax_patient", "native_session", variant={"backend": "local", "prompt": "legacy"})

Selection is shared with ``assistant.providers`` (same rules, same errors). The
training patients reject ``respond``; their original native objects are reachable
through ``native_session`` factories inside each member's own environment.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from runner.ports.roles import (NATIVE_SESSION, ProcessDialogueAgent, ProviderSelectionError, RoleProviders,
                                           RoleRequest, RoleSelection, load_handlers, session_factory)
from registry.catalog import ComponentRegistry

from .bindings import BINDINGS, NATIVE_IMPLEMENTATIONS

__all__ = ["BINDINGS", "NATIVE_IMPLEMENTATIONS", "NATIVE_SESSION", "ProcessDialogueAgent", "ProviderSelectionError",
           "RoleSelection", "load_handlers", "patient_providers", "select_patient", "session_factory"]


def patient_providers(registry: ComponentRegistry) -> RoleProviders:
    return RoleProviders(registry, BINDINGS)


def select_patient(registry: ComponentRegistry, component_id: str, operation: str = "respond", *,
                   version: Optional[str] = None, variant: Optional[Mapping[str, str]] = None, **capabilities: Any) -> RoleSelection:
    return patient_providers(registry).select(RoleRequest(role="patient", component_id=component_id, operation=operation,
                                                          version=version, variant=dict(variant or {}), **capabilities))
