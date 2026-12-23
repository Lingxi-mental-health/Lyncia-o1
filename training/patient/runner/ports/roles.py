"""Role provider bindings and selection (architecture v0.3, reusable roles).

A *binding* says how one catalog component plays a dialogue role: which process
operations its thin ``.adaptor/<id>/entry.py`` wrapper serves, which original native
implementation it references, which native variants (patient version, prompt mode,
backend) it accepts and what it explicitly cannot do. *Selection* resolves a request
against the component registry and the binding and rejects, never degrades, an
unknown component, a role/kind mismatch, an undeclared operation, a descriptor or
variant version the binding was not written for, an undeclared capability or an
unsupported training backend.

Interfaces:

- ``dialogue`` -- ``open/respond/close`` through the process adapter protocol (the
  ``DialogueAgent`` port); ``ProcessDialogueAgent`` gives other modules a typed client.
- ``environment`` -- ``init_environment`` only: a training backend's native patient
  environment is version-bound for its launcher; it is not a remote dialogue.
- ``native_session`` -- the original native object (``reset``/``step``) constructed
  in-process inside that member's own environment; state lives in process memory and
  never crosses the process protocol.

Standard library plus the workspace ports only; nothing here imports member code.
This shared core lives beside the runner ports; role domains provide the native bindings.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from registry.catalog import ComponentRegistry
from registry.contracts import ComponentSpec, RegistryError, reject_secrets

JsonObject = Dict[str, Any]
ROLES = ("counselor", "patient")
INTERFACES = ("dialogue", "environment", "native_session")
NATIVE_SESSION = "native_session"
DIALOGUE_OPERATIONS = ("open", "respond", "close")
ENVIRONMENT_OPERATIONS = ("init_environment",)
INVENTORY_STATUSES = ("bound", "reference_only", "incompatible")


class ProviderSelectionError(ValueError):
    """A role request cannot be served as written; ``code`` names the rejected dimension."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class NativeReference:
    """A pointer to an original native implementation; never a copy of it."""
    source_root: Optional[str]  # workspace-relative member path; None when there is no native member
    module: str                 # import path or file inside the member ("" for a pure service protocol)
    symbol: str                 # class, function or endpoint family
    api: str                    # the native surface the provider drives
    note: str = ""

    def to_json(self) -> JsonObject:
        return {"source_root": self.source_root, "module": self.module, "symbol": self.symbol, "api": self.api, "note": self.note}


@dataclass(frozen=True)
class ProviderBinding:
    component_id: str
    role: str
    provider_version: str                     # descriptor version this binding was written against
    interfaces: Tuple[str, ...]
    operations: Tuple[str, ...]               # process operations; must equal the descriptor's
    native: Tuple[NativeReference, ...]
    handlers: Optional[str] = None            # "module:NAME" of the operation handler table, None if not owned here
    variants: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    variant_defaults: Mapping[str, str] = field(default_factory=dict)  # descriptor ``defaults`` key per variant
    session_factory: Optional[str] = None     # "module:function" building the native in-process session
    incompatibilities: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"{self.component_id}: role must be one of {ROLES}")
        unknown = [i for i in self.interfaces if i not in INTERFACES]
        if unknown or not self.interfaces:
            raise ValueError(f"{self.component_id}: interfaces must be a nonempty subset of {INTERFACES}")
        if (NATIVE_SESSION in self.interfaces) != (self.session_factory is not None):
            raise ValueError(f"{self.component_id}: native_session interface and session_factory go together")
        if "dialogue" in self.interfaces and not set(DIALOGUE_OPERATIONS) <= set(self.operations):
            raise ValueError(f"{self.component_id}: the dialogue interface needs open/respond/close")
        if "environment" in self.interfaces and "init_environment" not in self.operations:
            raise ValueError(f"{self.component_id}: the environment interface needs init_environment")
        for key in self.variant_defaults:
            if key not in self.variants:
                raise ValueError(f"{self.component_id}: default for undeclared variant {key}")

    def to_json(self) -> JsonObject:
        return {"component_id": self.component_id, "role": self.role, "provider_version": self.provider_version,
                "interfaces": list(self.interfaces), "operations": list(self.operations),
                "native": [n.to_json() for n in self.native], "handlers": self.handlers,
                "variants": {k: list(v) for k, v in self.variants.items()}, "session_factory": self.session_factory,
                "incompatibilities": list(self.incompatibilities)}


@dataclass(frozen=True)
class NativeRoleImplementation:
    """Inventory row for a native counselor/patient implementation found in a member."""
    name: str
    role: str
    native: NativeReference
    status: str                       # bound | reference_only | incompatible
    component_id: Optional[str] = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.role not in ROLES or self.status not in INVENTORY_STATUSES:
            raise ValueError(f"{self.name}: bad role or status")
        if self.status == "bound" and not self.component_id:
            raise ValueError(f"{self.name}: a bound implementation names its component")
        if self.status != "bound" and not self.reason:
            raise ValueError(f"{self.name}: an unbound implementation states why")

    def to_json(self) -> JsonObject:
        return {"name": self.name, "role": self.role, "native": self.native.to_json(), "status": self.status,
                "component_id": self.component_id, "reason": self.reason}


@dataclass(frozen=True)
class RoleRequest:
    role: str
    component_id: str
    operation: str                      # a process operation or "native_session"
    version: Optional[str] = None       # descriptor version: exact X.Y.Z or an X.Y series
    variant: Mapping[str, str] = field(default_factory=dict)
    modalities: Tuple[str, ...] = ("text",)
    multi_session: bool = False
    streaming: bool = False
    resume: bool = False
    training_backend: Optional[str] = None


@dataclass(frozen=True)
class RoleSelection:
    spec: ComponentSpec
    binding: ProviderBinding
    operation: str
    interface: str
    variant: Mapping[str, str]

    @property
    def component_id(self) -> str:
        return self.spec.id

    def effective_config(self, overrides: Optional[Mapping[str, Any]] = None) -> JsonObject:
        """Descriptor defaults < overrides, with the selected variant written to its config key.

        An override that contradicts the selected variant is rejected rather than
        silently winning, and credentials stay environment-variable references.
        """
        config: JsonObject = {**self.spec.defaults, **dict(overrides or {})}
        for key, value in self.variant.items():
            config_key = self.binding.variant_defaults.get(key, key)
            given = (overrides or {}).get(config_key)
            if given is not None and str(given) != value:
                raise ProviderSelectionError("variant_conflict", f"{self.spec.id}: config {config_key}={given!r} contradicts variant {key}={value!r}")
            config[config_key] = value
        try:
            reject_secrets(config, self.spec.id)
        except RegistryError as exc:
            raise ProviderSelectionError("bad_config", str(exc)) from exc
        return config

    def identity(self) -> JsonObject:
        """What a run records about the selected role (no paths, no secrets)."""
        return {"component_id": self.spec.id, "role": self.binding.role, "version": self.spec.version,
                "interface": self.interface, "operation": self.operation, "variant": dict(self.variant),
                "native": [n.to_json() for n in self.binding.native]}


def _version_matches(requested: str, actual: str) -> bool:
    parts = requested.split(".")
    if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise ProviderSelectionError("bad_version", f"version requirement {requested!r} must be X.Y or X.Y.Z")
    return actual.split(".")[:len(parts)] == parts


class RoleProviders:
    """Bindings of one or more roles over a component registry."""

    def __init__(self, registry: ComponentRegistry, bindings: Iterable[ProviderBinding]):
        self.registry = registry
        self.bindings: Dict[str, ProviderBinding] = {}
        for binding in bindings:
            if binding.component_id in self.bindings:
                raise ValueError(f"duplicate binding {binding.component_id}")
            self.bindings[binding.component_id] = binding

    def binding(self, component_id: str) -> ProviderBinding:
        try:
            return self.bindings[component_id]
        except KeyError:
            raise ProviderSelectionError("no_binding", f"{component_id}: no role provider binding") from None

    def select(self, request: RoleRequest) -> RoleSelection:
        if request.role not in ROLES:
            raise ProviderSelectionError("bad_role", f"role must be one of {ROLES}")
        try:
            spec = self.registry.get(request.component_id)
        except RegistryError as exc:
            raise ProviderSelectionError("unknown_component", str(exc)) from exc
        if spec.kind != request.role:
            raise ProviderSelectionError("role_mismatch", f"{spec.id} is kind {spec.kind}, not a {request.role}")
        binding = self.binding(spec.id)
        if binding.role != request.role:
            raise ProviderSelectionError("role_mismatch", f"{spec.id}: binding serves {binding.role}")
        if binding.provider_version != spec.version:
            raise ProviderSelectionError("version_drift", f"{spec.id}: descriptor {spec.version} but provider binding "
                                                          f"{binding.provider_version}; update the binding first")
        if request.version is not None and not _version_matches(request.version, spec.version):
            raise ProviderSelectionError("unsupported_version", f"{spec.id}: requested {request.version}, available {spec.version}")
        interface = self._interface(spec, binding, request.operation)
        variant = self._variant(spec, binding, request.variant)
        try:
            spec.requires_capability("modalities", list(request.modalities))
            for name in ("multi_session", "streaming", "resume"):
                spec.requires_capability(name, getattr(request, name))
            if request.training_backend is not None:
                spec.requires_capability("training_backends", [request.training_backend])
        except RegistryError as exc:
            raise ProviderSelectionError("unsupported_capability", str(exc)) from exc
        if interface != "dialogue" and request.training_backend is None and len(spec.capabilities["training_backends"]) != 1:
            raise ProviderSelectionError("unsupported_backend", f"{spec.id}: name the training backend explicitly")
        return RoleSelection(spec=spec, binding=binding, operation=request.operation, interface=interface, variant=variant)

    @staticmethod
    def _interface(spec: ComponentSpec, binding: ProviderBinding, operation: str) -> str:
        notes = "; ".join(binding.incompatibilities)
        if operation == NATIVE_SESSION:
            if NATIVE_SESSION not in binding.interfaces:
                raise ProviderSelectionError("unsupported_operation", f"{spec.id}: no in-process native session. {notes}".strip())
            return NATIVE_SESSION
        if operation not in spec.operations or operation not in binding.operations:
            raise ProviderSelectionError("unsupported_operation", f"{spec.id}: operation {operation!r} is not served. {notes}".strip())
        if not spec.configured:
            raise ProviderSelectionError("unconfigured", f"{spec.id}: registered but not configured")
        return "dialogue" if operation in DIALOGUE_OPERATIONS else "environment"

    @staticmethod
    def _variant(spec: ComponentSpec, binding: ProviderBinding, requested: Mapping[str, str]) -> Dict[str, str]:
        unknown = sorted(set(requested) - set(binding.variants))
        if unknown:
            raise ProviderSelectionError("unsupported_variant", f"{spec.id}: no variant dimension {unknown}")
        chosen: Dict[str, str] = {}
        for key, allowed in binding.variants.items():
            value = requested.get(key)
            if value is None and key in binding.variant_defaults:
                value = spec.defaults.get(binding.variant_defaults[key])
            if value is None:
                raise ProviderSelectionError("unsupported_variant", f"{spec.id}: variant {key} must be chosen from {list(allowed)}")
            if str(value) not in allowed:
                raise ProviderSelectionError("unsupported_variant", f"{spec.id}: {key}={value!r} is not one of {list(allowed)}")
            chosen[key] = str(value)
        return chosen

    def check(self) -> List[str]:
        """Descriptor/binding drift: every role component is bound and declares exactly the bound operations."""
        problems = []
        for role in ROLES:
            for spec in self.registry.by_kind(role):
                binding = self.bindings.get(spec.id)
                if binding is None:
                    continue  # role components of another facade are not this facade's concern
                if tuple(spec.operations) != binding.operations:
                    problems.append(f"{spec.id}: descriptor operations {spec.operations} != binding {list(binding.operations)}")
                if spec.version != binding.provider_version:
                    problems.append(f"{spec.id}: descriptor version {spec.version} != binding {binding.provider_version}")
                if binding.native and binding.native[0].source_root != spec.source_root:
                    problems.append(f"{spec.id}: primary native source {binding.native[0].source_root} != descriptor {spec.source_root}")
        for component_id in self.bindings:
            try:
                spec = self.registry.get(component_id)
            except RegistryError:
                problems.append(f"{component_id}: bound but missing from the catalog")
                continue
            if spec.kind != self.bindings[component_id].role:
                problems.append(f"{component_id}: bound as {self.bindings[component_id].role} but kind {spec.kind}")
        return problems

    def describe(self) -> List[JsonObject]:
        return [self.bindings[i].to_json() for i in sorted(self.bindings)]


def _load(reference: str) -> Any:
    module, _, name = reference.partition(":")
    return getattr(importlib.import_module(module), name)


def load_handlers(selection: RoleSelection) -> Dict[str, Callable[[JsonObject, JsonObject, JsonObject], JsonObject]]:
    """The owned operation handler table, for embedding in-process or for the thin entry wrapper."""
    if selection.binding.handlers is None:
        raise ProviderSelectionError("not_owned", f"{selection.component_id}: handlers live in the component's own adaptor; use the process protocol")
    handlers = _load(selection.binding.handlers)
    if tuple(handlers) != selection.binding.operations:
        raise ProviderSelectionError("version_drift", f"{selection.component_id}: handler table {sorted(handlers)} != binding operations")
    return handlers


def session_factory(selection: RoleSelection) -> Callable[..., Any]:
    if selection.interface != NATIVE_SESSION:
        raise ProviderSelectionError("unsupported_operation", f"{selection.component_id}: select operation native_session first")
    return _load(selection.binding.session_factory)


# --- native roots for in-process sessions ------------------------------------------------

_BOUND_ROOTS: Dict[str, str] = {}


def bind_native_root(root: Path, marker: str, *, owner: str) -> Path:
    """Put one member root on ``sys.path`` for an in-process native session.

    A process binds at most one member root: several repositories never share one
    ``sys.path`` (architecture rule). A second, different root is rejected.
    """
    root = Path(root).resolve()
    if not (root / marker).is_file():
        raise ProviderSelectionError("native_root", f"{owner}: {root} is not the native project (missing {marker})")
    namespace = Path(marker).parts[0]
    for name, module in list(sys.modules.items()):
        if name != namespace and not name.startswith(namespace + "."):
            continue
        origin = getattr(module, "__file__", None)
        if origin and not Path(origin).resolve().is_relative_to(root):
            raise ProviderSelectionError("native_root", f"{owner}: {namespace} is already imported from another checkout; "
                                                        "start a fresh process in the selected native environment")
    for bound, by in _BOUND_ROOTS.items():
        if bound != str(root):
            raise ProviderSelectionError("native_root", f"{owner}: this process already bound {by}'s native root; "
                                                        "run each member's session in its own process")
    _BOUND_ROOTS[str(root)] = owner
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


# --- typed DialogueAgent over the process protocol ----------------------------------------

class ProcessDialogueAgent:
    """The ``DialogueAgent`` port over a selected component's process adapter.

    Other modules (synthesis, evaluation) get typed ``open/respond/close`` without
    knowing a native API. Failed and unknown calls raise; nothing is fabricated.
    """

    def __init__(self, selection: RoleSelection, runtime: Mapping[str, str], workspace: Path, run_context: Any, *,
                 config: Optional[JsonObject] = None, environment: Optional[Mapping[str, str]] = None, timeout_s: int = 600):
        from runner.runtime.process import ProcessAdapter  # runtime layer, imported only when used

        if selection.interface != "dialogue":
            raise ProviderSelectionError("unsupported_operation", f"{selection.component_id}: not a dialogue selection")
        self.selection = selection
        self.context = run_context
        self.config = selection.effective_config(config)
        self.adapter = ProcessAdapter(selection.spec, dict(runtime), Path(workspace), timeout_s=timeout_s,
                                      environment=dict(environment) if environment is not None else None)
        self.last_result: Any = None

    def _call(self, operation: str, payload: JsonObject, request_id: Optional[str] = None) -> JsonObject:
        from runner.ports.dialogue import DialogueError

        result = self.adapter.call(operation, {**payload, "config": self.config}, self.context, request_id=request_id)
        self.last_result = result
        if result.status != "succeeded":
            error = result.error or {}
            raise DialogueError(f"{self.selection.component_id}.{operation} {result.status}: "
                                f"{error.get('code', 'unknown')}: {error.get('message', '')}")
        return result.payload

    def open(self, context: Any, state_ref: str) -> Any:
        from runner.ports.dialogue import SessionHandle

        payload = self._call("open", {"context": context.to_json(), "state_ref": state_ref}, context.request_id)
        return SessionHandle.from_json(payload.get("handle"))

    def respond(self, handle: Any, public_history: List[Any], request_id: str) -> Any:
        from runner.ports.dialogue import AgentReply

        payload = self._call("respond", {"handle": handle.to_json(), "public_history": [t.to_json() for t in public_history],
                                         "request_id": request_id}, request_id)
        reply = AgentReply.from_json(payload)
        expected = "counselor" if self.selection.binding.role == "counselor" else "client"
        if reply.turn.role != expected or reply.turn.turn_index != len(public_history):
            from runner.ports.dialogue import DialogueError
            raise DialogueError(f"{self.selection.component_id}: reply role/index {reply.turn.role}/{reply.turn.turn_index} "
                                f"!= {expected}/{len(public_history)}")
        return reply

    def close(self, handle: Any, reason: str) -> str:
        return str(self._call("close", {"handle": handle.to_json(), "reason": reason}).get("snapshot_ref", ""))
