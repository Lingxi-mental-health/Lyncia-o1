"""Registry contracts (architecture v0.2 §4.1, §5.2): component descriptors, frozen references, run manifests.

Standard library only. Nothing here imports domain code, resolves interpreters or
contacts a service; these are the JSON shapes that every other layer agrees on.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

JsonObject = Dict[str, Any]

COMPONENT_SCHEMA = "counselor.component/v1"
COMPONENT_REF_SCHEMA = "counselor.component-ref/v1"
CATALOG_SCHEMA = "counselor.catalog/v1"
RUN_MANIFEST_SCHEMA = "counselor.run-manifest/v1"
ADAPTER_REQUEST_SCHEMA = "counselor.adapter-request/v1"
ADAPTER_RESPONSE_SCHEMA = "counselor.adapter-response/v1"

KINDS = ("counselor", "patient", "model", "synthesis", "trainer", "benchmark", "demo", "harness", "engine")
OPERATIONS_BY_KIND: Dict[str, tuple] = {
    "counselor": ("open", "respond", "close"),
    "patient": ("open", "respond", "close", "init_environment"),
    "model": ("describe", "verify"),
    "synthesis": ("validate", "execute", "reconcile"),
    "trainer": ("prepare", "submit", "collect", "reconcile", "export_model"),
    "benchmark": ("validate", "execute", "reconcile"),
    "demo": ("prepare", "verify", "activate"),
    "harness": ("validate", "execute", "reconcile"),
    "engine": (),
}
CAPABILITY_KEYS = ("modalities", "multi_session", "streaming", "resume", "training_backends")
MODALITIES = ("text", "audio", "video")
STAGES = ("synthesis", "training", "evaluation", "deployment")
MODES = ("live", "replay")
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
SECRET_KEYS = {"api_key", "apikey", "authorization", "password", "secret", "access_token", "token", "private_key"}


class RegistryError(ValueError):
    """A descriptor, catalog, reference or manifest cannot be used as written."""


def fingerprint(value: Any) -> str:
    """Canonical JSON SHA-256; the same rule as runner.contracts.fingerprint."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RegistryError(f"{where}: expected nonblank text")
    return value


def _relative_path(value: Any, where: str) -> str:
    text = _text(value, where)
    parts = text.replace("\\", "/").split("/")
    if text.startswith("/") or ".." in parts or any(p == "" for p in parts):
        raise RegistryError(f"{where}: must be a clean workspace-relative path, got {text!r}")
    return text


def reject_secrets(value: Any, where: str = "config") -> None:
    """Secrets travel as environment-variable names, never as values."""
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in SECRET_KEYS and not (isinstance(item, dict) and set(item) == {"env"}):
                raise RegistryError(f"{where}.{key}: credentials belong in the environment; reference them as {{'env': NAME}}")
            if isinstance(item, dict) and set(item) == {"env"}:
                if not isinstance(item["env"], str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", item["env"]):
                    raise RegistryError(f"{where}.{key}: env reference must be an environment-variable name")
                continue
            reject_secrets(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_secrets(item, f"{where}[{index}]")


@dataclass(frozen=True)
class ComponentSpec:
    """One `.adaptor/<id>/component.json`; the attribute source for a component."""
    id: str
    kind: str
    version: str
    api_version: str
    source_root: Optional[str]
    adaptor_root: str
    operations: List[str]
    capabilities: JsonObject
    dependencies: List[str]
    runtime_ref: str
    entrypoint: List[str]
    read_only: bool
    schema_version: str = COMPONENT_SCHEMA
    purpose: str = ""
    source_ownership: str = "first_party"
    native_entrypoints: List[str] = field(default_factory=list)
    assets: List[str] = field(default_factory=list)
    defaults: JsonObject = field(default_factory=dict)
    remote: bool = False
    configured: bool = False

    @classmethod
    def from_json(cls, data: Any, where: str = "component") -> "ComponentSpec":
        if not isinstance(data, dict):
            raise RegistryError(f"{where}: expected object")
        if data.get("schema_version") != COMPONENT_SCHEMA:
            raise RegistryError(f"{where}: unsupported schema_version")
        required = {"id", "kind", "version", "api_version", "source_root", "adaptor_root", "operations",
                    "capabilities", "dependencies", "runtime_ref", "entrypoint", "read_only"}
        optional = {"schema_version", "purpose", "source_ownership", "native_entrypoints", "assets", "defaults",
                    "remote", "configured"}
        missing, extra = required - data.keys(), data.keys() - required - optional
        if missing or extra:
            raise RegistryError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")
        identifier = _text(data["id"], f"{where}.id")
        if not ID_PATTERN.match(identifier):
            raise RegistryError(f"{where}.id: must match {ID_PATTERN.pattern}")
        if data["kind"] not in KINDS:
            raise RegistryError(f"{where}.kind: unknown kind {data['kind']!r}")
        if not VERSION_PATTERN.match(_text(data["version"], f"{where}.version")):
            raise RegistryError(f"{where}.version: expected X.Y.Z")
        if data["api_version"] != ADAPTER_REQUEST_SCHEMA:
            raise RegistryError(f"{where}.api_version: expected {ADAPTER_REQUEST_SCHEMA}")
        source_root = None if data["source_root"] is None else _relative_path(data["source_root"], f"{where}.source_root")
        adaptor_root = _relative_path(data["adaptor_root"], f"{where}.adaptor_root")
        operations = data["operations"]
        if not isinstance(operations, list) or any(not isinstance(op, str) for op in operations):
            raise RegistryError(f"{where}.operations: expected list of names")
        allowed = OPERATIONS_BY_KIND[data["kind"]]
        for op in operations:
            if op not in allowed:
                raise RegistryError(f"{where}.operations: {op!r} is not an operation of kind {data['kind']}")
        if len(set(operations)) != len(operations):
            raise RegistryError(f"{where}.operations: duplicated operation")
        capabilities = data["capabilities"]
        if not isinstance(capabilities, dict) or set(capabilities) != set(CAPABILITY_KEYS):
            raise RegistryError(f"{where}.capabilities: must declare exactly {list(CAPABILITY_KEYS)}")
        if (not isinstance(capabilities["modalities"], list) or not capabilities["modalities"]
                or any(m not in MODALITIES for m in capabilities["modalities"])):
            raise RegistryError(f"{where}.capabilities.modalities: expected nonempty subset of {MODALITIES}")
        for key in ("multi_session", "streaming", "resume"):
            if not isinstance(capabilities[key], bool):
                raise RegistryError(f"{where}.capabilities.{key}: expected boolean")
        if not isinstance(capabilities["training_backends"], list):
            raise RegistryError(f"{where}.capabilities.training_backends: expected list")
        dependencies = data["dependencies"]
        if not isinstance(dependencies, list) or any(not ID_PATTERN.match(str(d)) for d in dependencies):
            raise RegistryError(f"{where}.dependencies: expected list of component ids")
        if identifier in dependencies:
            raise RegistryError(f"{where}.dependencies: a component cannot depend on itself")
        entrypoint = data["entrypoint"]
        if (not isinstance(entrypoint, list) or len(entrypoint) < 2 or entrypoint[0] != "{python}"
                or not isinstance(entrypoint[1], str) or not entrypoint[1].startswith("{adaptor}/")
                or any(not isinstance(a, str) for a in entrypoint)):
            raise RegistryError(f"{where}.entrypoint: expected ['{{python}}', '{{adaptor}}/entry.py', ...]")
        for argument in entrypoint:
            stripped = argument.replace("{python}", "").replace("{adaptor}", "")
            if "{" in stripped or "}" in stripped:
                raise RegistryError(f"{where}.entrypoint: only {{python}} and {{adaptor}} placeholders are allowed")
        if not isinstance(data["read_only"], bool):
            raise RegistryError(f"{where}.read_only: expected boolean")
        assets = data.get("assets", [])
        if not isinstance(assets, list):
            raise RegistryError(f"{where}.assets: expected list")
        assets = [_relative_path(a, f"{where}.assets") for a in assets]
        defaults = data.get("defaults", {})
        if not isinstance(defaults, dict):
            raise RegistryError(f"{where}.defaults: expected object")
        reject_secrets(defaults, f"{where}.defaults")
        for key in ("remote", "configured"):
            if not isinstance(data.get(key, False), bool):
                raise RegistryError(f"{where}.{key}: expected boolean")
        return cls(id=identifier, kind=data["kind"], version=data["version"], api_version=data["api_version"],
                   source_root=source_root, adaptor_root=adaptor_root, operations=list(operations),
                   capabilities=dict(capabilities), dependencies=list(dependencies),
                   runtime_ref=_text(data["runtime_ref"], f"{where}.runtime_ref"), entrypoint=list(entrypoint),
                   read_only=data["read_only"], purpose=str(data.get("purpose", "")),
                   source_ownership=str(data.get("source_ownership", "first_party")),
                   native_entrypoints=[_relative_path(e, f"{where}.native_entrypoints") if e != "." else "."
                                       for e in data.get("native_entrypoints", [])],
                   assets=assets, defaults=dict(defaults), remote=bool(data.get("remote", False)),
                   configured=bool(data.get("configured", False)))

    def to_json(self) -> JsonObject:
        return asdict(self)

    def supports(self, operation: str) -> bool:
        return operation in self.operations

    def requires_capability(self, name: str, value: Any) -> None:
        """Reject a request for an undeclared capability instead of degrading silently."""
        if name == "modalities":
            missing = [m for m in value if m not in self.capabilities["modalities"]]
            if missing:
                raise RegistryError(f"{self.id}: modalities {missing} are not declared")
        elif name == "training_backends":
            missing = [b for b in value if b not in self.capabilities["training_backends"]]
            if missing:
                raise RegistryError(f"{self.id}: training backends {missing} are not declared")
        elif name in CAPABILITY_KEYS:
            if value and not self.capabilities[name]:
                raise RegistryError(f"{self.id}: capability {name} is not declared")
        else:
            raise RegistryError(f"{self.id}: unknown capability {name!r}")


@dataclass(frozen=True)
class ComponentRef:
    """A fully frozen component identity; a run only ever binds references, never branches."""
    id: str
    version: str
    api_version: str
    source_revision: str
    source_tree_hash: str
    adaptor_hash: str
    config_hash: str
    assets_hash: str
    environment_hash: str
    dirty: bool
    schema_version: str = COMPONENT_REF_SCHEMA
    kind: str = ""
    runtime_id: str = ""
    incomplete_reasons: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.incomplete_reasons

    def to_json(self) -> JsonObject:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Any, where: str = "component-ref") -> "ComponentRef":
        if not isinstance(data, dict) or data.get("schema_version") != COMPONENT_REF_SCHEMA:
            raise RegistryError(f"{where}: unsupported schema_version")
        required = {"id", "version", "api_version", "source_revision", "source_tree_hash", "adaptor_hash",
                    "config_hash", "assets_hash", "environment_hash", "dirty"}
        optional = {"schema_version", "kind", "runtime_id", "incomplete_reasons"}
        missing, extra = required - data.keys(), data.keys() - required - optional
        if missing or extra:
            raise RegistryError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")
        for key in required - {"dirty"}:
            _text(data[key], f"{where}.{key}")
        if not isinstance(data["dirty"], bool):
            raise RegistryError(f"{where}.dirty: expected boolean")
        return cls(**{k: data[k] for k in data})


@dataclass(frozen=True)
class RunManifest:
    """Frozen before execution; its hash lives in identity.json, never inside the manifest."""
    run_id: str
    stage: str
    mode: str
    created_at: str
    workspace_revision: str
    bindings: Dict[str, JsonObject]
    components: List[JsonObject]
    inputs: List[JsonObject]
    effective_config: JsonObject
    config_hash: str
    seed: Optional[int]
    parent_run_ids: List[str]
    reproducibility: str
    schema_version: str = RUN_MANIFEST_SCHEMA

    def to_json(self) -> JsonObject:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Any, where: str = "run-manifest") -> "RunManifest":
        if not isinstance(data, dict) or data.get("schema_version") != RUN_MANIFEST_SCHEMA:
            raise RegistryError(f"{where}: unsupported schema_version")
        required = {"run_id", "stage", "mode", "created_at", "workspace_revision", "bindings", "components",
                    "inputs", "effective_config", "config_hash", "seed", "parent_run_ids", "reproducibility"}
        missing, extra = required - data.keys(), data.keys() - required - {"schema_version"}
        if missing or extra:
            raise RegistryError(f"{where}: missing={sorted(missing)}, unexpected={sorted(extra)}")
        if data["stage"] not in STAGES or data["mode"] not in MODES:
            raise RegistryError(f"{where}: unsupported stage or mode")
        if data["reproducibility"] not in {"complete", "incomplete"}:
            raise RegistryError(f"{where}.reproducibility: expected complete|incomplete")
        if not isinstance(data["bindings"], dict) or not isinstance(data["components"], list):
            raise RegistryError(f"{where}: bindings must be an object and components a list")
        for role, ref in data["bindings"].items():
            ComponentRef.from_json(ref, f"{where}.bindings.{role}")
        for index, ref in enumerate(data["components"]):
            ComponentRef.from_json(ref, f"{where}.components[{index}]")
        if data["seed"] is not None and type(data["seed"]) is not int:
            raise RegistryError(f"{where}.seed: expected integer or null")
        reject_secrets(data["effective_config"], f"{where}.effective_config")
        if fingerprint(data["effective_config"]) != data["config_hash"]:
            raise RegistryError(f"{where}.config_hash: does not match effective_config")
        return cls(**{k: data[k] for k in data})

    def hash(self) -> str:
        return fingerprint(self.to_json())
