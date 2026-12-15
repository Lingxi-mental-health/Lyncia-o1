"""Component catalog: the only mapping from component ids to descriptors (architecture v0.2 §4.1).

``ComponentRegistry.load`` reads `registry/catalog.json` and every referenced
`component.json`, validates ids, paths and the dependency graph, and stays static:
nothing is imported from a member, no interpreter is resolved and no service is
contacted. Resolution answers "which descriptor serves this operation", nothing more.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from .contracts import CATALOG_SCHEMA, ID_PATTERN, ComponentSpec, RegistryError

__all__ = ["ComponentRegistry", "load_catalog", "check_against_layout"]


def _inside(workspace: Path, relative: str, where: str) -> Path:
    candidate = (workspace / relative)
    resolved = candidate.resolve() if candidate.exists() else candidate.absolute()
    if not resolved.is_relative_to(workspace.resolve()):
        raise RegistryError(f"{where}: {relative} escapes the workspace")
    return candidate


def load_catalog(path: Path) -> List[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != CATALOG_SCHEMA:
        raise RegistryError("catalog: unsupported schema_version")
    components = data.get("components")
    if not isinstance(components, list):
        raise RegistryError("catalog: components must be a list of {id, descriptor}")
    seen = set()
    for item in components:
        if not isinstance(item, dict) or set(item) != {"id", "descriptor"}:
            raise RegistryError("catalog: each component is {id, descriptor}")
        if not isinstance(item["id"], str) or not ID_PATTERN.match(item["id"]):
            raise RegistryError(f"catalog: invalid id {item['id']!r}")
        if item["id"] in seen or item["id"].casefold() in {s.casefold() for s in seen}:
            raise RegistryError(f"catalog: duplicate component id {item['id']}")
        seen.add(item["id"])
    return components


class ComponentRegistry:
    def __init__(self, workspace: Path, specs: Dict[str, ComponentSpec], catalog_path: Path):
        self.workspace = Path(workspace).resolve()
        self._specs = dict(specs)
        self.catalog_path = Path(catalog_path)

    @classmethod
    def load(cls, catalog_path: Path, workspace: Path) -> "ComponentRegistry":
        workspace = Path(workspace).resolve()
        catalog_path = Path(catalog_path)
        specs: Dict[str, ComponentSpec] = {}
        descriptors = set()
        for item in load_catalog(catalog_path):
            descriptor = item["descriptor"]
            if descriptor.startswith("/") or ".." in Path(descriptor).parts:
                raise RegistryError(f"catalog: descriptor path must stay inside the workspace: {descriptor}")
            path = _inside(workspace, descriptor, f"catalog[{item['id']}]")
            if str(path.resolve()) in descriptors:
                raise RegistryError(f"catalog: descriptor {descriptor} is mapped twice")
            descriptors.add(str(path.resolve()))
            if not path.is_file():
                raise RegistryError(f"catalog[{item['id']}]: descriptor missing: {descriptor}")
            try:
                spec = ComponentSpec.from_json(json.loads(path.read_text(encoding="utf-8")), f"{descriptor}")
            except ValueError as exc:
                raise RegistryError(f"{descriptor}: {exc}") from exc
            if spec.id != item["id"]:
                raise RegistryError(f"catalog[{item['id']}]: descriptor declares id {spec.id!r}")
            if str(path.parent.resolve()) != str(_inside(workspace, spec.adaptor_root, f"{spec.id}.adaptor_root").resolve()):
                raise RegistryError(f"{spec.id}: adaptor_root {spec.adaptor_root} is not the descriptor's directory")
            if spec.source_root is not None:
                _inside(workspace, spec.source_root, f"{spec.id}.source_root")
            for entry in spec.native_entrypoints:
                if entry != ".":
                    _inside(workspace, f"{spec.source_root or spec.adaptor_root}/{entry}", f"{spec.id}.native_entrypoints")
            for asset in spec.assets:
                _inside(workspace, asset, f"{spec.id}.assets")
            specs[spec.id] = spec
        registry = cls(workspace, specs, catalog_path)
        registry._check_dependencies()
        return registry

    def _check_dependencies(self) -> None:
        for spec in self._specs.values():
            for dependency in spec.dependencies:
                if dependency not in self._specs:
                    raise RegistryError(f"{spec.id}: missing dependency {dependency}")
        state: Dict[str, int] = {}

        def visit(identifier: str, trail: List[str]) -> None:
            if state.get(identifier) == 2:
                return
            if state.get(identifier) == 1:
                raise RegistryError("dependency cycle: " + " -> ".join(trail + [identifier]))
            state[identifier] = 1
            for dependency in self._specs[identifier].dependencies:
                visit(dependency, trail + [identifier])
            state[identifier] = 2

        for identifier in self._specs:
            visit(identifier, [])

    def ids(self) -> List[str]:
        return sorted(self._specs)

    def get(self, component_id: str) -> ComponentSpec:
        try:
            return self._specs[component_id]
        except KeyError:
            raise RegistryError(f"unknown component {component_id!r}") from None

    def resolve(self, component_id: str, operation: str) -> ComponentSpec:
        spec = self.get(component_id)
        if not spec.supports(operation):
            raise RegistryError(f"{component_id}: operation {operation!r} is not declared")
        return spec

    def closure(self, ids: Iterable[str]) -> List[str]:
        """Dependency closure in deterministic dependency-first order."""
        ordered: List[str] = []

        def visit(identifier: str) -> None:
            if identifier in ordered:
                return
            for dependency in self.get(identifier).dependencies:
                visit(dependency)
            ordered.append(identifier)

        for identifier in ids:
            visit(identifier)
        return ordered

    def by_kind(self, kind: str) -> List[ComponentSpec]:
        return [spec for spec in self._specs.values() if spec.kind == kind]

    def summary(self) -> List[dict]:
        return [{"id": s.id, "kind": s.kind, "version": s.version, "source_root": s.source_root,
                 "adaptor_root": s.adaptor_root, "operations": s.operations, "configured": s.configured,
                 "read_only": s.read_only, "runtime_ref": s.runtime_ref, "dependencies": s.dependencies}
                for s in sorted(self._specs.values(), key=lambda s: s.id)]


def check_against_layout(registry: ComponentRegistry, layout: dict) -> List[str]:
    """The catalog and the layout map must declare the same adaptors in the same domains."""
    problems = []
    declared = {a["id"]: a["domain"] for a in layout.get("adaptors", [])}
    for identifier in registry.ids():
        spec = registry.get(identifier)
        if identifier not in declared:
            problems.append(f"{identifier}: in catalog but not declared in layout-map adaptors")
        elif not spec.adaptor_root.startswith(f"{declared[identifier]}/"):
            problems.append(f"{identifier}: adaptor_root {spec.adaptor_root} is outside domain {declared[identifier]}")
    for identifier in declared:
        if identifier not in registry.ids():
            problems.append(f"{identifier}: declared in layout-map but missing from catalog")
    return problems
