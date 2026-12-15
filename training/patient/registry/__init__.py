"""Component registry (architecture v0.2): descriptors, catalog and frozen references.

Static and standard-library only: loading the catalog never imports member code,
resolves an interpreter or contacts a service. Execution lives in
``runner.runtime``.
"""
from .catalog import ComponentRegistry, check_against_layout, load_catalog
from .contracts import (ADAPTER_REQUEST_SCHEMA, ADAPTER_RESPONSE_SCHEMA, CATALOG_SCHEMA, COMPONENT_REF_SCHEMA,
                        COMPONENT_SCHEMA, KINDS, OPERATIONS_BY_KIND, RUN_MANIFEST_SCHEMA, ComponentRef,
                        ComponentSpec, JsonObject, RegistryError, RunManifest, fingerprint, reject_secrets)

__version__ = "0.2.19"
__all__ = ["ADAPTER_REQUEST_SCHEMA", "ADAPTER_RESPONSE_SCHEMA", "CATALOG_SCHEMA", "COMPONENT_REF_SCHEMA",
           "COMPONENT_SCHEMA", "KINDS", "OPERATIONS_BY_KIND", "RUN_MANIFEST_SCHEMA", "ComponentRef",
           "ComponentRegistry", "ComponentSpec", "JsonObject", "RegistryError", "RunManifest",
           "check_against_layout", "fingerprint", "load_catalog", "reject_secrets"]
