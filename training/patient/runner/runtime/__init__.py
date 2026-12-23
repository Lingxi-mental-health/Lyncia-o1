"""Runtime layer (architecture v0.2): freezing, process protocol, events, lineage and immutable run records.

Only ``registry`` and the standard library are imported here; member code runs in its
own interpreter through `.adaptor/<id>/entry.py`.
"""
from .events import EVENT_SCHEMA, EventLog, EventLogError, read_events
from .lineage import LINEAGE_SCHEMA, LineageError, find_lineage, read_lineage, write_lineage
from .locking import (EnvironmentProbe, RUNTIME_MAP_SCHEMA, adaptor_hash, assets_hash, default_runtime_map,
                      effective_config, freeze_components, hash_directory, load_runtime_map, source_identity)
from .manager import ProcessStageAdapter, RunLock, RunManager, RunManagerError, run_summary
from .process import AdapterCallError, CallResult, ProcessAdapter, build_adapter, verify_artifacts
from .recipes import RECIPE_SCHEMA, RecipeError, load_recipe, load_runtime_map_file, parse_set

__all__ = ["EVENT_SCHEMA", "EventLog", "EventLogError", "read_events", "LINEAGE_SCHEMA", "LineageError", "find_lineage",
           "read_lineage", "write_lineage", "EnvironmentProbe", "RUNTIME_MAP_SCHEMA", "adaptor_hash", "assets_hash",
           "default_runtime_map", "effective_config", "freeze_components", "hash_directory", "load_runtime_map",
           "source_identity", "ProcessStageAdapter", "RunLock", "RunManager", "RunManagerError", "run_summary",
           "AdapterCallError", "CallResult", "ProcessAdapter", "build_adapter", "verify_artifacts", "RECIPE_SCHEMA",
           "RecipeError", "load_recipe", "load_runtime_map_file", "parse_set"]
