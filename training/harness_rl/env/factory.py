"""Explicit, source-bound external environments; no workspace algorithms imported by default."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping


def resolve_factory(environ: Mapping[str, str] | None = None) -> Callable[..., Any] | None:
    env = os.environ if environ is None else environ
    target = env.get("HARNESS_PATIENT_FACTORY", "")
    if not target:
        return None
    if env.get("HARNESS_PATIENT_ENGINE") == "v2_tuned":
        raise ValueError("HARNESS_PATIENT_FACTORY conflicts with HARNESS_PATIENT_ENGINE=v2_tuned")
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", target):
        raise ValueError("invalid patient factory target")
    root = Path(env.get("HARNESS_PATIENT_SOURCE_ROOT", ""))
    expected = env.get("HARNESS_PATIENT_SOURCE_SHA256", "")
    if not root.is_absolute() or not root.is_dir() or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("patient factory requires absolute source root and SHA256 identity")
    root = root.resolve()
    module_name, symbol = target.split(":")
    source = (root / (module_name.replace(".", "/") + ".py")).resolve()
    if root not in source.parents or not source.is_file():
        raise ValueError("patient provider source missing or outside declared root")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module(module_name)
    if Path(module.__file__ or "").resolve() != source:
        raise ValueError("patient provider loaded from a different source root")
    identity = getattr(module, "source_identity", None)
    if not callable(identity) or identity() != expected:
        raise ValueError("patient provider source identity mismatch")
    validate = getattr(module, "validate_environment", None)
    if callable(validate):
        validate(env)
    factory = getattr(module, symbol, None)
    if not callable(factory):
        raise ValueError("patient factory is not callable")
    return factory
