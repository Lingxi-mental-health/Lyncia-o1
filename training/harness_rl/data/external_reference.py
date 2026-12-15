"""Explicit access to optional PsychAgent source assets, kept outside this workspace."""

from __future__ import annotations

import os
from pathlib import Path


def psychagent_root(*, required: bool = True) -> Path | None:
    value = os.environ.get("HARNESS_PSYCHAGENT_ROOT", "").strip()
    if not value:
        if not required:
            return None
        raise FileNotFoundError(
            "PsychAgent is outside this architecture workspace. Set "
            "HARNESS_PSYCHAGENT_ROOT to an existing external checkout for "
            "reference-asset preparation or parity checks."
        )
    root = Path(value).expanduser()
    if not root.is_absolute() or not root.is_dir():
        raise FileNotFoundError("HARNESS_PSYCHAGENT_ROOT must be an existing absolute directory")
    return root.resolve()


def psychagent_path(*parts: str) -> Path:
    path = psychagent_root().joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"Required external PsychAgent asset is missing: {path}")
    return path
