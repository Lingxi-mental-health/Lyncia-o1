"""Small persistence primitives; callers own locking and transaction semantics."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


def contained_path(root: Path, relative: str) -> Path:
    """Resolve a nonempty relative path inside root, including symlink checks."""
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Expected a nonempty relative path")
    root = root.resolve()
    path = (root / relative).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Path escapes its storage root")
    return path


def atomic_write_json(path: Path, value: object) -> None:
    """Publish complete UTF-8 JSON atomically with owner-only permissions.

    Serialization is completed before touching disk. Replacing one file is
    atomic on the same filesystem; multi-file state transitions still need a
    caller-owned lock and recovery protocol.
    """
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, payload)


def atomic_write_text(path: Path, payload: str) -> None:
    """Publish a complete UTF-8 payload with the same atomic JSON guarantees."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
