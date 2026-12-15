"""Read one episode metric layout without silently merging distinct histories."""

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from harness_rl.util.atomic_io import contained_path


def _legacy_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break  # historical append writer may still be writing its last record
            raise ValueError("invalid episode metric record") from None
        if not isinstance(row, dict):
            raise ValueError("episode metric must be an object")
        rows.append(row)
    return rows


def read_metrics(root: Path, mode: str) -> tuple[Path, list[dict[str, Any]]]:
    """Read atomic shards, or a legacy JSONL when no shard layout exists.

    A matching aggregated legacy view is allowed, but distinct nonempty layouts
    fail explicitly. Shards are ordered by immutable filename, not train step.
    Invalid published shards are failures; only legacy trailing append data can
    be incomplete. The caller still owns evaluation completion-fence validation.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", mode):
        raise ValueError("invalid episode mode")
    root = Path(root)
    directory = contained_path(root, f"metrics/{mode}")
    legacy = contained_path(root, f"{mode}.jsonl")
    old = _legacy_rows(legacy) if legacy.is_file() else []
    if not directory.exists():
        return legacy, old
    rows = []
    for candidate in sorted(directory.glob("*.json")):
        path = contained_path(directory, candidate.name)
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise ValueError("invalid committed episode metric shard") from None
        if not isinstance(row, dict):
            raise ValueError("episode metric shard must be an object")
        rows.append(row)
    if old:

        def canonical(values: list[dict[str, Any]]) -> Counter[str]:
            return Counter(json.dumps(row, sort_keys=True) for row in values)

        if canonical(old) != canonical(rows):
            raise ValueError("mixed episode metric histories; use separate attempt directories")
    return directory, rows
