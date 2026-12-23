"""Load canonical rubric assets from the repository's top-level rubrics/.

Paths are independent of the worker's cwd. Missing/invalid assets fail loudly;
there is no fallback to a second embedded copy of the reward definitions.
Assets are read on module import by their callers: restart workers after edits.
"""

from __future__ import annotations

import json
from pathlib import Path

RUBRICS_ROOT = Path(__file__).resolve().parents[2] / "rubrics"


def load_text(relative_path: str) -> str:
    # Do not strip: whitespace is part of the judge prompt contract.
    return (RUBRICS_ROOT / relative_path).read_text(encoding="utf-8")


def load_json(relative_path: str):
    return json.loads(load_text(relative_path))


def parse_items(rows, *, source: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{source}: expected a nonempty item list")
    out, seen = [], set()
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or not all(isinstance(v, str) and v.strip() for v in row)
        ):
            raise ValueError(f"{source}: expected [nonempty id, nonempty question]")
        iid, question = row
        if iid in seen:
            raise ValueError(f"{source}: duplicate item id {iid!r}")
        seen.add(iid)
        out.append((iid, question))
    return tuple(out)


def make_scale(row: dict, scale_type):
    key, title, stages = row["key"], row["title"], row["stages"]
    if (
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(title, str)
        or not title.strip()
    ):
        raise ValueError("scale key/title must be nonempty strings")
    if not isinstance(stages, list) or not stages or not set(stages) <= {"S1", "S2", "S3"}:
        raise ValueError(f"{key}: invalid stages {stages!r}")
    return scale_type(key, title, frozenset(stages), parse_items(row["items"], source=key))


def load_scales(relative_path: str, scale_type) -> tuple:
    rows = load_json(relative_path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{relative_path}: expected a nonempty scale list")
    scales = tuple(make_scale(row, scale_type) for row in rows)
    if len({s.key for s in scales}) != len(scales):
        raise ValueError(f"{relative_path}: duplicate scale keys")
    return scales


def load_item_groups(relative_path: str) -> dict:
    groups = load_json(relative_path)
    if not isinstance(groups, dict) or not groups:
        raise ValueError(f"{relative_path}: expected nonempty item groups")
    return {key: parse_items(rows, source=f"{relative_path}:{key}") for key, rows in groups.items()}


def _omni_source() -> str:
    """Read the original source key from the external two-benchmark bundle."""
    index = RUBRICS_ROOT / "v6/metric_index.json"
    if not index.exists():
        return "counsel"
    rows = json.loads(index.read_text(encoding="utf-8"))
    sources = {row["benchmark"] for row in rows} - {"psycheval"}
    if len(sources) != 1:
        raise ValueError("expected one Omni benchmark in the external index")
    return sources.pop()


OMNI_SOURCE = _omni_source()
