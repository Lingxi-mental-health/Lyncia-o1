"""Strict local input boundaries and immutable audit output."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def text_digest(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _unique(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def decode(raw: str) -> dict:
    value = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError('expected JSON object')
    return value


def read_object(path: Path) -> dict:
    return decode(path.read_text(encoding='utf-8'))


def rows(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open(encoding='utf-8') as handle:
        for line, raw in enumerate(handle, 1):
            if not raw.strip():
                raise ValueError(f'empty JSONL record at line {line}')
            try:
                yield line, decode(raw)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'invalid JSONL record at line {line}') from exc


def reference(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError('reference must be a nonempty relative path')
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError('reference escapes source root') from exc
    return candidate


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def write_rows(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
