"""Build a deterministic JSONL view from complete per-episode metrics shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile


def aggregate(source: Path, destination: Path) -> int:
    """Snapshot existing shards and publish a JSONL view atomically."""
    rows = []
    for path in sorted(source.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict):
            raise ValueError(f"Expected metrics object: {path.name}")
        rows.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.writelines(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error("source must be an existing metrics shard directory")
    print(f"{aggregate(args.source, args.destination)} episode records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
