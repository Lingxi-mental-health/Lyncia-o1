"""Emit registered options plus remaining literal environment reads for migration."""

from __future__ import annotations

import ast
from dataclasses import asdict
import json
from pathlib import Path

from harness_rl.settings import REGISTRY


def inventory() -> dict:
    root = Path(__file__).resolve().parents[1]
    references: dict[str, list[str]] = {}
    for path in sorted((root / "harness_rl").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if node.value.startswith(("HARNESS_", "RELAX_")) and node.value.isidentifier():
                references.setdefault(node.value, []).append(
                    f"{path.relative_to(root)}:{node.lineno}"
                )
    registered = {item.name for item in REGISTRY}
    return {
        "registered": [asdict(item) for item in REGISTRY],
        "references": references,
        "not_yet_typed": sorted(set(references) - registered),
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2, ensure_ascii=False))
