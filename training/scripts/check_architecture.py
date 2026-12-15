"""Enforce dependency direction and developer-rule parity with the standard library."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def violations(root: Path = ROOT) -> list[str]:
    errors = []
    for path in sorted((root / "harness_rl/schema").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            for name in names:
                if name.startswith("harness_rl.") and not name.startswith("harness_rl.schema"):
                    errors.append(
                        f"{path.relative_to(root)}:{node.lineno}: contract imports {name}"
                    )
    for name in ("renderer.py", "roles.py"):
        path = root / "harness_rl/orchestra" / name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "harness_rl.reward"
            ):
                errors.append(f"{path.relative_to(root)}:{node.lineno}: orchestra imports reward")
    for guide in root.rglob("AGENTS.md"):
        if any(part.startswith(".") for part in guide.relative_to(root).parts):
            continue
        mirror = guide.with_name("CLAUDE.md")
        if not mirror.is_file() or guide.read_bytes() != mirror.read_bytes():
            errors.append(f"{guide.relative_to(root)}: CLAUDE.md differs or missing")
    return errors


if __name__ == "__main__":
    found = violations()
    for error in found:
        print(error)
    print(f"architecture: {len(found)} violations")
    raise SystemExit(bool(found))
