"""One local/CI static gate; full offline tests are a separate required command."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAINTAINED = [
    "harness_rl",
    "scripts/check_quality.py",
    "scripts/check_architecture.py",
    "scripts/settings_inventory.py",
    "scripts/smoke_offline.py",
    "scripts/aggregate_metrics.py",
    "scripts/check_external_parity.py",
]


def main() -> int:
    commands = [
        [sys.executable, "-m", "ruff", "check", *MAINTAINED],
        [sys.executable, "-m", "ruff", "format", "--check", *MAINTAINED],
        [sys.executable, "-m", "mypy"],
        [sys.executable, "scripts/check_architecture.py"],
    ]
    failed = False
    for command in commands:
        print("+ " + " ".join(command), flush=True)
        result = subprocess.run(command, cwd=ROOT, timeout=180)
        failed |= result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
