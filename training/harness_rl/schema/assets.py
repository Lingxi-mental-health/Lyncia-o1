"""Canonical repository assets shared by contracts and their consumers."""

from pathlib import Path
import json
from typing import Any

ASSET_ROOT = Path(__file__).resolve().parents[2] / "rubrics"


def load_contract(relative_path: str) -> Any:
    """Load a shipped contract; missing assets are deployment errors."""
    path = (ASSET_ROOT / relative_path).resolve()
    if not path.is_relative_to(ASSET_ROOT.resolve()):
        raise ValueError("Contract path escapes asset root")
    return json.loads(path.read_text(encoding="utf-8"))
