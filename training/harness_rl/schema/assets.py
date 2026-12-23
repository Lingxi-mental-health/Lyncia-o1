"""Canonical repository assets shared by contracts and their consumers."""

from pathlib import Path
import json
from typing import Any

ASSET_ROOT = Path(__file__).resolve().parents[2] / "rubrics"


def load_contract(relative_path: str) -> Any:
    """Load an externally supplied contract; missing assets are deployment errors."""
    path = (ASSET_ROOT / relative_path).resolve()
    if not path.is_relative_to(ASSET_ROOT.resolve()):
        raise ValueError("Contract path escapes asset root")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing rubric asset {relative_path}. Supply the matching v1–v7 bundle "
            f"under {ASSET_ROOT} before running training. See training/README.md."
        ) from exc
