"""C7 run admission validation and streaming checkpoint identity checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Mapping

from harness_rl.schema.rubric_training import finite_number
from harness_rl.util.atomic_io import contained_path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(value: object, name: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"invalid {name} SHA256")


def validate_run_manifest(
    value: Mapping[str, Any], *, verify_files: bool = False
) -> dict[str, Any]:
    """Validate explicit identities/budgets; never read credentials or pickle data."""
    try:
        _validate_run(value, verify_files=verify_files)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("incomplete run manifest") from exc
    return dict(value)


def _validate_run(value: Mapping[str, Any], *, verify_files: bool) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}", value["run_id"]):
        raise ValueError("invalid run identity")
    if value["arm"] not in ("A", "B", "C") or type(value["seed"]) is not int:
        raise ValueError("invalid arm/seed")
    if value["initialization"] != "weights_only_reset_state":
        raise ValueError("initial C7 run must reset optimizer/RNG/scheduler uniformly")
    for key in ("window_updates", "max_updates", "group_size"):
        if type(value[key]) is not int:
            raise ValueError(f"invalid {key}")
    if (
        value["window_updates"] != 25
        or not 1 <= value["max_updates"] <= 100
        or value["group_size"] != 8
    ):
        raise ValueError("invalid pilot bounds")
    required = {"code", "engine", "tokenizer", "prompt", "patient", "judge", "reference"}
    if set(value["identities"]) != required:
        raise ValueError("missing or unknown component identity")
    for key, digest in value["identities"].items():
        _sha(digest, key)
    budget = value["budget"]
    if set(budget) != {"gpu_hours", "api_tokens", "audit_hours"}:
        raise ValueError("explicit GPU, API and audit budgets are required")
    for key, number in budget.items():
        finite_number(number, key, 0, float("inf"))
        if number <= 0:
            raise ValueError("budget must be positive")
    if type(budget["api_tokens"]) is not int:
        raise ValueError("API token budget must be an integer")
    splits = value["splits"]
    if set(splits) != {"train", "calibration", "development", "final-test"}:
        raise ValueError("all four case/visitor splits are required")
    cases = []
    for members in splits.values():
        if (
            not isinstance(members, list)
            or not members
            or any(not isinstance(c, str) or not c for c in members)
        ):
            raise ValueError("split must contain explicit case/visitor identities")
        cases.extend(members)
    if len(cases) != len(set(cases)):
        raise ValueError("case/visitor split overlap")
    _validate_baseline(value["baseline"], verify_files=verify_files)


def _validate_baseline(baseline: Mapping[str, Any], *, verify_files: bool) -> None:
    if (
        baseline["stage"] != "C6"
        or type(baseline["iteration"]) is not int
        or baseline["iteration"] != 299
        or type(baseline["completed_updates"]) is not int
        or baseline["completed_updates"] != 300
        or not baseline["source_run"]
    ):
        raise ValueError("baseline must be verified R18 C6-S299 (300 updates)")
    _sha(baseline["source_config_sha256"], "baseline configuration")
    files = baseline["files"]
    if not {".metadata", "metadata.json", "common.pt"} <= set(files):
        raise ValueError("checkpoint metadata is missing")
    shards = [name for name in files if re.fullmatch(r"__[0-9]+_0\.distcp", name)]
    expected = baseline["expected_shards"]
    if type(expected) is not int or expected < 1 or len(shards) != expected:
        raise ValueError("checkpoint shard count mismatch")
    if set(shards) != {f"__{i}_0.distcp" for i in range(expected)}:
        raise ValueError("checkpoint shard sequence mismatch")
    root = Path(baseline["root"])
    if not root.is_absolute():
        raise ValueError("checkpoint root must be absolute")
    for name, digest in files.items():
        _sha(digest, "checkpoint")
        path = contained_path(root, name)
        if verify_files and (not path.is_file() or file_sha256(path) != digest):
            raise ValueError("checkpoint file missing or hash mismatch")
    if verify_files:
        actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        if actual != set(files):
            raise ValueError("checkpoint inventory mismatch")
