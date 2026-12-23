"""Copy approved C6 state/history inputs into an isolated native artifact boundary."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from harness_rl.util.atomic_io import contained_path


def validate_row_identity(row: Mapping[str, Any], state: Any) -> None:
    meta = row["metadata"]
    if (meta["case_id"], meta["therapy"], meta["session_index"]) != (
        state.case_id,
        state.modality,
        state.session_index,
    ):
        raise ValueError("row identity differs from canonical state")


def _publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("input publication conflicts with existing artifact") from None


def import_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_artifacts: Path,
    target_artifacts: Path,
    history_root: Path,
    namespace: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", namespace):
        raise ValueError("invalid input namespace")
    result, inventory = [], {}
    for row in rows:
        item = copy.deepcopy(dict(row))
        meta = item["metadata"]
        state = contained_path(source_artifacts, meta["state_ref"])
        history = Path(meta["r18_history_ref"]).resolve()
        history.relative_to(history_root.resolve())
        history_raw = history.read_bytes()
        if hashlib.sha256(history_raw).hexdigest() != meta["r18_history_sha256"]:
            raise ValueError("source history hash mismatch")
        raw = state.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        relative = f"c7-inputs/{namespace}/states/{digest}/state.json"
        destination = contained_path(target_artifacts, relative)
        _publish(destination, raw)
        inventory[str(destination)] = digest
        truth = state.parent / "truth.json"
        if truth.exists():
            truth.resolve().relative_to(source_artifacts.resolve())
            truth_raw = truth.read_bytes()
            target = destination.parent / "truth.json"
            _publish(target, truth_raw)
            inventory[str(target)] = hashlib.sha256(truth_raw).hexdigest()
        target_history = contained_path(
            target_artifacts, f"c7-inputs/{namespace}/history/{meta['r18_history_sha256']}.json"
        )
        _publish(target_history, history_raw)
        inventory[str(target_history)] = meta["r18_history_sha256"]
        meta["state_ref"] = relative
        meta["r18_history_ref"] = str(target_history)
        result.append(item)
    return result, inventory


def select_development(
    train: Sequence[Mapping[str, Any]], evaluation: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    training = {row["metadata"]["case_id"] for row in train}
    pool = {}
    for row in evaluation:
        meta = row["metadata"]
        if meta["case_id"] in training:
            raise ValueError("training and development cases overlap")
        pool.setdefault(meta["case_id"], dict(row))
    selected = []
    for therapy in ("bt", "cbt", "het", "pdt", "pmt"):
        match = next(
            (row for _, row in sorted(pool.items()) if row["metadata"]["therapy"] == therapy), None
        )
        if match is None:
            raise ValueError("development data must cover all five modalities")
        selected.append(match)
        del pool[match["metadata"]["case_id"]]
    selected.extend(row for _, row in sorted(pool.items())[:3])
    if len(selected) != 8:
        raise ValueError("engineering probe requires eight independent development cases")
    return selected
