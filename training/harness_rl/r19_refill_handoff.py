"""Source-bound checkpoint cutover for the authorized R19 scheduling change."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from harness_rl.r19_c5_restore import copy_tree
from harness_rl.r19_curriculum import digest
from harness_rl.r19_engine import verify_provider
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import harness_source_hash, inventory, verify_checkpoint
from harness_rl.reward.r19_runtime import implementation_hash

BASE = Path("/workspace/artifacts")
PARENT = BASE / "r19_c5_124_0029a49947abaef0_release/C5"
PARENT_MANIFEST = "ae087cc1b8cc8295851d7ee92e94246aa7e9515f22e13a9e75b6c316e03e3e0f"
PROVIDER = BASE / "r19-refill-provider-c71700a8"
FIRST_UPDATE = 174


def parent() -> Journal:
    """Read the frozen parent without changing its directory permissions."""
    store = object.__new__(Journal)
    store.root = PARENT / "restricted-curriculum"
    return store


def recipe(update: int, *, acceptance: bool) -> dict[str, Any]:
    """Derive only the authorized deployment and implementation identity changes."""
    source = parent().read("run_manifest.json")
    if digest(source) != PARENT_MANIFEST or source["stage"] != "C5":
        raise ValueError("refill handoff parent identity mismatch")
    config = deepcopy(source["recipe"])
    if type(update) is not int or not FIRST_UPDATE <= update < config["updates"]["C5"] - 2:
        raise ValueError("handoff needs a new checkpoint and two unfinished acceptance updates")
    interval = config["parameters"]["save_interval"]
    if (update + 1) % interval:
        raise ValueError("handoff must use a scheduled complete checkpoint")
    sha = implementation_hash()
    suffix = "acceptance" if acceptance else "release"
    output = BASE / f"r19_refill_c5_{update}_{sha[:16]}_{suffix}"
    config["deployment"].update(output_root=str(output), engine_root=str(PROVIDER))
    config["patient_reward"]["implementation_sha256"] = sha
    config["launch_allowed"] = not acceptance
    config["acceptance_receipt"] = None if acceptance else str(output / "acceptance.json")
    return config


def validate_config(config: dict[str, Any], *, acceptance: bool) -> int:
    """Bind a prepared run to its exact parent checkpoint and generated recipe."""
    root = Path(config["deployment"]["output_root"])
    binding = Journal(root / "C5/restricted-curriculum").read("handoff/refill-cutover.json")
    update = binding["resume_update"]
    if binding["parent_manifest"] != PARENT_MANIFEST or config != recipe(
        update, acceptance=acceptance
    ):
        raise ValueError("refill handoff configuration drift")
    if json.loads((root / "recipe.json").read_text()) != config:
        raise ValueError("prepared refill recipe changed")
    return update


def ledger_evidence(root: Path) -> dict[str, Any]:
    """Inventory old requests without resolving, deleting or retrying any attempt."""
    statuses: Counter[str] = Counter()
    pending = []
    combined = hashlib.sha256()
    for path in sorted(root.glob("*.json")):
        if path.is_symlink():
            raise ValueError("parent request symlink refused")
        raw = path.read_bytes()
        record = json.loads(raw)
        attempts = record.get("attempts", [])
        status = str(attempts[-1].get("status")) if attempts else "no_attempts"
        statuses[status] += 1
        combined.update(path.name.encode() + b"\0" + hashlib.sha256(raw).digest())
        if status in {"inflight", "unknown", "unknown_transport"}:
            pending.append({"file": path.name, "status": status})
    return {
        "root": str(root),
        "records": sum(statuses.values()),
        "statuses": dict(statuses),
        "inventory_sha256": combined.hexdigest(),
        "preserved_unresolved": pending,
        "replayed_in_child": False,
    }


def import_state(staging: Path, config: dict[str, Any], update: int) -> None:
    """Copy full native state and three-step statistics, with an empty request boundary."""
    old = parent()
    source = old.read("run_manifest.json")
    if digest(source) != PARENT_MANIFEST:
        raise ValueError("refill handoff parent changed")
    receipt = verify_checkpoint(old, PARENT / "checkpoints", update)
    provider = verify_provider(PROVIDER / "r19-provider.json")
    output = Path(config["deployment"]["output_root"])
    stage = staging / "C5"
    native = stage / "checkpoints"
    copy_tree(PARENT / f"checkpoints/iter_{update:07d}", native / f"iter_{update:07d}")
    if inventory(native / f"iter_{update:07d}") != receipt["files"]:
        raise ValueError("copied checkpoint differs from parent")
    (native / "latest_checkpointed_iteration.txt").write_text(f"{update}\n")
    store = Journal(stage / "restricted-curriculum")
    # All immutable objects retain their hashes. Only the last three completed
    # result windows are reachable; older full provenance remains in the parent.
    copy_tree(old.root / "objects", store.root / "objects")
    manifest = dict(
        source,
        recipe=config,
        config_hash=digest(config),
        harness_source_hash=harness_source_hash(),
        reward_implementation=implementation_hash(),
        engine_provider_hash=digest(provider),
    )
    store.write("run_manifest.json", manifest)
    lineage = {}
    for previous in range(max(0, update - 2), update + 1):
        prefix = f"updates/{previous}"
        batch = old.read(prefix + "/batch.json")
        if batch["update"] != previous or len(set(batch["groups"])) != 24:
            raise ValueError("invalid inherited statistics batch")
        if batch["manifest_hash"] != PARENT_MANIFEST:
            raise ValueError("statistics window belongs to another manifest")
        copy_tree(old.root / prefix, store.root / prefix)
        store.read_blob(batch["samples"])
        lineage[str(previous)] = digest(batch)
        (store.root / prefix / "batch.json").unlink()
        store.write(prefix + "/batch.json", dict(batch, manifest_hash=digest(manifest)))
    store.write(
        f"checkpoints/{update}.json",
        dict(
            receipt,
            checkpoint_root=str(output / "C5/checkpoints"),
            manifest_hash=digest(manifest),
            batch_hash=digest(store.read(f"updates/{update}/batch.json")),
        ),
    )
    (stage / "restricted-judge").mkdir(mode=0o700)
    omitted = sorted(int(p.name) for p in (old.root / "updates").iterdir() if int(p.name) > update)
    store.write(
        "handoff/refill-cutover.json",
        {
            "version": 1,
            "parent": str(PARENT),
            "parent_manifest": PARENT_MANIFEST,
            "parent_checkpoint": digest(receipt),
            "resume_update": update,
            "retained_batches": lineage,
            "old_post_checkpoint_updates_not_replayed": omitted,
            "parent_ledger": ledger_evidence(PARENT / "restricted-judge"),
            "initializations_imported": False,
            "fresh_request_namespace": True,
        },
    )
    (staging / "recipe.json").write_text(json.dumps(config, indent=2) + "\n")


def prepare(update: int, *, acceptance: bool) -> Path:
    """Publish an isolated child only after the parent engine lease is released."""
    config = recipe(update, acceptance=acceptance)
    output = Path(config["deployment"]["output_root"])
    if output.exists():
        raise FileExistsError("prepared child exists; reconcile before retry")
    with parent().lock("engine-owner"):
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".r19-refill-") as tmp:
            staging = Path(tmp) / "run"
            staging.mkdir(mode=0o700)
            import_state(staging, config, update)
            os.rename(staging, output)
    verify_checkpoint(
        Journal(output / "C5/restricted-curriculum"), output / "C5/checkpoints", update
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", required=True, type=int)
    parser.add_argument("--acceptance", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"prepared": str(prepare(args.update, acceptance=args.acceptance))}))
