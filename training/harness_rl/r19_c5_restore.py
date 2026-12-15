"""Prepare an independent C5 continuation from the identified native iteration 124."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from harness_rl.r19_curriculum import digest
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import (
    harness_source_hash,
    inventory,
    verify_checkpoint,
    require_settled_requests,
)
from harness_rl.reward.r19_runtime import implementation_hash

PARENT = Path("/workspace/artifacts/r19_c4_handoff150_384ca0996282a2fd_release/C5")
MANIFEST = "24f547294e386f1e40aace79d5f16bc0db3ad9202f51cc644111b4ca442ee103"
RECEIPT = "f84318427938fad17a60cb2c98212ed0a0cc96975594a38e7903afe9033d2755"


def parent() -> Journal:
    source = object.__new__(Journal)
    source.root = PARENT / "restricted-curriculum"
    return source


def recipe(acceptance: bool) -> dict[str, Any]:
    source = parent().read("run_manifest.json")
    if digest(source) != MANIFEST or source["stage"] != "C5":
        raise ValueError("C5 parent identity mismatch")
    config = deepcopy(source["recipe"])
    sha = implementation_hash()
    suffix = "acceptance" if acceptance else "release"
    output = PARENT.parent.parent / f"r19_c5_124_{sha[:16]}_{suffix}"
    config["deployment"]["output_root"] = str(output)
    config["patient_reward"]["implementation_sha256"] = sha
    config["launch_allowed"] = not acceptance
    config["acceptance_receipt"] = None if acceptance else str(output / "acceptance.json")
    return config


def copy_tree(source: Path, target: Path) -> None:
    import subprocess

    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    subprocess.run(
        ["cp", "-a", "--reflink=auto", str(source), str(target)], check=True, timeout=14400
    )


def import_state(tmp: Path, config: dict[str, Any], acceptance: bool) -> None:
    old = parent()
    source = old.read("run_manifest.json")
    receipt = old.read("checkpoints/124.json")
    if (
        digest(source) != MANIFEST
        or digest(receipt) != RECEIPT
        or receipt["manifest_hash"] != MANIFEST
    ):
        raise ValueError("C5 checkpoint lineage mismatch")
    output = Path(config["deployment"]["output_root"])
    stage = tmp / "C5"
    native = stage / "checkpoints"
    copy_tree(PARENT / "checkpoints/iter_0000124", native / "iter_0000124")
    if inventory(native / "iter_0000124") != receipt["files"]:
        raise ValueError("C5 checkpoint shard mismatch")
    (native / "latest_checkpointed_iteration.txt").write_text("124\n")
    if not acceptance:
        for name in ("restricted-judge", "restricted-curriculum", "admissions"):
            copy_tree(PARENT / name, stage / name)
    store = Journal(stage / "restricted-curriculum")
    manifest = dict(
        source,
        recipe=config,
        config_hash=digest(config),
        harness_source_hash=harness_source_hash(),
        reward_implementation=implementation_hash(),
    )
    if not acceptance:
        (store.root / "run_manifest.json").unlink()
        shutil.rmtree(store.root / "checkpoints")
    store.write("run_manifest.json", manifest)
    records = sorted((old.root / "updates").glob("*/batch.json"), key=lambda p: int(p.parent.name))
    updates = [int(p.parent.name) for p in records if int(p.parent.name) >= 124]
    if acceptance:
        updates = [124, 125, 126]
    if not updates or updates != list(range(124, updates[-1] + 1)):
        raise ValueError("C5 sealed batch gap")
    lineage = {}
    for update in updates:
        name = f"updates/{update}/batch.json"
        batch = old.read(name)
        if (
            batch["manifest_hash"] != MANIFEST
            or batch["update"] != update
            or len(batch["groups"]) != 24
        ):
            raise ValueError("C5 imported batch identity mismatch")
        if update == 124 and digest(batch) != receipt["batch_hash"]:
            raise ValueError("C5 checkpoint batch mismatch")
        if acceptance:
            store.blob(old.read_blob(batch["samples"]))
        else:
            store.read_blob(batch["samples"])
            (store.root / name).unlink()
        lineage[str(update)] = digest(batch)
        store.write(name, dict(batch, manifest_hash=digest(manifest)))
    store.write(
        "checkpoints/124.json",
        dict(
            receipt,
            checkpoint_root=str(output / "C5/checkpoints"),
            manifest_hash=digest(manifest),
            batch_hash=digest(store.read("updates/124/batch.json")),
        ),
    )
    store.write(
        "handoff/c5-124.json",
        dict(parent_manifest=MANIFEST, parent_receipt=RECEIPT, batches=lineage),
    )
    if not acceptance:
        previous = os.environ.get("HARNESS_R19_LEDGER")
        os.environ["HARNESS_R19_LEDGER"] = str(stage / "restricted-judge")
        try:
            require_settled_requests(store, updates[-1] + 1)
        finally:
            if previous is None:
                del os.environ["HARNESS_R19_LEDGER"]
            else:
                os.environ["HARNESS_R19_LEDGER"] = previous
    (tmp / "recipe.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["acceptance", "after-stop"])
    args = parser.parse_args()
    acceptance = args.mode == "acceptance"
    config = recipe(acceptance)
    output = Path(config["deployment"]["output_root"])
    if output.exists():
        raise FileExistsError(output)
    # The source actor holds this lock throughout its lifetime. Copy partial waves and
    # their original request ledger together only after the operator stops the old job.
    source = parent()
    with nullcontext() if acceptance else source.lock("engine-owner"):
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".c5-124-") as tmp:
            staging = Path(tmp) / "run"
            staging.mkdir(mode=0o700)
            import_state(staging, config, acceptance)
            os.rename(staging, output)
    verify_checkpoint(Journal(output / "C5/restricted-curriculum"), output / "C5/checkpoints", 124)
    print(json.dumps({"prepared": str(output), "resume_update": 124, "next_update": 125}))


if __name__ == "__main__":
    main()
