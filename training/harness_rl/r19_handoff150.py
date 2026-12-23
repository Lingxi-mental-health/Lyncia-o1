"""Identified C4 full-state continuation; old records remain immutable."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

from harness_rl.r19_curriculum import digest
from harness_rl.r19_handoff125 import target_lock
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import verify_checkpoint

PARENT = Path("/workspace/artifacts/r19_c4_handoff125_5d8558489fe6328c_release/C4")
SOURCE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "exp/2026-11-20_r19-formal/handoff150-source.json"
    ).read_text()
)
MARKER = "handoff/c4-150.json"


def parent_store() -> Journal:
    store = object.__new__(Journal)
    store.root = PARENT / "restricted-curriculum"
    return store


def destination(config: Mapping[str, Any]) -> Path:
    target = target_lock()
    suffix = "release" if config["launch_allowed"] else "cpu"
    return PARENT.parent.parent / f"r19_c4_handoff150_{target['source'][:16]}_{suffix}"


def manifest_for(source: dict[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    target = target_lock()
    if digest(source) != SOURCE["manifest"] or source["stage"] != "C4":
        raise ValueError("C4-150 source manifest mismatch")
    expected = copy.deepcopy(source["recipe"])
    expected["deployment"]["output_root"] = str(destination(config))
    expected["patient_reward"]["implementation_sha256"] = target["implementation"]
    for key in ("launch_allowed", "acceptance_receipt"):
        expected[key] = config[key]
    if config != expected:
        raise ValueError("C4-150 recipe drift")
    return dict(
        source,
        recipe=dict(config),
        config_hash=digest(config),
        harness_source_hash=target["source"],
        reward_implementation=target["implementation"],
    )


def verify_batch(batch: dict[str, Any], update: int, manifest_hash: str) -> None:
    if (
        batch["update"] != update
        or batch["manifest_hash"] != manifest_hash
        or digest(dict(batch, manifest_hash=SOURCE["manifest"])) != SOURCE["batches"][str(update)]
    ):
        raise ValueError("C4-150 imported batch mismatch")


def verify_origin(store: Journal, config: Mapping[str, Any], load: Path, update: int) -> None:
    if (
        update != 149
        or load.resolve() != PARENT / "checkpoints"
        or store.root != destination(config) / "C4/restricted-curriculum"
    ):
        raise ValueError("unexpected C4-150 checkpoint origin")
    manifest = manifest_for(parent_store().read("run_manifest.json"), config)
    current = digest(manifest)
    if store.read("run_manifest.json") != manifest or store.read(MARKER) != {
        "source": SOURCE,
        "child_manifest": current,
    }:
        raise ValueError("C4-150 handoff lineage mismatch")
    receipt = store.read("checkpoints/149.json")
    if (
        digest(dict(receipt, manifest_hash=SOURCE["manifest"], batch_hash=SOURCE["batches"]["149"]))
        != SOURCE["checkpoint"]
    ):
        raise ValueError("C4-150 checkpoint receipt mismatch")
    for update in range(149, 172):
        verify_batch(store.read(f"updates/{update}/batch.json"), update, current)


def prepare(config: dict[str, Any]) -> Path:
    parent = parent_store()
    manifest = manifest_for(parent.read("run_manifest.json"), config)
    receipt = parent.read("checkpoints/149.json")
    if digest(receipt) != SOURCE["checkpoint"]:
        raise ValueError("C4-150 parent checkpoint receipt drift")
    # No unarchived generation may be discarded by this specific transition.
    if any((parent.root / "updates/172/attempts").glob("*.json")) or any(
        (parent.root / "updates/172/groups").glob("*.json")
    ):
        raise ValueError("C4-150 transition found newer generation")
    verify_checkpoint(parent, PARENT / "checkpoints", 149)
    from harness_rl.r19_recovery import require_settled_requests

    prior = os.environ.get("HARNESS_R19_LEDGER")
    os.environ["HARNESS_R19_LEDGER"] = str(PARENT / "restricted-judge")
    try:
        require_settled_requests(parent, 172)
    finally:
        if prior is None:
            os.environ.pop("HARNESS_R19_LEDGER", None)
        else:
            os.environ["HARNESS_R19_LEDGER"] = prior
    out = destination(config)
    if out.exists():
        existing = object.__new__(Journal)
        existing.root = out / "C4/restricted-curriculum"
        verify_origin(existing, config, PARENT / "checkpoints", 149)
        return out
    with TemporaryDirectory(dir=out.parent, prefix=".handoff150-") as tmp:
        staging = Path(tmp) / "run"
        store = Journal(staging / "C4/restricted-curriculum")
        store.write("run_manifest.json", manifest)
        for update in range(149, 172):
            name = f"updates/{update}/batch.json"
            old = parent.read(name)
            if digest(old) != SOURCE["batches"][str(update)]:
                raise ValueError("C4-150 source batch drift")
            batch = dict(old, manifest_hash=digest(manifest))
            verify_batch(batch, update, digest(manifest))
            if update > 149:
                store.blob(parent.read_blob(old["samples"]))
            store.write(name, batch)
        store.write(
            "checkpoints/149.json",
            dict(
                receipt,
                manifest_hash=digest(manifest),
                batch_hash=digest(store.read("updates/149/batch.json")),
            ),
        )
        store.write(MARKER, {"source": SOURCE, "child_manifest": digest(manifest)})
        (staging / "recipe.json").write_text(json.dumps(config, indent=2) + "\n")
        os.rename(staging, out)
    verify_origin(store_for(out), config, PARENT / "checkpoints", 149)
    return out


def store_for(output: Path) -> Journal:
    store = object.__new__(Journal)
    store.root = output / "C4/restricted-curriculum"
    return store


def main() -> None:
    from harness_rl.r19_train import load_config, stage_environment
    from harness_rl.r19_rollout import replay_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config) if args.config else load_config()
    if args.config is None:
        config["deployment"]["output_root"] = str(destination(config))
    out = prepare(config)
    env = stage_environment(config, "C4", load=str(PARENT / "checkpoints"), resume_update=149)
    if env["R16_START_ROLLOUT_ID"] != "150" or env["R16_RESUME_FULL_STATE"] != "1":
        raise ValueError("C4-150 restore flags differ")
    for update in range(150, 172):
        groups = replay_batch(store_for(out), update)
        print(
            json.dumps({"update": update, "groups": len(groups), "samples": sum(map(len, groups))}),
            flush=True,
        )
    print(json.dumps({"cpu_recovery": "passed", "next_fresh_update": 172, "output": str(out)}))


if __name__ == "__main__":
    main()
