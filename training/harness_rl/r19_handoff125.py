"""Isolated import of one identified C4 checkpoint and seven sealed batches."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

from harness_rl.r19_curriculum import digest
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import harness_source_hash
from harness_rl.reward.r19_runtime import implementation_hash

PARENT = Path("/workspace/artifacts/r19_formal_20261120/C4")
SOURCE_MANIFEST = "4eb0cdfb164991b5e2b5407b48cb74ba11e150ac3194dca409cecdde7c703837"
SOURCE_CHECKPOINT = "143e54d98a1819954991acd16d9c9f3c22d2505125ba55f9291ab6d0c2be1347"
SOURCE_BATCHES = {
    124: "ca1581965a01f5c4274ca41665e91b0c581baad0292e78cf7fbc571abf094e7f",
    125: "ee84068927abf0f5d75b67aba5d7fb69fe9c71deac88b8c57635a7c614af6e59",
    126: "4743d5ac32c4b3d065f6b32fb10d15f0deb4970da158c87696a6463470234b70",
    127: "05f4b0ea2a4016378d55b25cde9f30fc1c0fa9e1e991b8280b7e5f6863a25ce8",
    128: "158495325e78c9f197cf38c4022166501aaeafb5aa54441389bd649a8cf3fa66",
    129: "36065e35b50edfcb0ea70d854812de38de553050b94a482b9ce8d22b9cb930b5",
    130: "cd15fbd40839ac81ea435c904b8aca35461fd511c15fe7690b59e7ef3d52e563",
    131: "d9c1da2d183b9a5f3ae924645c93dbef07fd4a0513dc99162460eaa4ac3828f4",
}
TARGET_LOCK = (
    Path(__file__).resolve().parents[1] / "exp/2026-11-20_r19-formal/handoff125-target.json"
)
MARKER = "handoff/c4-125.json"


def target_lock() -> dict[str, str]:
    target = json.loads(TARGET_LOCK.read_text())
    if target != {"source": harness_source_hash(), "implementation": implementation_hash()}:
        raise ValueError("unreviewed C4 handoff target")
    return target


def destination(*, released: bool = False) -> Path:
    target = json.loads(TARGET_LOCK.read_text())
    return PARENT.parent.parent / (
        "r19_c4_handoff125_" + target["source"][:16] + ("_release" if released else "_cpu")
    )


def acceptance_destination() -> Path:
    return destination().with_name(destination().name.removesuffix("_cpu") + "_acceptance")


def configured_destination(config: Mapping[str, Any]) -> Path:
    if not config["launch_allowed"] and config["deployment"]["output_root"] == str(
        acceptance_destination()
    ):
        return acceptance_destination()
    return destination(released=config["launch_allowed"])


def child_journal(store: Journal) -> bool:
    return store.root.parent.parent.name.startswith("r19_c4_handoff125_") and any(
        store.root == root / "C4/restricted-curriculum"
        for root in (destination(), destination(released=True), acceptance_destination())
    )


def parent_store() -> Journal:
    # Journal's constructor creates directories and chmods its root.
    parent = object.__new__(Journal)
    parent.root = PARENT / "restricted-curriculum"
    return parent


def child_manifest(parent: dict[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    target = target_lock()
    if digest(parent) != SOURCE_MANIFEST or parent["stage"] != "C4":
        raise ValueError("unexpected C4 handoff parent manifest")
    expected = copy.deepcopy(parent["recipe"])
    expected["deployment"]["output_root"] = str(configured_destination(config))
    expected["patient_reward"]["implementation_sha256"] = target["implementation"]
    for key in ("acceptance_receipt", "launch_allowed"):
        expected[key] = config[key]  # independently enforced by the native launch gate
    if config != expected:
        raise ValueError("C4 handoff recipe drift")
    return dict(
        parent,
        recipe=dict(config),
        config_hash=digest(config),
        harness_source_hash=target["source"],
        reward_implementation=target["implementation"],
    )


def verify_imported_batch(batch: dict[str, Any], update: int, child_hash: str) -> None:
    if (
        batch["manifest_hash"] != child_hash
        or batch["update"] != update
        or digest(dict(batch, manifest_hash=SOURCE_MANIFEST)) != SOURCE_BATCHES[update]
    ):
        raise ValueError("C4 imported batch identity mismatch")


def verify_origin(store: Journal, config: Mapping[str, Any], load: Path, update: int) -> None:
    if (
        store.root != configured_destination(config) / "C4/restricted-curriculum"
        or update != 124
        or load.resolve() != PARENT / "checkpoints"
    ):
        raise ValueError("unexpected external C4 checkpoint")
    parent = parent_store()
    manifest = child_manifest(parent.read("run_manifest.json"), config)
    child_hash = digest(manifest)
    if store.read("run_manifest.json") != manifest or store.read(MARKER) != origin(child_hash):
        raise ValueError("C4 handoff lineage mismatch")
    receipt = store.read("checkpoints/124.json")
    if (
        digest(dict(receipt, manifest_hash=SOURCE_MANIFEST, batch_hash=SOURCE_BATCHES[124]))
        != SOURCE_CHECKPOINT
    ):
        raise ValueError("C4 handoff checkpoint identity mismatch")
    for i in SOURCE_BATCHES:
        verify_imported_batch(store.read(f"updates/{i}/batch.json"), i, child_hash)


def origin(child_hash: str) -> dict[str, Any]:
    return dict(
        parent_manifest=SOURCE_MANIFEST,
        parent_checkpoint=SOURCE_CHECKPOINT,
        parent_batches={str(k): v for k, v in SOURCE_BATCHES.items()},
        child_manifest=child_hash,
    )


def prepare(config: dict[str, Any]) -> Path:
    parent = parent_store()
    manifest = child_manifest(parent.read("run_manifest.json"), config)
    child_hash = digest(manifest)
    receipt = parent.read("checkpoints/124.json")
    if digest(receipt) != SOURCE_CHECKPOINT:
        raise ValueError("C4 parent checkpoint receipt mismatch")
    out = configured_destination(config)
    if out.exists():
        existing = parent_store()
        existing.root = out / "C4/restricted-curriculum"
        verify_origin(existing, config, PARENT / "checkpoints", 124)
        return out
    with TemporaryDirectory(dir=out.parent, prefix=".handoff125-") as tmp:
        staging = Path(tmp) / "run"
        store = Journal(staging / "C4/restricted-curriculum")
        store.write("run_manifest.json", manifest)
        for i, expected in SOURCE_BATCHES.items():
            name = f"updates/{i}/batch.json"
            old = parent.read(name)
            if digest(old) != expected or old["manifest_hash"] != SOURCE_MANIFEST:
                raise ValueError("unexpected archived C4 batch")
            batch = dict(old, manifest_hash=child_hash)
            verify_imported_batch(batch, i, child_hash)
            if i != 124:
                store.blob(parent.read_blob(old["samples"]))
            store.write(name, batch)
        store.write(
            "checkpoints/124.json",
            dict(
                receipt,
                manifest_hash=child_hash,
                batch_hash=digest(store.read("updates/124/batch.json")),
            ),
        )
        store.write(MARKER, origin(child_hash))
        (staging / "recipe.json").write_text(json.dumps(config, indent=2) + "\n")
        os.rename(staging, out)
    return out


def main() -> None:
    from harness_rl.r19_train import load_config, stage_environment
    from harness_rl.r19_rollout import replay_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="exact target release recipe (defaults to locked CPU recipe)"
    )
    parser.add_argument(
        "--acceptance", action="store_true", help="prepare locked C4 GPU acceptance input"
    )
    args = parser.parse_args()
    if args.acceptance and args.config:
        parser.error("acceptance requires the locked default recipe")
    config = load_config(args.config) if args.config else load_config()
    if args.config is None:
        config["deployment"]["output_root"] = str(
            acceptance_destination() if args.acceptance else destination()
        )
    out = prepare(config)
    env = stage_environment(config, "C4", load=str(PARENT / "checkpoints"), resume_update=124)
    store = Journal(Path(env["HARNESS_R19_JOURNAL"]))
    if env["R16_RESUME_FULL_STATE"] != "1" or env["R16_START_ROLLOUT_ID"] != "125":
        raise ValueError("incorrect C4 full-state handoff")
    for i in range(125, 132):
        groups = replay_batch(store, i)
        batch = store.read(f"updates/{i}/batch.json")
        for gid, group in zip(batch["groups"], groups, strict=True):
            if {s.group_index for s in group} != {gid} or {s.index for s in group} != set(
                range(8 * gid, 8 * gid + 8)
            ):
                raise ValueError("imported sample identity mismatch")
        print(
            json.dumps(dict(step=i + 1, groups=len(groups), samples=sum(map(len, groups)))),
            flush=True,
        )
    print(json.dumps(dict(cpu_recovery="passed", next_fresh_update=132, output=str(out))))


if __name__ == "__main__":
    main()
