"""Isolated historical C6 continuation with two counted GPU acceptance updates."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from harness_rl.r19_curriculum import digest
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import harness_source_hash
from harness_rl.reward.r19_runtime import implementation_hash

BASE = Path("/workspace/artifacts")
PARENT = BASE / "r19_refill_c5_174_d641f73bc58341f7_release/C6"
OUTPUT = BASE / "r19_c6_nodrtulu_from100_20261129"
MANIFEST = "c8b7f3b32f2ed61742da247a6d62d490c8b6ebfc0189267296a200541fa64d87"


def phase_limits(resume: int) -> tuple[int, int]:
    if not 99 <= resume < 199:
        raise ValueError("C6 ablation requires native 99 through 198")
    return (resume + 2, 1) if resume < 101 else (200, 25)


def parent() -> Journal:
    source = object.__new__(Journal)
    source.root = PARENT / "restricted-curriculum"
    return source


RECOVERY_OUTPUT = BASE / "r19_c6_s233_recovery_20261203"


FRESH_OUTPUT = BASE / "r19_c6_route_audit_20261203"


RESTART_OUTPUT = BASE / "r19_c6_eval_scoped_20261203"


def recipe(
    *,
    continuation: bool = False,
    recovery: bool = False,
    fresh: bool = False,
    restart: bool = False,
) -> dict[str, Any]:
    manifest = parent().read("run_manifest.json")
    if digest(manifest) != MANIFEST or OUTPUT.resolve() != OUTPUT:
        raise ValueError("C6 parent or destination identity mismatch")
    config = deepcopy(manifest["recipe"])
    if continuation:
        config["updates"]["C6"] = 300
        config["difficulty"]["version"] = "r19-difficulty/c6-s299"
        output = BASE / "r19_c6_drtulu_s199_20261201"
    else:
        output = OUTPUT
    if restart and not fresh:
        raise ValueError("restart requires fresh S199 inputs")
    if fresh:
        if not continuation or recovery:
            raise ValueError("fresh S199 run requires continuation without replay")
        output = RESTART_OUTPUT if restart else FRESH_OUTPUT
    if recovery:
        if not continuation:
            raise ValueError("S224 recovery requires DR Tulu continuation")
        output = RECOVERY_OUTPUT
    config["experiment"] = "r19_c6_drtulu_s299" if continuation else "r19_c6_no_drtulu"
    config["deployment"]["output_root"] = str(output)
    config["patient_reward"]["implementation_sha256"] = implementation_hash()
    config["acceptance_receipt"] = str(output / "acceptance.json")
    return config


def check_fresh_inputs(stage: Path) -> None:
    judge = stage / "restricted-judge"
    initializations = stage / "restricted-curriculum/initializations"
    if initializations.is_symlink() or (
        initializations.exists() and any(initializations.iterdir())
    ):
        raise ValueError("fresh S199 run requires empty fixed evaluation initializations")
    if judge.is_symlink() or any(path.name != "dr-tulu" for path in judge.iterdir()):
        raise ValueError("fresh S199 run cannot inherit judge requests")
    updates = stage / "restricted-curriculum/updates"
    if updates.exists() and any(
        path.name not in {"197", "198", "199"} for path in updates.iterdir()
    ):
        raise ValueError("fresh S199 run cannot inherit successor batches")


def prepare(*, continuation: bool = False, fresh: bool = False, restart: bool = False) -> None:
    from harness_rl.r19_c5_restore import copy_tree
    from harness_rl.r19_recovery import verify_checkpoint

    config = recipe(continuation=continuation, fresh=fresh, restart=restart)
    output = Path(config["deployment"]["output_root"])
    start = 199 if continuation else 99
    old = parent()
    source = old.read("run_manifest.json")
    receipt = old.read(f"checkpoints/{start}.json")
    stage = output / "C6"
    if fresh:
        check_fresh_inputs(stage)
    native = stage / "checkpoints"
    if continuation:
        from harness_rl.r19_recovery import file_hash

        verify_checkpoint(old, PARENT / "checkpoints", start)
        source_states = PARENT / "restricted-judge/dr-tulu"
        copied_states = stage / "restricted-judge/dr-tulu"
        originals = {p.name: file_hash(p) for p in source_states.glob("*.json")}
        copies = {p.name: file_hash(p) for p in copied_states.glob("*.json")}
        if len(originals) != 1140 or originals != copies:
            raise ValueError("incomplete DR Tulu case state")
    else:
        binding = json.loads((output / "source-checkpoint.json").read_text())
        if binding["source_receipt"] != digest(receipt) or receipt["manifest_hash"] != MANIFEST:
            raise ValueError("independent copy does not match historical source")
    store = Journal(stage / "restricted-curriculum")
    manifest = dict(
        source,
        recipe=config,
        difficulty=config["difficulty"],
        config_hash=digest(config),
        harness_source_hash=harness_source_hash(),
        reward_implementation=implementation_hash(),
    )
    store.write("run_manifest.json", manifest)
    for update in range(start - 2, start + 1):
        prefix = f"updates/{update}"
        batch = old.read(prefix + "/batch.json")
        if batch["manifest_hash"] != MANIFEST or len(set(batch["groups"])) != 24:
            raise ValueError("inherited batch identity drift")
        if update == start and digest(batch) != receipt["batch_hash"]:
            raise ValueError("parent checkpoint batch mismatch")
        store.blob(old.read_blob(batch["samples"]))
        for path in (old.root / prefix).iterdir():
            if path.name != "batch.json" and not (store.root / prefix / path.name).exists():
                copy_tree(path, store.root / prefix / path.name)
        store.write(prefix + "/batch.json", dict(batch, manifest_hash=digest(manifest)))
    store.write(
        f"checkpoints/{start}.json",
        dict(
            receipt,
            checkpoint_root=str(native),
            manifest_hash=digest(manifest),
            batch_hash=digest(store.read(f"updates/{start}/batch.json")),
        ),
    )
    verify_checkpoint(store, native, start)
    (stage / "restricted-judge").mkdir(mode=0o700, exist_ok=True)
    from harness_rl.util.atomic_io import atomic_write_json

    if fresh:
        check_fresh_inputs(stage)
    atomic_write_json(output / "recipe.json", config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    prepare(continuation=args.continuation, fresh=args.fresh, restart=args.restart)
