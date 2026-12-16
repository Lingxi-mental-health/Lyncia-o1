"""Run identity, patient audit and complete-checkpoint receipts for R19."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, cast

from harness_rl.r19_curriculum import digest, quotas
from harness_rl.r19_journal import Journal
from harness_rl.reward.r19_admission import policy_config


def journal() -> Journal:
    root = os.environ.get("HARNESS_R19_JOURNAL", "")
    if not root or not Path(root).is_absolute():
        raise ValueError("R19 difficulty requires an absolute journal directory")
    return Journal(Path(root))


def archive_initialization(
    env: Any,
    persona: Any,
    state: Any,
    group_id: str | None,
    scope: Any = None,
    *,
    eval_update: int | None = None,
) -> str:
    if not group_id or not callable(getattr(env, "audit_initialization", None)):
        raise ValueError("difficulty rollout requires auditable patient initialization")
    store = journal()
    value = {
        "patient": env.audit_initialization(),
        "raw_profile": persona.raw,
        "client_info": persona.client_info,
        "course_state": state.to_dict(),
    }
    key = digest([group_id, scope])
    name = "initializations/" + key + ".json"
    if eval_update is not None:
        if type(eval_update) is not int or eval_update < -1:
            raise ValueError("invalid fixed evaluation update")
        name = f"fixed-evaluations/{eval_update}/{name}"
    store.write(name, value)
    return name


def check_future_evaluations(journal_root: Path, resume: int) -> None:
    root = journal_root / "fixed-evaluations"
    if root.is_symlink():
        raise ValueError("unsafe fixed evaluation directory")
    if root.exists():
        for entry in root.iterdir():
            if (
                entry.is_symlink()
                or not entry.is_dir()
                or not entry.name.isdecimal()
                or int(entry.name) > resume
            ):
                raise ValueError(
                    "unexpected fixed evaluation directory before sampling: " + entry.name
                )


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def harness_source_hash() -> str:
    """Bind the same native implementation at initial launch and stage transitions."""
    root = Path(__file__).resolve().parents[1]
    return digest(
        {
            str(p.relative_to(root)): file_hash(p)
            for p in sorted((root / "harness_rl").rglob("*.py"))
        }
    )


# One authorized cross-version pilot transition, bound to the original job.
PILOT_C1 = Path("/workspace/artifacts/r19_pilot_veto64_early_drain2/C1/checkpoints")
PILOT_C1_MANIFEST = "e108ba9a3415b0c0160dc6162a7d11b9c449981b8eabdd7d2900eb90ee772e60"
PILOT_C1_RECEIPT = "d731806655f5bfc35e7a390fa35e897c1edc74c3057ac6b52374560d2cb6e30e"


PILOT_C2 = Path("/workspace/artifacts/r19_pilot_quota_refill/C2/checkpoints")
PILOT_C2_MANIFEST = "5bac48773ec516c92619ad42c73cb52098efedb7467df341677e06f128306e79"
PILOT_C2_RECEIPT = "bba0402e30b035dfe9532fae97178216023f814bf284c0d19968bdf2dfdcbcbc"


FORMAL_C2 = Path("/workspace/artifacts/r19_formal_20261120/C2/checkpoints")
FORMAL_C2_MANIFEST = "9f55c52979979a5bac199739058870b601f97e0dc1579dfd042a5892dded33c1"
FORMAL_C2_RECEIPT = "249f90e0ee5e3abe0fab23992883d2efac8fde67625074b1f2c48153b1419e8b"


def _formal_c2_handoff(config: Mapping[str, Any], stage: str, root: Path) -> bool:
    return (
        stage == "C3"
        and config.get("experiment") != "r19_local"
        and config.get("version") == "r19-train/11"
        and root == FORMAL_C2
        and root == root.resolve()
        and Path(config["deployment"]["output_root"]) == FORMAL_C2.parents[1]
    )


def _c2_handoff(config: Mapping[str, Any], stage: str, root: Path) -> bool:
    from harness_rl.r19_train import C3_PILOT_OUTPUT

    return (
        stage == "C3"
        and config.get("experiment") == "r19_pilot"
        and config["deployment"]["output_root"] == C3_PILOT_OUTPUT
        and root == PILOT_C2
        and root == root.resolve()
    )


PILOT_C4 = Path("/workspace/artifacts/r19_pilot_c3_10step_scoped/C4/checkpoints")
PILOT_C4_MANIFEST = "9cf4c8589635ec185c9410a6c55d620b0ea3de6e555e0db359c4f8ee79596849"
PILOT_C4_RECEIPT = "fb31940dea773f5d3d0e952f0bf9fba657975842ae93b8828638cd4943a6b60c"


PILOT_C5 = Path("/workspace/artifacts/r19_pilot_c5_scoped_k/C5/checkpoints")
PILOT_C5_MANIFEST = "b92db9205d9015738c94d2b5b1f253f0de970307dab97560b675741436dee373"
PILOT_C5_RECEIPT = "aa2fdbc86f5c7361a8a3df6f0e5b22ca95f76c6b5b802ed79a1a6eb429018b1d"


def _c5_handoff(config: Mapping[str, Any], stage: str, root: Path) -> bool:
    from harness_rl.r19_train import C6_PILOT_OUTPUT

    return (
        stage == "C6"
        and config.get("experiment") == "r19_pilot"
        and config["deployment"]["output_root"] == C6_PILOT_OUTPUT
        and root == PILOT_C5
        and root.resolve() == root
    )


def _c4_handoff(config: Mapping[str, Any], stage: str, root: Path) -> bool:
    from harness_rl.r19_train import C5_PILOT_OUTPUT

    return (
        stage == "C5"
        and config.get("experiment") == "r19_pilot"
        and config["deployment"]["output_root"] == C5_PILOT_OUTPUT
        and root == PILOT_C4
        and root == root.resolve()
    )


def _pilot_handoff(config: Mapping[str, Any], stage: str, root: Path) -> bool:
    return (
        stage == "C2"
        and config.get("experiment") == "r19_pilot"
        and config["deployment"]["output_root"]
        == "/workspace/artifacts/r19_pilot_quota_refill"
        and root == PILOT_C1
        and root.resolve() == root
    )


def preceding_checkpoint(config: Mapping[str, Any], stage: str, root: Path) -> tuple[str, int]:
    """Resolve the immediate predecessor within this run, without requiring its files yet."""
    if stage not in {"C2", "C3", "C4", "C5", "C6"}:
        raise ValueError("cross-stage initialization requires C2-C6")
    previous = "C" + str(int(stage[1:]) - 1)
    expected = Path(config["deployment"]["output_root"]) / previous / "checkpoints"
    if not (
        _pilot_handoff(config, stage, root)
        or _c2_handoff(config, stage, root)
        or _c4_handoff(config, stage, root)
        or _c5_handoff(config, stage, root)
    ) and (not root.is_absolute() or root.resolve() != expected.resolve()):
        raise ValueError(
            "initialization requires this run's immediately preceding stage checkpoint"
        )
    return previous, config["updates"][previous] - 1


def verify_preceding_checkpoint(
    config: Mapping[str, Any], stage: str, root: Path
) -> dict[str, Any]:
    """Require a completed, source-compatible predecessor before loading its weights."""
    from harness_rl.r19_engine import verify_provider
    from harness_rl.reward.r19_runtime import implementation_hash

    previous, update = preceding_checkpoint(config, stage, root)
    root = root.resolve()
    journal_root = root.parent / "restricted-curriculum"
    if not journal_root.is_dir():
        raise ValueError("preceding stage recovery journal missing")
    store = Journal(journal_root)
    manifest = store.read("run_manifest.json")
    provider = verify_provider(Path(config["deployment"]["engine_root"]) / "r19-provider.json")
    if _formal_c2_handoff(config, stage, root):
        # Bind the approved admission migration to the pinned C2 manifest.
        # Original manifests/receipts remain immutable; verify all native shards below.
        expected_recipe = dict(manifest["recipe"])
        expected_recipe["admission"] = policy_config()
        expected_recipe["patient_reward"] = {
            **expected_recipe["patient_reward"],
            "implementation_sha256": implementation_hash(),
        }
        expected_recipe["acceptance_receipt"] = config.get("acceptance_receipt")
        if (
            digest(manifest) != FORMAL_C2_MANIFEST
            or digest(store.read(f"checkpoints/{update}.json")) != FORMAL_C2_RECEIPT
            or manifest["engine_provider_hash"] != digest(provider)
            or config != expected_recipe
            or update != 99
            or (root / "latest_checkpointed_iteration.txt").read_text().strip() != "99"
        ):
            raise ValueError("formal C2 NA-repair handoff identity mismatch")
        return verify_checkpoint(store, root, update)
    if _c5_handoff(config, stage, root):
        if (
            digest(manifest) != PILOT_C5_MANIFEST
            or digest(store.read(f"checkpoints/{update}.json")) != PILOT_C5_RECEIPT
            or manifest["engine_provider_hash"] != digest(provider)
            or (root / "latest_checkpointed_iteration.txt").read_text().strip() != str(update)
        ):
            raise ValueError("pilot C5 handoff identity mismatch")
        return verify_checkpoint(store, root, update)
    if _c4_handoff(config, stage, root):
        if (
            digest(manifest) != PILOT_C4_MANIFEST
            or manifest["engine_provider_hash"] != digest(provider)
            or digest(store.read(f"checkpoints/{update}.json")) != PILOT_C4_RECEIPT
            or (root / "latest_checkpointed_iteration.txt").read_text().strip() != str(update)
        ):
            raise ValueError("pilot C4 handoff identity mismatch")
        return verify_checkpoint(store, root, update)
    if _c2_handoff(config, stage, root):
        if (
            digest(manifest) != PILOT_C2_MANIFEST
            or digest(store.read(f"checkpoints/{update}.json")) != PILOT_C2_RECEIPT
            or (root / "latest_checkpointed_iteration.txt").read_text().strip() != str(update)
        ):
            raise ValueError("pilot C2 handoff identity mismatch")
        return verify_checkpoint(store, root, update)
    if _pilot_handoff(config, stage, root):
        if (
            digest(manifest) != PILOT_C1_MANIFEST
            or manifest["engine_provider_hash"] != digest(provider)
            or digest(store.read(f"checkpoints/{update}.json")) != PILOT_C1_RECEIPT
        ):
            raise ValueError("pilot C1 handoff identity mismatch")
        return verify_checkpoint(store, root, update)
    expected = {
        "stage": previous,
        "config_hash": digest(config),
        "recipe": config,
        "reward_implementation": implementation_hash(),
        "harness_source_hash": harness_source_hash(),
        "engine_provider_hash": digest(provider),
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("R19 predecessor identity differs from the current run")
    return verify_checkpoint(store, root, update)


def inventory(root: Path) -> dict[str, str]:
    """Bind every native checkpoint shard; symlinks and incomplete trees fail closed."""
    if not root.is_dir():
        raise ValueError("checkpoint directory missing")
    paths = sorted(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("checkpoint cannot contain symlinks")
    shards = [p for p in paths if p.is_file()]
    # SHA-256 releases the GIL for these 1 MiB blocks. Keep full-byte validation
    # and stable inventory order while bounding CPU/read concurrency to four.
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(zip((str(p.relative_to(root)) for p in shards), pool.map(file_hash, shards)))
    if not files:
        raise ValueError("checkpoint has no shards")
    return files


def checkpoint_identity(root: Path, iteration: int | None = None) -> dict[str, Any]:
    if iteration is None:
        iteration = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
    if iteration < 0:
        raise ValueError("invalid initial checkpoint iteration")
    return {
        "root": str(root.resolve()),
        "iteration": iteration,
        "files": inventory(root / f"iter_{iteration:07d}"),
    }


def verify_initial_checkpoint(store: Journal, root: Path) -> dict[str, Any]:
    if any((store.root / "checkpoints").glob("*.json")):
        raise ValueError(
            "a complete stage checkpoint exists; resume it instead of restarting initialization"
        )
    expected = store.read("run_manifest.json")["initial_checkpoint"]
    if expected != checkpoint_identity(root, expected["iteration"]):
        raise ValueError("initial checkpoint identity changed")
    return cast(dict[str, Any], expected)


def publish_checkpoint(args: Any, update: int) -> None:
    """Called on rank zero only after synchronous native save and all-rank barrier."""
    store = journal()
    manifest = store.read("run_manifest.json")
    batch = store.read(f"updates/{update}/batch.json")
    checkpoint = Path(args.save) / f"iter_{update:07d}"
    if Path(args.save, "latest_checkpointed_iteration.txt").read_text().strip() != str(update):
        raise ValueError("checkpoint marker does not match saved update")
    config = manifest["difficulty"]
    store.write(
        f"checkpoints/{update}.json",
        {
            "version": 1,
            "manifest_hash": digest(manifest),
            "completed_updates": update + 1,
            "stage": manifest["stage"],
            "batch_hash": digest(batch),
            "quota_state": quotas(config, manifest["stage"], update),
            "checkpoint_root": str(Path(args.save).resolve()),
            "files": inventory(checkpoint),
            "sampler": "counter-based/1",
            "native_full_state": True,
        },
    )


def verify_checkpoint(store: Journal, root: Path, update: int) -> dict[str, Any]:
    if type(update) is not int or update < 0:
        raise ValueError("invalid recovery update")
    receipt = store.read(f"checkpoints/{update}.json")
    manifest = store.read("run_manifest.json")
    if (
        receipt.get("version") != 1
        or receipt.get("native_full_state") is not True
        or receipt.get("sampler") != "counter-based/1"
        or receipt["manifest_hash"] != digest(manifest)
        or receipt["completed_updates"] != update + 1
        or receipt["stage"] != manifest["stage"]
        or receipt["checkpoint_root"] != str(root.resolve())
        or receipt["files"] != inventory(root / f"iter_{update:07d}")
        or receipt["batch_hash"] != digest(store.read(f"updates/{update}/batch.json"))
        or receipt["quota_state"] != quotas(manifest["difficulty"], manifest["stage"], update)
    ):
        raise ValueError("recovery checkpoint identity mismatch")
    saved = [int(p.stem) for p in (store.root / "checkpoints").glob("*.json")]
    if saved and update != max(saved):
        raise ValueError("resume requires latest complete receipt; historical rollback is separate")
    return cast(dict[str, Any], receipt)


def verify_inputs(files: dict[str, str | None]) -> None:
    for name, expected in files.items():
        path = Path(name)
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("invalid frozen input path")
        actual = file_hash(path) if path.exists() else None
        if actual != expected:
            raise ValueError("frozen R19 input changed: " + name)


def attempt_plans(store: Journal, prefix: str, attempt: str) -> list[dict[str, Any]]:
    plans = store.read(f"{prefix}/attempts/{attempt}.json")["groups"]
    extension = f"{prefix}/overlap/{attempt}.json"
    if store.exists(extension):
        plans += store.read(extension)
    directory = store.root / prefix / "overlap" / attempt
    for path in sorted(directory.glob("*.json")):
        plan = store.read(f"{prefix}/overlap/{attempt}/{path.name}")
        if path.stem != str(plan["group_index"]):
            raise ValueError("invalid overlap group identity")
        plans.append(plan)
    if len({p["group_index"] for p in plans}) != len(plans):
        raise ValueError("duplicate R19 attempt group")
    return plans


def _sealed_surplus_sessions(store: Journal, before_update: int) -> set[str]:
    sessions: set[str] = set()
    for batch_path in (store.root / "updates").glob("*/batch.json"):
        update = int(batch_path.parent.name)
        if update >= before_update:
            continue
        prefix = f"updates/{update}"
        batch = store.read(f"{prefix}/batch.json")
        if batch["update"] != update or len(set(batch["groups"])) != 24:
            raise ValueError("invalid sealed training batch")
        for path in (batch_path.parent / "groups").glob("*.json"):
            group = int(path.stem)
            if group in batch["groups"]:
                continue
            record = store.read(f"{prefix}/groups/{group}.json")
            plan = record["plan"]
            if (
                record["reason"] == "unneeded_after_selection"
                and not record["valid"]
                and plan["group_index"] == group
                and plan["update"] == update
            ):
                for index in range(8 * group, 8 * group + 8):
                    sessions.add(
                        f"train_r19_{plan['stage']}_{plan['wave']}_{update}_{index}_{record['attempt']}"
                    )
    # A replenishment wave can follow a closed partial selection before a
    # batch exists. Only durable completion + drain + explicit surplus together
    # prove a session from this update will never be retried or selected.
    prefix = f"updates/{before_update}"
    for done in (store.root / prefix / "attempts").glob("*-done.json"):
        attempt = done.name.removesuffix("-done.json")
        if not store.read(f"{prefix}/attempts/{done.name}")["fixed_selection"]:
            continue
        if not (store.root / prefix / "wave-gates" / attempt / "closed").is_file():
            continue
        for plan in attempt_plans(store, prefix, attempt):
            group = plan["group_index"]
            record = store.read(f"{prefix}/groups/{group}.json")
            if (
                plan["update"] == before_update
                and record["plan"] == plan
                and record["attempt"] == attempt
                and record["reason"] == "unneeded_after_selection"
                and record["valid"] is False
            ):
                for index in range(8 * group, 8 * group + 8):
                    sessions.add(
                        f"train_r19_{plan['stage']}_{plan['wave']}_{before_update}_{index}_{attempt}"
                    )
    return sessions


def _closed_rejected_group(
    store: Journal,
    prefix: str,
    attempt: str,
    plans: list[dict[str, Any]],
    receipt: dict[str, Any],
    finished: dict[str, Any],
    before_update: int,
) -> bool:
    """Account for cancelled surplus without resolving or retrying unknown HTTP calls."""
    if (
        finished.get("fixed_selection") is not True
        or not (store.root / prefix / "wave-gates" / attempt / "closed").is_file()
    ):
        return False
    plan = receipt["plan"]
    selected: set[int] = set()
    if store.exists(f"{prefix}/batch.json"):
        batch = store.read(f"{prefix}/batch.json")
        selected = set(batch["groups"])
        if batch["update"] != plan["update"] or len(selected) != 24:
            return False
    else:
        next_wave = plan["wave"] + 1
        path = f"{prefix}/waves/{next_wave}.json"
        if plan["update"] != before_update or not store.exists(path):
            return False
        refill = store.read(path)
        if not refill or any(
            row["update"] != before_update
            or row["stage"] != plan["stage"]
            or row["wave"] != next_wave
            or row["group_index"] == plan["group_index"]
            for row in refill
        ):
            return False
    completed = 0
    for plan in plans:
        name = f"{prefix}/groups/{plan['group_index']}.json"
        if not store.exists(name):
            return False
        group = store.read(name)
        if group["plan"] != plan or group["attempt"] != attempt:
            return False
        if group["reason"] == "unneeded_after_selection" and group["valid"] is False:
            if plan["group_index"] in selected:
                return False
        elif (group["valid"] is True and group["reason"] is None) or (
            group["valid"] is False and group["reason"] == "r19_invalid_group"
        ):
            completed += 8
        else:
            return False
    if completed != finished["completed_samples"] or not receipt.get("samples"):
        return False
    from harness_rl.r19_rollout import load_groups

    groups = load_groups(receipt["samples"], store)
    plan = receipt["plan"]
    return (
        len(groups) == 1
        and len(groups[0]) == 8
        and {s.index for s in groups[0]}
        == set(range(plan["group_index"] * 8, plan["group_index"] * 8 + 8))
        and all(
            s.group_index == plan["group_index"]
            and s.metadata.get("r19_difficulty") == plan
            and s.metadata.get("r19_attempt") == attempt
            for s in groups[0]
        )
    )


def _finished_rejection(store: Journal, session: str, before_update: int) -> bool:
    """Uncertain transport stays in the ledger. A fully returned rejected group cannot be replayed."""
    import re

    match = re.fullmatch(r"train_r19_(C[1-6])_(\d+)_(\d+)_(\d+)_([0-9a-f]{32})", session)
    if not match:
        return False
    stage, wave, update, index, attempt = match.groups()
    group = int(index) // 8
    prefix = f"updates/{update}"
    done = f"{prefix}/attempts/{attempt}-done.json"
    record_path = f"{prefix}/groups/{group}.json"
    if int(update) > before_update or not store.exists(done) or not store.exists(record_path):
        return False
    receipt = store.read(record_path)
    if (
        receipt["valid"] is not False
        or receipt["reason"] != "r19_invalid_group"
        or receipt["attempt"] != attempt
    ):
        return False
    plans = attempt_plans(store, prefix, attempt)
    finished = store.read(done)
    plan = receipt["plan"]
    return (
        (
            finished["completed_samples"] == len(plans) * 8
            or _closed_rejected_group(
                store, prefix, attempt, plans, receipt, finished, before_update
            )
        )
        and plan in plans
        and plan["group_index"] == group
        and plan["stage"] == stage
        and plan["wave"] == int(wave)
        and plan["update"] == int(update)
        and store.exists(f"{prefix}/inputs/{group}.json")
        and not (
            store.exists(f"{prefix}/batch.json")
            and group in store.read(f"{prefix}/batch.json")["groups"]
        )
    )


@lru_cache(maxsize=1)
def _ledger_successes(pid: int, root: Path) -> dict[str, tuple[int, ...]]:
    """One process-local cache for the active stage ledger. Never persisted."""
    return {}


def _ledger_stamp(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@lru_cache(maxsize=1)
def _checked_history(pid: int, root: Path, device: int, inode: int) -> dict[str, bool]:
    """Only this process can trust its full scan; a recreated index starts over."""
    return {"sealed": False}


class _RequestCheck:
    def __init__(self, store: Journal | None, before_update: int) -> None:
        self.store, self.before_update = store, before_update
        self.surplus: set[str] | None = None
        self.legacy: set[str] = set()

    def settled(self, record: dict[str, Any], stem: str) -> bool:
        from harness_rl.reward.r19_online import fingerprint

        attempts = record.get("attempts", [])
        if not attempts or attempts[-1].get("status") not in (
            "inflight",
            "unknown",
            "unknown_transport",
        ):
            return True
        if self.surplus is None:
            self.surplus = (
                _sealed_surplus_sessions(self.store, self.before_update) if self.store else set()
            )
            self.legacy = {fingerprint(session + ":veto74-v1:0") for session in self.surplus}
        identity = record.get("identity")
        if identity is None and stem in self.legacy:
            return False
        if (
            isinstance(identity, str)
            and fingerprint(identity) == stem
            and (
                identity.partition(":")[0] in self.surplus
                or (
                    self.store is not None
                    and attempts[-1]["status"] == "unknown_transport"
                    and _finished_rejection(
                        self.store, identity.partition(":")[0], self.before_update
                    )
                )
            )
        ):
            return False
        raise RuntimeError("unresolved judge request; reconcile restricted ledger before recovery")

    def file(self, path: Path) -> bool:
        if path.is_symlink():
            raise ValueError("R19 ledger symlink refused")
        with path.open(encoding="utf-8") as stream:
            return self.settled(json.load(stream), path.stem)


def _legacy_request_check(root: Path, check: _RequestCheck) -> tuple[int, int]:
    successes = _ledger_successes(os.getpid(), root)
    reused = read = 0
    for path in root.glob("*.json"):
        cached = successes.get(path.name)
        if cached is not None and cached == _ledger_stamp(path.stat()):
            reused += 1
            continue
        with path.open(encoding="utf-8") as stream:
            stamp = _ledger_stamp(os.fstat(stream.fileno()))
            record = json.load(stream)
        read += 1
        attempts = record.get("attempts", [])
        if attempts and attempts[-1].get("status") == "success":
            if cached is not None or len(successes) < 1_000_000:
                successes[path.name] = stamp
        else:
            successes.pop(path.name, None)
            check.settled(record, path.stem)
    return read, reused


def require_settled_requests(store: Journal | None = None, before_update: int = 0) -> None:
    from harness_rl.r19_ledger import check_pending, index_directory, pending_write

    started = time.monotonic()
    root = Path(os.environ["HARNESS_R19_LEDGER"]).resolve()
    check = _RequestCheck(store, before_update)
    directory = index_directory(root)
    read = reused = 0
    mode = "legacy"
    if directory is None:
        read, reused = _legacy_request_check(root, check)
    else:
        info = directory.stat()
        state = _checked_history(os.getpid(), root, info.st_dev, info.st_ino)
        mode = "incremental" if state["sealed"] else "full"
        if not state["sealed"]:
            _ledger_successes.cache_clear()
            for path in root.glob("*.json"):
                if not check.file(path):
                    # Exempt unknowns still require their evidence at EVERY fence.
                    with pending_write(root, path.name):
                        pass
                read += 1
        read += check_pending(root, check.file)
        state["sealed"] = True
    logging.getLogger(__name__).info(
        "R19 ledger check update=%d read=%d reused=%d seconds=%.3f mode=%s",
        before_update,
        read,
        reused,
        time.monotonic() - started,
        mode,
    )


def inspect_update(store: Journal, update: int) -> dict[str, Any]:
    """Compact audit without deserializing tensors or exposing patient content."""
    if type(update) is not int or update < 0:
        raise ValueError("invalid update")
    from harness_rl.r19_curriculum import LEVELS

    counts = {
        level: {"planned": 0, "valid": 0, "rejected": 0, "pending": 0, "selected": 0}
        for level in LEVELS
    }
    batch_path = f"updates/{update}/batch.json"
    selected = set(store.read(batch_path)["groups"]) if store.exists(batch_path) else set()
    rows = []
    for path in sorted((store.root / f"updates/{update}/waves").glob("*.json")):
        for plan in store.read(str(path.relative_to(store.root))):
            group = plan["group_index"]
            result_path = f"updates/{update}/groups/{group}.json"
            result = store.read(result_path) if store.exists(result_path) else None
            status = "pending" if result is None else "valid" if result["valid"] else "rejected"
            bucket = counts[plan["difficulty"]]
            bucket["planned"] += 1
            bucket[status] += 1
            bucket["selected"] += int(group in selected)
            rows.append(
                {
                    **plan,
                    "status": status,
                    "selected": group in selected,
                    "reason": result.get("reason") if result else None,
                }
            )
    return {
        "update": update,
        "counts": counts,
        "groups": rows,
        "batch_frozen": store.exists(batch_path),
        "checkpoint_complete": store.exists(f"checkpoints/{update}.json"),
    }


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Inspect frozen R19 groups; no model/service calls"
    )
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True, help="zero-based native rollout ID")
    args = parser.parse_args()
    if not args.journal.is_dir():
        parser.error("journal does not exist")
    print(
        json.dumps(inspect_update(Journal(args.journal), args.update), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
