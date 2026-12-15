"""Contracts for a C7 provider that finishes already admitted surplus groups.

Only an explicitly selected, immutable provider calls these helpers. They do
not modify the shared Relax installation or enable a runtime monkey patch.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from harness_rl.c7_manifest import file_sha256
from harness_rl.c7_runtime import _locked
from harness_rl.util.atomic_io import atomic_write_json

SAMPLING_CONTRACT = "c7-drain30-v1"


def pending_drain_work(
    runtime: Mapping[str, Any], reward: Mapping[str, Any], transfer: Mapping[str, Any]
) -> bool:
    """Require complete accounting; absence of active HTTP alone is insufficient."""
    required = (
        (runtime, ("resident_groups", "runtime_slots")),
        (
            reward,
            (
                "waiting_groups",
                "completed_groups",
                "inflight_sample_rewards",
                "inflight_group_rewards",
                "ready_groups",
            ),
        ),
        (transfer, ("ready_groups", "transfer_buffer_groups", "transfer_tasks")),
    )
    pending = False
    for snapshot, keys in required:
        for key in keys:
            value = snapshot.get(key)
            if type(value) is not int or value < 0:
                raise ValueError("C7 drain requires nonnegative integer accounting: " + key)
            pending |= value > 0
    return pending


def validate_drain_configuration(args: Any) -> None:
    """Fail before admitting work if the pinned synchronization contract differs."""
    if not getattr(args, "agentic_drain_admitted", False):
        return
    expected = {
        "use_agentic_rollout": True,
        "fully_async": False,
        "partial_rollout": False,
        "colocate": True,
        "offload_train": True,
        "offload_rollout": True,
        "dynamic_sampling_filter_path": "harness_rl.reward.r16_filter.filter_group",
        "custom_rollout_log_function_path": "harness_rl.c7_drain.log_rollout",
        "rollout_batch_size": 24,
        "over_sampling_batch_size": 30,
        "n_samples_per_prompt": 8,
        "global_batch_size": 192,
    }
    for name, value in expected.items():
        actual = getattr(args, name, None)
        if type(actual) is not type(value) or actual != value:
            raise ValueError("C7 drain configuration mismatch: " + name)
    timeout = getattr(args, "agentic_drain_timeout", None)
    if type(timeout) is not int or not 1 <= timeout <= 600:
        raise ValueError("C7 drain requires a bounded completion deadline")


def _root_and_identity() -> tuple[Path, str]:
    root = Path(os.environ["HARNESS_C7_WINDOW_ROOT"]).parent
    path = root / "manifest.json"
    if json.loads(path.read_text()).get("sampling_contract") != SAMPLING_CONTRACT:
        raise ValueError("C7 drain requires a newly prepared sampling manifest")
    return root, file_sha256(path)


def _valid(sample: Any) -> bool:
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    return (
        meta.get("episode_valid") == 1
        and meta.get("r16_valid") == 1
        and type(sample.reward) in (int, float)
        and math.isfinite(sample.reward)
    )


def _business_identity(
    root: Path, samples: Sequence[Any], group: int, update: int
) -> dict[str, Any]:
    fields = (
        "case_id",
        "c7_group_id",
        "c7_bundle_sha256",
        "c7_applicability_sha256",
        "c7_window_id",
        "c7_window_start",
    )
    identities = [dict((k, s.metadata.get(k)) for k in fields) for s in samples]
    identity = identities[0]
    if any(row != identity for row in identities) or any(v is None for v in identity.values()):
        raise ValueError("C7 candidate business identity differs between members")
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        not isinstance(identity["case_id"], str)
        or not identity["case_id"]
        or identity["c7_group_id"] != str(group)
        or identity["c7_window_id"] != "w0"
        or type(identity["c7_window_start"]) is not int
        or identity["c7_window_start"] != 0
        or identity["c7_bundle_sha256"] != manifest["bundle_sha256"]
    ):
        raise ValueError("C7 candidate identity is outside its frozen window")
    binding = dict(
        group_id=str(group),
        update=update,
        window_id="w0",
        bundle_sha256=identity["c7_bundle_sha256"],
        applicability_sha256=identity["c7_applicability_sha256"],
        policy_identity="expected-weight-version:" + str(update + 1),
    )
    with _locked(root / "windows", "w0") as path:
        expected = json.loads(path.read_text())["groups"].get(
            hashlib.sha256(str(group).encode()).hexdigest()
        )
    if binding != expected:
        raise ValueError("C7 candidate differs from admitted group binding")
    return identity


def _digest(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def record_group(args: Any, samples: Sequence[Any], *, keep: bool) -> None:
    """Retain every completed candidate before the dynamic filter releases it."""
    validate_drain_configuration(args)
    root, identity = _root_and_identity()
    if len(samples) != 8 or any(not isinstance(s.metadata, dict) for s in samples):
        raise ValueError("C7 drain group must contain eight identified samples")
    groups = {s.group_index for s in samples}
    updates = {s.metadata.get("c7_update") for s in samples}
    indices = {s.index for s in samples}
    if (
        len(groups) != 1
        or len(updates) != 1
        or type(next(iter(groups))) is not int
        or type(next(iter(updates))) is not int
        or len(indices) != 8
        or any(type(i) is not int or i < 0 for i in indices)
    ):
        raise ValueError("C7 drain candidate identity is incomplete or duplicated")
    group, update = next(iter(groups)), next(iter(updates))
    if group < 0 or not 0 <= update < 25:
        raise ValueError("C7 drain candidate is outside the window")
    valid = [_valid(s) for s in samples]
    business_identity = _business_identity(root, samples, group, update)
    if keep is not all(valid):
        raise ValueError("C7 drain filter must accept exactly complete valid groups")
    if keep:
        from harness_rl.reward.c7 import validate_policy_group

        validate_policy_group(samples)
    rows = [
        dict(
            index=s.index,
            valid=ok,
            actual_weight_versions=[str(v) for v in (s.weight_versions or [])],
        )
        for s, ok in zip(samples, valid)
    ]
    for row in rows:
        versions = set(row["actual_weight_versions"])
        if (versions and versions != {str(update + 1)}) or (row["valid"] and not versions):
            raise ValueError("C7 candidate contains stale or missing actual policy versions")
    report = dict(
        contract=SAMPLING_CONTRACT,
        manifest_sha256=identity,
        update=update,
        group=group,
        kept=keep,
        attempted=8,
        valid=sum(valid),
        samples=rows,
        business_identity=business_identity,
    )
    key = hashlib.sha256(str(group).encode()).hexdigest()
    with _locked(root / "train-group-journal" / str(update), key) as path:
        if path.exists():
            raise ValueError("C7 drain group was already recorded; reconcile replay")
        atomic_write_json(path, report)
        # Independent write-once receipt detects later accidental journal edits.
        # This is integrity evidence within the trusted run, not an adversarial signature.
        with _locked(root / "train-group-receipts" / str(update), key) as receipt:
            if receipt.exists():
                raise ValueError("C7 outcome receipt already exists; reconcile replay")
            atomic_write_json(receipt, {"sha256": _digest(report), "manifest_sha256": identity})


def _admitted_groups(root: Path, update: int) -> dict[int, set[int]]:
    groups: dict[int, set[int]] = defaultdict(set)
    identities = set()
    for path in (root / "admissions").glob("*.json"):
        row = json.loads(path.read_text())
        session = row.get("session_id", "")
        if session.startswith("eval_session_"):
            continue
        match = re.fullmatch(r"agentic_session_(\d+)_(\d+)_(\d+)", session)
        if not match or type(row.get("completed_updates")) is not int:
            raise ValueError("unknown C7 admission identity")
        if row["completed_updates"] != update:
            continue
        group, slot = int(match[2]), int(match[3])
        if session in identities or slot in groups[group] or not 0 <= slot < 8:
            raise ValueError("duplicate or malformed C7 admission")
        identities.add(session)
        groups[group].add(slot)
    if not groups or any(slots != set(range(8)) for slots in groups.values()):
        raise ValueError("C7 drain requires complete admitted groups")
    return dict(groups)


def _training_report(
    root: Path, identity: str, update: int, samples: Sequence[Any]
) -> dict[str, Any]:
    admitted = _admitted_groups(root, update)
    outcomes: dict[int, dict[str, Any]] = {}
    seen_indices: set[int] = set()
    for path in (root / "train-group-journal" / str(update)).glob("*.json"):
        row = json.loads(path.read_text())
        receipt = root / "train-group-receipts" / str(update) / path.name
        if not receipt.is_file() or json.loads(receipt.read_text()) != {
            "sha256": _digest(row),
            "manifest_sha256": identity,
        }:
            raise ValueError("C7 outcome journal differs from its immutable receipt")
        group = row.get("group")
        indices = {s["index"] for s in row["samples"]}
        if (
            row.get("contract") != SAMPLING_CONTRACT
            or row.get("manifest_sha256") != identity
            or row.get("update") != update
            or group not in admitted
            or group in outcomes
            or row.get("attempted") != 8
            or len(row["samples"]) != 8
            or len(indices) != 8
            or seen_indices.intersection(indices)
            or row.get("valid") != sum(s["valid"] is True for s in row["samples"])
            or row.get("kept") != (row["valid"] == 8)
        ):
            raise ValueError("C7 drain outcome journal changed or has unknown identity")
        for sample in row["samples"]:
            versions = set(sample["actual_weight_versions"])
            if (versions and versions != {str(update + 1)}) or (sample["valid"] and not versions):
                raise ValueError("C7 tail outcome contains stale or missing actual versions")
        seen_indices.update(indices)
        outcomes[group] = row
    selected: dict[int, list[Any]] = defaultdict(list)
    for sample in samples:
        selected[sample.group_index].append(sample)
    expected_version = str(update + 1)
    selected_valid = len(samples) == 192 and len(selected) == 24
    for group, values in selected.items():
        outcome = outcomes.get(group, {})
        recorded = {s["index"] for s in outcome.get("samples", [])}
        if len(values) == 8 and outcome:
            selected_valid &= (
                _business_identity(root, values, group, update) == outcome["business_identity"]
            )
        selected_valid &= bool(
            len(values) == 8
            and len({s.index for s in values}) == 8
            and {s.index for s in values} == recorded
            and outcome.get("kept") is True
            and all(
                _valid(s)
                and s.metadata.get("c7_update") == update
                and {str(v) for v in (s.weight_versions or [])} == {expected_version}
                for s in values
            )
        )
    attempted = len(admitted) * 8
    valid = sum(row["valid"] for row in outcomes.values())
    missing = (len(admitted) - len(outcomes)) * 8
    return dict(
        contract=SAMPLING_CONTRACT,
        manifest_sha256=identity,
        rollout_id=update,
        attempted=attempted,
        observed=len(outcomes) * 8,
        valid=valid,
        invalid=len(outcomes) * 8 - valid,
        missing=missing,
        selected_samples=len(samples),
        selected_groups=sorted(selected),
        valid_unselected_samples=max(0, valid - len(samples)) if selected_valid else None,
        actual_weight_version=expected_version if selected_valid else None,
        passed=bool(not missing and valid * 100 > attempted * 95 and selected_valid),
        optimizer_update_verified=False,
    )


def log_rollout(
    rollout_id: int, args: Any, samples: Sequence[Any], extra_metrics: Any, rollout_time: float
) -> bool:
    """Gate before offload/training; never exclude cancelled or missing tail groups."""
    from harness_rl.util.judge_health import publish_stop

    validate_drain_configuration(args)
    root, identity = _root_and_identity()
    try:
        if type(rollout_id) is not int or not 0 <= rollout_id < 25:
            raise ValueError("invalid C7 drain rollout")
        with _locked(root / "train-gate-control", "phase"):
            paths = sorted(root.glob("train-gate-*.json"))
            if len(paths) != rollout_id:
                raise ValueError("C7 drain training phases must be contiguous and never replayed")
            for i, path in enumerate(paths):
                prior = json.loads(path.read_text())
                if (
                    path.name != f"train-gate-{i:04d}.json"
                    or prior.get("manifest_sha256") != identity
                    or prior.get("passed") is not True
                ):
                    raise ValueError("C7 drain prior phase failed or changed")
            report = _training_report(root, identity, rollout_id, samples)
            report["rollout_seconds"] = rollout_time
            atomic_write_json(root / f"train-gate-{rollout_id:04d}.json", report)
        if not report["passed"]:
            raise ValueError("C7 drain complete-attempted training gate failed")
    except (ValueError, KeyError, TypeError, AttributeError, OSError, TimeoutError):
        publish_stop("c7_drain_gate", directory=root / "judge_control")
        raise
    from harness_rl.reward.v6_tracking import log_rollout as log_metrics

    return log_metrics(rollout_id, args, samples, extra_metrics, rollout_time)
