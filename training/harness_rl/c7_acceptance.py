"""Synchronous evaluation gate through Relax's supported evaluation logging hook."""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

from harness_rl.c7_manifest import file_sha256
from harness_rl.c7_runtime import _locked
from harness_rl.util.atomic_io import atomic_write_json


EVALUATION_GATE_CONTRACT = "c7-engineering-eval-phases-v2-sample-gt95"
PERFORMANCE_EVALUATION_CONTRACT = "c7-performance-baseline-final-v1-sample-gt95"


def engineering_evaluation_schedule(updates: int) -> list[dict[str, Any]]:
    """Freeze the pinned engine's baseline and post-update evaluation sequence."""
    if type(updates) is not int or not 1 <= updates <= 2:
        raise ValueError("engineering evaluation supports only one or two updates")
    return [
        dict(
            phase="baseline" if i == 0 else f"post-update-{i}",
            rollout_id=max(0, i - 1),
            expected_completed_updates=i,
            expected_weight_version=str(i + 1),
        )
        for i in range(updates + 1)
    ]


def evaluation_report(
    samples: Sequence[Any], case_ids: set[str], *, expected_weight_version: str | None
) -> dict[str, Any]:
    """Use the frozen case set times eight, including missing and invalid outcomes."""
    if not case_ids:
        raise ValueError("C7 evaluation requires a nonempty frozen case set")
    if expected_weight_version is not None and (
        not isinstance(expected_weight_version, str)
        or not expected_weight_version.isdecimal()
        or int(expected_weight_version) < 1
    ):
        raise ValueError("expected evaluation policy version must be positive")
    groups: dict[str, list[tuple[Any, bool]]] = defaultdict(list)
    valid = 0
    malformed = False
    all_versions = set()
    sample_indices = set()
    for sample in samples:
        index = getattr(sample, "index", None)
        if type(index) is not int or not 0 <= index < len(case_ids) * 8:
            malformed = True
        elif index in sample_indices:
            malformed = True
        else:
            sample_indices.add(index)
        meta = sample.metadata if isinstance(sample.metadata, dict) else {}
        case = meta.get("case_id")
        group = meta.get("c7_group_id")
        versions = getattr(sample, "weight_versions", None)
        valid_sample = (
            meta.get("episode_valid") == 1
            and meta.get("r16_valid") == 1
            and type(sample.reward) in (int, float)
            and math.isfinite(sample.reward)
        )
        valid += bool(valid_sample)
        if case not in case_ids or not isinstance(group, str) or not group or not versions:
            malformed = True
            continue
        all_versions.update(str(v) for v in versions)
        groups[case].append((group, valid_sample))
    complete = sum(
        len(rows) == 8 and len({group for group, _ in rows}) == 1 and all(ok for _, ok in rows)
        for rows in groups.values()
    )
    expected = len(case_ids) * 8
    group_ids = {group for rows in groups.values() for group, _ in rows}
    malformed = malformed or any(
        len(rows) > 8 or len({group for group, _ in rows}) != 1 for rows in groups.values()
    )
    passed = (
        not malformed
        and len(samples) <= expected
        and all_versions == {expected_weight_version}
        and len(group_ids) == len(case_ids)
        and valid * 100 > expected * 95
    )
    return dict(
        attempted=expected,
        observed=len(samples),
        valid=valid,
        missing=max(0, expected - len(samples)),
        expected_groups=len(case_ids),
        complete_valid_groups=complete,
        sample_valid_rate=valid / expected,
        complete_valid_group_rate=complete / len(case_ids),
        acceptance_rule="valid / attempted > 0.95; group validity reported separately",
        actual_weight_versions=sorted(all_versions),
        expected_weight_version=expected_weight_version,
        malformed=malformed,
        passed=passed,
    )


def _prior_phase_count(
    root: Path,
    schedule: list[dict[str, Any]],
    manifest_hash: str,
    input_hash: str,
    contract: str = EVALUATION_GATE_CONTRACT,
) -> int:
    paths = sorted(root.glob("eval-gate-*.json"))
    for index, path in enumerate(paths):
        if path.name != f"eval-gate-phase-{index:04d}.json" or index >= len(schedule):
            raise ValueError("C7 evaluation gate history is not a contiguous known schedule")
        report = json.loads(path.read_text())
        expected = schedule[index]
        if (
            report.get("phase_index") != index
            or report.get("gate_contract") != contract
            or report.get("manifest_sha256") != manifest_hash
            or report.get("evaluation_input_sha256") != input_hash
            or report.get("expected_phase") != expected
            or report.get("rollout_id") != expected["rollout_id"]
            or report.get("actual_weight_versions") != [expected["expected_weight_version"]]
            or report.get("passed") is not True
        ):
            raise ValueError("C7 evaluation gate history failed or changed; reconcile before retry")
    return len(paths)


def _log_phase(root: Path, rollout_id: int, args: Any, data: dict[str, Any]) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    schedule = engineering_evaluation_schedule(manifest["updates"])
    contract = EVALUATION_GATE_CONTRACT
    interval = 1
    if manifest.get("sampling_contract") == "c7-drain30-v1":
        schedule = [schedule[0], schedule[-1]]
        contract = PERFORMANCE_EVALUATION_CONTRACT
        interval = manifest["updates"]
        epoch = getattr(args, "num_rollout_per_epoch", None)
        if type(epoch) is not int or epoch < manifest["updates"]:
            raise ValueError(
                "C7 performance evaluation requires a verified epoch without intermediate boundary"
            )
    if (
        manifest.get("purpose") != "engineering"
        or manifest.get("evaluation_gate_contract") != contract
        or manifest.get("evaluation_schedule") != schedule
        or args.eval_interval != interval
        or args.skip_eval_before_train
        or args.num_rollout != manifest["updates"]
        or getattr(args, "num_critic_only_steps", 0) != 0
        or getattr(args, "start_rollout_id", 0) != 0
    ):
        raise ValueError("C7 evaluation gate requires the frozen engineering schedule")
    inputs = Path(manifest["inputs"]["evaluation"])
    input_hash = file_sha256(inputs)
    if input_hash != manifest["files"][str(inputs)]:
        raise ValueError("C7 evaluation input identity changed")
    rows = [json.loads(line) for line in inputs.read_text().splitlines() if line.strip()]
    cases = {row["metadata"]["case_id"] for row in rows}
    if args.n_samples_per_eval_prompt != 8 or len(cases) != len(rows) or len(data) != 1:
        raise ValueError("C7 evaluation requires frozen distinct cases and eight samples each")
    samples = next(iter(data.values())).get("samples") or []
    manifest_hash = file_sha256(manifest_path)
    # The same rollout id can represent two phases. Serialize acceptance by
    # namespace creation on PFS; a crashed holder is never silently replaced.
    with _locked(root / "eval-gate-control", "phase"):
        phase_index = _prior_phase_count(root, schedule, manifest_hash, input_hash, contract)
        expected = schedule[phase_index] if phase_index < len(schedule) else None
        report = evaluation_report(
            samples,
            cases,
            expected_weight_version=expected["expected_weight_version"] if expected else None,
        )
        report.update(
            rollout_id=rollout_id,
            phase_index=phase_index,
            expected_phase=expected,
            gate_contract=contract,
            manifest_sha256=manifest_hash,
            evaluation_input_sha256=input_hash,
            attempt_identity="manifest + evaluation phase + Sample.index",
        )
        report["passed"] = bool(
            report["passed"]
            and expected
            and type(rollout_id) is int
            and rollout_id == expected["rollout_id"]
        )
        path = root / f"eval-gate-phase-{phase_index:04d}.json"
        if path.exists():
            raise ValueError("C7 evaluation phase already recorded; refusing overwrite")
        atomic_write_json(path, report)
    return report


def log_evaluation(rollout_id: int, args: Any, data: dict[str, Any], extra_metrics: Any) -> bool:
    """Persist the complete phase before returning to training, or stop on failure."""
    from harness_rl.util.judge_health import publish_stop

    root = Path(os.environ["HARNESS_C7_WINDOW_ROOT"]).parent
    try:
        report = _log_phase(root, rollout_id, args, data)
        if not report["passed"]:
            raise ValueError(
                "C7 evaluation gate failed; missing and invalid outcomes remain counted"
            )
    except (ValueError, KeyError, TypeError, AttributeError, OSError, TimeoutError):
        publish_stop("c7_evaluation_gate", directory=root / "judge_control")
        raise
    return False
