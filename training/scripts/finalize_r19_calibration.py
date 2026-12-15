"""Generate a versioned provisional profile from completed calibration evidence."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from harness_rl.reward.r19_assets import load_candidate
from harness_rl.reward.r19_dispatch import PROTOCOL, MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--batch-items", type=int, choices=[4, 6, 8, 12], required=True)
    parser.add_argument("--selection", choices=["calibration", "user"], default="calibration")
    parser.add_argument("--grouping", choices=["role-v1", "source-role-v1"], default="role-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    statistics = json.loads(args.statistics.read_text())
    if statistics["completed_tasks"] != statistics["planned_tasks"]:
        raise ValueError("calibration matrix incomplete")
    twelve = statistics.get("version") == "r19-twelve-statistics/1"
    if twelve:
        if (
            args.batch_items != 12
            or args.grouping != "source-role-v1"
            or statistics.get("batch_items") != 12
            or statistics.get("grouping") != args.grouping
            or statistics.get("candidate_hash") != load_candidate()["sha256"]
            or statistics["planned_tasks"] != 360
            or len(statistics.get("repeats", [])) != 3
            or any(r.get("completed_batches") != 120 for r in statistics["repeats"])
            or len(statistics.get("actual_models", {})) != 1
        ):
            raise ValueError("12-item calibration evidence identity/matrix mismatch")
    elif args.selection == "calibration" and (args.batch_items == 12 or args.grouping != "role-v1"):
        raise ValueError("requested grouping/batch size has no service calibration evidence")
    root = Path(__file__).resolve().parents[1]
    files = [
        "harness_rl/reward/r19_dispatch.py",
        "harness_rl/reward/r19_transport.py",
        "scripts/plan_r19_judge.py",
        "rubrics/v6/capabilities.json",
    ]
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    if twelve and statistics.get("implementation_hashes") != hashes:
        raise ValueError("calibration evidence implementation drift")
    profile = {
        "version": "r19-batch-calibration/1",
        "status": "user_selected_pending_service_calibration"
        if args.selection == "user" and not twelve
        else "provisional_single_case_calibration",
        "selection": args.selection,
        "grouping": args.grouping,
        "protocol": PROTOCOL,
        "candidate_hash": load_candidate()["sha256"],
        "batch_items": args.batch_items,
        "simple_batch_items": args.batch_items,
        "complex_batch_items": args.batch_items,
        "simple_coverage": "not independently calibrated; all v7 candidate items are complex",
        "model": MODEL,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "workers": 16,
        "rpm": 4341,
        "tpm": 32391000,
        "max_retries": 1,
        "budget": {"context": 262144, "output": 65536, "request_bytes": 480000, "reserve": 1024},
        "training_authorized": False,
        "calibration_scope": statistics["scope"]
        if args.selection == "calibration" or twelve
        else "Prior 4/6/8 role-only evidence is baseline only; selected source-role 12-item policy is not service calibrated",
        "statistics_sha256": hashlib.sha256(args.statistics.read_bytes()).hexdigest(),
        "implementation_hashes": hashes,
        "limitations": [
            "not end-to-end training acceptance",
            "other cases/modalities/history/safety accuracy not calibrated",
            "reference IDs certify provenance, not semantic evidence support",
            "failures remain invalid; never substitute zero or silently drop rubric items",
        ],
    }
    if twelve:
        profile["prompt_revision"] = statistics.get("prompt_revision", "reference-v2-baseline")
        profile["response_model"] = next(iter(statistics["actual_models"]))
        profile["simple_coverage"] = (
            "22 inherited simple items observed; no separate quote-free variant"
        )
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(profile, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"profile": str(args.output), "batch_items": args.batch_items}))


if __name__ == "__main__":
    main()
