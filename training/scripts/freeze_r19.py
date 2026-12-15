"""Freeze an offline candidate only; this never grants service or training authorization."""

from __future__ import annotations

import argparse
import hashlib
import json

from harness_rl.reward.r19_assets import ROOT, load_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if not args.version.startswith("v7.") or "/" in args.version:
        raise ValueError("explicit v7 candidate version required")
    candidate = load_candidate()
    files = sorted(ROOT.parent.parent.glob("harness_rl/reward/r19*.py"))
    files += [
        ROOT.parent.parent / "scripts" / name
        for name in ["build_r19_candidate.py", "preflight_r19.py", "freeze_r19.py"]
    ]
    lock = {
        "version": args.version,
        "status": "frozen_offline_candidate",
        "candidate_hash": candidate["sha256"],
        "length_policy": "load_only",
        "training_authorized": False,
        "external_calibration_authorized": False,
        "implementation_hashes": {
            str(p.relative_to(ROOT.parent.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        "decisions": "2026-11-03 user: corrected modalities; crisis monitor only; Q readability retained, D diagnostic, no O q^2; external calibration separately approved",
    }
    with (ROOT / "candidate_lock.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
