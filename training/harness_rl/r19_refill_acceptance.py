"""Two bounded new-sampling updates separated by full native checkpoint restore."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import verify_checkpoint
from harness_rl.r19_refill_handoff import validate_config
from harness_rl.r19_train import ROOT, check_deployment, load_config, stage_environment
from harness_rl.util.atomic_io import atomic_write_json


def phase_environment(config_path: Path, phase: int) -> dict[str, str]:
    """Derive and bound all launch parameters from the locked child recipe."""
    if type(phase) is not int or phase not in (1, 2):
        raise ValueError("refill acceptance has exactly two phases")
    config = load_config(config_path)
    update = validate_config(config, acceptance=True)
    root = Path(config["deployment"]["output_root"])
    env = stage_environment(
        config, "C5", load=str(root / "C5/checkpoints"), resume_update=update + phase - 1
    )
    env.update(
        HARNESS_R19_CONFIG=str(config_path.resolve()),
        NUM_ROLLOUT=str(update + phase + 1),
        SAVE_INTERVAL="1",
        EVAL_INTERVAL="1",
        R19_REFILL_ACCEPTANCE_PHASE=str(phase),
    )
    return env


def check_shell(config_path: Path, phase: int) -> None:
    """Reject drift before native Ray or GPU launch."""
    expected = phase_environment(config_path, phase)
    for key, value in expected.items():
        if os.environ.get(key) != value:
            raise ValueError("refill acceptance environment drift: " + key)
    check_deployment(load_config(config_path), expected)


def run(config_path: Path) -> dict[str, Any]:
    """Run each native phase to completion; leave release approval to evidence review."""
    config = load_config(config_path)
    update = validate_config(config, acceptance=True)
    root = Path(config["deployment"]["output_root"])
    deadline = time.monotonic() + 14400
    for phase in (1, 2):
        env = {**os.environ, **phase_environment(config_path, phase)}
        env["HARNESS_PATIENT_ENDPOINTS"] = os.environ["PATIENT_ENDPOINTS"]
        with (root / f"phase-{phase}.log").open("x") as log:
            subprocess.run(
                ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(1, deadline - time.monotonic()),
                check=True,
            )
        receipt = verify_checkpoint(
            Journal(root / "C5/restricted-curriculum"), root / "C5/checkpoints", update + phase
        )
        atomic_write_json(
            root / f"phase-{phase}-completed.json",
            {"phase": phase, "native_iteration": update + phase, "files": len(receipt["files"])},
        )
    result = {"updates": 2, "formal_training": False, "status": "pending_runtime_review"}
    atomic_write_json(root / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "check-shell"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--phase", type=int)
    args = parser.parse_args()
    if args.action == "run":
        print(json.dumps(run(args.config)))
    else:
        check_shell(args.config, args.phase)
