"""Explicit two-update acceptance of the current formal recipe; never unlock training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from harness_rl.r19_train import ROOT, check_deployment, load_config, stage_environment
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import verify_checkpoint
from harness_rl.util.atomic_io import atomic_write_json


def acceptance_config(stage: str = "C1") -> dict[str, Any]:
    """Keep the formal recipe locked and isolate all engineering output."""
    config = load_config()
    if config["launch_allowed"] or config["acceptance_receipt"] is not None:
        raise ValueError("acceptance requires the locked formal candidate")
    from harness_rl.reward.r19_runtime import implementation_hash

    if stage == "C5":
        from harness_rl.r19_c5_restore import recipe

        return recipe(True)
    if stage == "C4":
        from harness_rl.r19_handoff125 import acceptance_destination

        config["deployment"]["output_root"] = str(acceptance_destination())
        return config
    if stage != "C1":
        raise ValueError("unsupported acceptance stage")
    config["deployment"]["output_root"] += "_acceptance_" + implementation_hash()[:12]
    return config


def phase_environment(phase: int, stage: str = "C1") -> dict[str, str]:
    """Bound both phases to C1 and restore all state before update two."""
    if phase not in (1, 2):
        raise ValueError("acceptance has exactly two phases")
    config = acceptance_config(stage)
    output = Path(config["deployment"]["output_root"])
    recipe = output / "recipe.json"
    if json.loads(recipe.read_text()) != config:
        raise ValueError("acceptance recipe drift")
    offset = 125 if stage in ("C4", "C5") else 0
    load = str(output / stage / "checkpoints") if phase == 2 else None
    resume = offset if phase == 2 else None
    if stage == "C4" and phase == 1:
        from harness_rl.r19_handoff125 import PARENT

        load, resume = str(PARENT / "checkpoints"), 124
    if stage == "C5" and phase == 1:
        load, resume = str(output / stage / "checkpoints"), 124
    env = stage_environment(config, stage, load=load, resume_update=resume)
    env.update(
        HARNESS_R19_CONFIG=str(recipe),
        NUM_ROLLOUT=str(offset + phase),
        SAVE_INTERVAL="1",
        EVAL_INTERVAL="1",
        R19_ACCEPTANCE_PHASE=str(phase),
    )
    return env


def check_shell(phase: int, stage: str = "C1") -> None:
    """Reject any expansion or drift before the shared shell starts Ray work."""
    config = acceptance_config(stage)
    expected = phase_environment(phase, stage)
    for key, value in expected.items():
        if os.environ.get(key) != value:
            raise ValueError("acceptance environment drift: " + key)
    check_deployment(config, expected)


def run(stage_name: str = "C1") -> None:
    """Run two bounded native phases and leave evidence for explicit review."""
    output = Path(acceptance_config(stage_name)["deployment"]["output_root"])
    deadline = time.monotonic() + 14400
    for phase in (1, 2):
        env = {**os.environ, **phase_environment(phase, stage_name)}
        env["HARNESS_PATIENT_ENDPOINTS"] = os.environ["PATIENT_ENDPOINTS"]
        with (output / f"phase-{phase}.log").open("x") as log:
            subprocess.run(
                ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(1, deadline - time.monotonic()),
                check=True,
            )
        stage = output / stage_name
        update = (125 if stage_name in ("C4", "C5") else 0) + phase - 1
        verify_checkpoint(Journal(stage / "restricted-curriculum"), stage / "checkpoints", update)
        atomic_write_json(
            output / f"phase-{phase}-completed.json",
            {"updates": phase, "completed_step": update + 1},
        )
    atomic_write_json(
        output / "result.json",
        {"updates": 2, "status": "pending_runtime_and_restore_review", "formal_training": False},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "check-shell"))
    parser.add_argument("--stage", choices=("C1", "C4", "C5"), default="C1")
    parser.add_argument("--phase", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.action == "check-shell":
        if args.phase is None:
            parser.error("check-shell requires phase")
        check_shell(args.phase, args.stage)
    else:
        run(args.stage)


if __name__ == "__main__":
    main()
