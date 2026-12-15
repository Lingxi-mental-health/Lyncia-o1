"""Explicit three-node R19 engineering trial: two updates separated by full restore."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import ipaddress
import json
import math
import os
import re
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
from typing import Any, Mapping

from harness_rl.r19_train import ROOT, load_config, stage_environment
from harness_rl.reward.r19_online import fingerprint, private_write
from harness_rl.util.atomic_io import atomic_write_json

from harness_rl.r19_engine import BASE_SHA as ENGINE_SHA, verify_provider

BOOTSTRAP = (
    ROOT / "exp/2026-08-21_gspo-qwen3omni-30b-r14-emotion14-150step/scripts/launch_8node_gspo.sh"
)


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    if (
        manifest.get("version") != "r19-engineering/1"
        or manifest.get("purpose") != "engineering"
        or manifest.get("authorized") is not True
        or manifest.get("nodes") != 3
        or manifest.get("gpus_by_platform_rank") != [1, 8, 8]
        or manifest.get("updates") != 2
        or type(manifest.get("max_seconds")) is not int
        or not 1 <= manifest["max_seconds"] <= 14400
    ):
        raise ValueError("R19 trial must be an authorized, bounded 17-GPU two-update test")
    output = Path(manifest["output"])
    if not re.fullmatch(r"[a-z0-9-]{1,80}", manifest.get("run_id", "")):
        raise ValueError("invalid trial run identity")
    expected_output = Path("/workspace/artifacts") / manifest["run_id"]
    if output != expected_output or output.resolve() != expected_output:
        raise ValueError("trial output must be isolated under /workspace/artifacts")
    if manifest.get("engine_sha") != ENGINE_SHA or not manifest.get("source_files"):
        raise ValueError("trial requires pinned engine and source file identities")
    if not manifest.get("l2_receipt") or not manifest.get("l2_receipt_sha256"):
        raise ValueError("trial requires full-group L2 evidence")


def verify(manifest: Mapping[str, Any]) -> None:
    validate_manifest(manifest)
    for relative, digest in manifest["source_files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("trial source drift: " + relative)
    receipt_path = Path(manifest["l2_receipt"])
    if hashlib.sha256(receipt_path.read_bytes()).hexdigest() != manifest["l2_receipt_sha256"]:
        raise ValueError("L2 receipt drift")
    receipt = json.loads(receipt_path.read_text())
    verify_l2(receipt)
    config = load_config(ROOT / "recipes/r19_pilot.json")
    from harness_rl.env.factory import resolve_factory
    from harness_rl.r19_train import patient_environment

    resolve_factory(patient_environment(config))
    engine = config["deployment"]["engine_root"]
    sha = subprocess.check_output(
        ["git", "-C", engine, "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()
    if sha != ENGINE_SHA:
        raise ValueError("engine source drift")
    verify_provider(Path(engine) / "r19-provider.json")
    for name in ("train_data", "eval_data"):
        path = Path(config["deployment"][name])
        if hashlib.sha256(path.read_bytes()).hexdigest() != config["data_sha256"][name]:
            raise ValueError("R18 data drift")
    checkpoint = Path(config["deployment"]["sft_checkpoint"])
    if (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() != "271":
        raise ValueError("trial must start from SFT271")


def verify_l2(receipt: Mapping[str, Any]) -> None:
    """Recompute admission from all eight source-bound native scoring records."""
    from harness_rl.reward.r19_group import evaluate_with_audit

    if receipt.get("valid") is not True or len(receipt.get("records", [])) != 8:
        raise ValueError("L2 complete group did not pass")
    patient = load_config()["patient"]
    if any(
        row.get("patient_source_sha256") != patient["source_sha256"] for row in receipt["records"]
    ):
        raise ValueError("L2 patient source differs from the trial recipe")
    rewards, audit = evaluate_with_audit(receipt["records"])
    observed = receipt.get("rewards", [])
    if len(observed) != 8 or any(
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)
        for value, expected in zip(observed, rewards)
    ):
        raise ValueError("L2 reward evidence mismatch")
    if receipt.get("admission") != audit:
        raise ValueError("L2 admission evidence mismatch")


def platform_rank(environ: Mapping[str, str]) -> int:
    from harness_rl.c7_cluster import RANK_KEYS, WORLD_KEYS

    ranks = {int(environ[k]) for k in RANK_KEYS if environ.get(k)}
    worlds = {int(environ[k]) for k in WORLD_KEYS if environ.get(k)}
    if len(ranks) != 1 or worlds != {3}:
        raise ValueError("unambiguous three-node platform metadata required")
    rank = ranks.pop()
    if rank not in (0, 1, 2):
        raise ValueError("invalid platform rank")
    return rank


def phase_environment(manifest: Mapping[str, Any], phase: int) -> dict[str, str]:
    validate_manifest(manifest)
    if phase not in (1, 2):
        raise ValueError("only two engineering phases exist")
    config = load_config(ROOT / "recipes/r19_pilot.json")
    env = stage_environment(config, "C1")
    output = Path(manifest["output"])
    phase_root = output / ("phase-" + str(phase))
    env.update(
        EXP_HOME=str(phase_root),
        EXP_DIR=str(phase_root),
        NUM_ROLLOUT=str(phase),
        NUM_GPUS_TOTAL="16",
        SAVE_INTERVAL="1",
        EVAL_INTERVAL="1",
        EVAL_PROMPT_DATA=str(output / "eval-one-group.jsonl"),
        HARNESS_R19_LEDGER=str(phase_root / "restricted-judge"),
        HARNESS_R19_JOURNAL=str(output / "restricted-curriculum"),
        HARNESS_R18_ADMISSION_DIR=str(phase_root / "admissions"),
        HARNESS_EPISODE_DIR=str(phase_root / "episodes"),
        HARNESS_V6_QUOTA_DIR="/dev/shm/r19-" + manifest["run_id"],
        HARNESS_V6_ENV_FILE=manifest["credentials_file"],
        R16_START_ROLLOUT_ID=str(phase - 1),
        R16_RESUME_FULL_STATE=str(int(phase == 2)),
        LOAD_CKPT=str(output / "phase-1/checkpoints")
        if phase == 2
        else config["deployment"]["sft_checkpoint"],
        HARNESS_R19_TRIAL_MANIFEST=manifest["manifest_path"],
        R19_TRIAL_PHASE=str(phase),
        HARNESS_C7_RAY_JOB_ID=manifest["run_id"] + "-phase-" + str(phase),
        WANDB_MODE="disabled",
        MODEL_NAME=manifest["run_id"],
    )
    if phase == 2:
        env["HARNESS_R19_RESUME_UPDATE"] = "0"
    return env


def check_shell(manifest: Mapping[str, Any], environ: Mapping[str, str]) -> None:
    verify(manifest)
    expected = phase_environment(manifest, int(environ["R19_TRIAL_PHASE"]))
    for key, value in expected.items():
        if environ.get(key) != value:
            raise ValueError("trial environment drift: " + key)


def checkpoint_evidence(path: Path, expected: int) -> dict[str, Any]:
    marker = int((path / "latest_checkpointed_iteration.txt").read_text().strip())
    folder = path / ("iter_" + str(expected).zfill(7))
    shards = list(folder.rglob("*.distcp"))
    if marker != expected or not shards or any(p.stat().st_size == 0 for p in shards):
        raise ValueError("missing/incomplete expected training checkpoint")
    return dict(iteration=marker, shards=len(shards), bytes=sum(p.stat().st_size for p in shards))


def head(manifest: dict[str, Any]) -> None:
    output = Path(manifest["output"])
    for phase in (1, 2):
        env = {**os.environ, **phase_environment(manifest, phase)}
        env["HARNESS_PATIENT_ENDPOINTS"] = os.environ["PATIENT_ENDPOINTS"]
        phase_root = output / ("phase-" + str(phase))
        phase_root.mkdir(exist_ok=False)
        with (phase_root / "launch.log").open("x") as log:
            subprocess.run(
                ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=manifest["max_seconds"],
            )
        evidence = checkpoint_evidence(phase_root / "checkpoints", phase - 1)
        text = (phase_root / "launch.log").read_text(errors="replace")
        if phase == 2 and "no-load-optim" in text:
            raise ValueError("restore phase unexpectedly disabled optimizer restore")
        private_write(output / ("phase-" + str(phase) + "-receipt.json"), evidence)
    private_write(
        output / "trial-result.json",
        dict(
            updates=2,
            restore_requested=True,
            restore_verified=False,
            formal_training=False,
            status="pending_checkpoint_and_runtime_review",
        ),
    )


def bootstrap(manifest: dict[str, Any]) -> int:
    from harness_rl.c7_cluster import RANK_KEYS, WORLD_KEYS, supervise

    verify(manifest)
    rank = platform_rank(os.environ)
    torch = importlib.import_module("torch")

    if torch.cuda.device_count() != manifest["gpus_by_platform_rank"][rank]:
        raise ValueError("allocated GPU count differs from trial manifest")
    output = Path(manifest["output"])
    output.mkdir(parents=True, exist_ok=True)
    members = output / "members"
    members.mkdir(exist_ok=True)
    with (members / (str(rank) + ".claim")).open("x") as stream:
        stream.write(socket.gethostname())
    ip = os.environ.get("POD_IP") or socket.gethostbyname(socket.gethostname())
    if ipaddress.ip_address(ip).is_loopback:
        raise ValueError("platform IP cannot be loopback")
    atomic_write_json(
        members / (str(rank) + ".json"),
        dict(rank=rank, host=socket.gethostname(), ip=ip, manifest_hash=fingerprint(manifest)),
    )
    deadline = time.monotonic() + 600
    while not all((members / (str(i) + ".json")).exists() for i in range(3)):
        if time.monotonic() > deadline:
            raise TimeoutError("three-node rendezvous timed out")
        time.sleep(1)
    rows = [json.loads((members / (str(i) + ".json")).read_text()) for i in range(3)]
    if len({r["host"] for r in rows}) != 3 or any(
        r["manifest_hash"] != fingerprint(manifest) for r in rows
    ):
        raise ValueError("nodes must be distinct and share the exact manifest")
    # The small platform Master serves the patient. Worker 1 becomes the Ray head.
    ordered = rows[1:] + rows[:1]
    native_rank = (rank + 2) % 3
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("HARNESS_", "R16_", "R18_", "R19_", "C5_", "C6_", "COUNSELOR_"))
    }
    for key in ("RAY_NO_WAIT", "ROLE", "WANDB_API_KEY"):
        env.pop(key, None)
    env.update(phase_environment(manifest, 1))
    env.update({k: str(native_rank) for k in RANK_KEYS if os.environ.get(k)})
    env.update({k: "3" for k in WORLD_KEYS if os.environ.get(k)})
    env.update(
        PADDLE_TRAINER_ID=str(native_rank),
        PADDLE_TRAINERS_NUM="3",
        PADDLE_TRAINER_ENDPOINTS=",".join(r["ip"] + ":6070" for r in ordered),
        PADDLE_CURRENT_ENDPOINT=ip + ":6070",
        MASTER_ADDR=ordered[0]["ip"],
        N_TRAIN="2",
        N_PATIENT="1",
        N_EMOTION="0",
        NUM_GPUS="8",
        HARNESS_EMOTION_EXTRACTOR_MODE="shared",
        PATIENT_DP="1",
        PATIENT_TP="1",
        PATIENT_JSON_MODEL_OVERRIDE_ARGS='{"eos_token_id":[248044,248046]}',
        HARNESS_V6_QUOTA_HOSTS=",".join(r["host"] for r in ordered[:2]),
        RENDEZVOUS_ID=manifest["run_id"],
        EXP_HOME=str(output),
        RUN_SCRIPT=str(output / "run-head.sh"),
        PYTHONPATH=str(ROOT),
    )
    if native_rank == 0:
        config = load_config(ROOT / "recipes/r19_pilot.json")
        first = Path(config["deployment"]["eval_data"]).read_text().splitlines()[0]
        (output / "eval-one-group.jsonl").write_text(first + "\n")
        python = Path(config["deployment"]["environment_prefix"]) / "bin/python"
        command = [
            str(python),
            "-m",
            "harness_rl.r19_trial",
            "head",
            "--manifest",
            manifest["manifest_path"],
        ]
        (output / "run-head.sh").write_text(
            "#!/bin/bash\nset -e\nexec " + shlex.join(command) + "\n"
        )
    return supervise(["bash", str(BOOTSTRAP)], env, output, native_rank, manifest["max_seconds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "bootstrap", "head", "check-shell"])
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest["manifest_path"] != str(args.manifest.resolve()):
        raise ValueError("manifest location mismatch")
    if args.action == "verify":
        verify(manifest)
    elif args.action == "check-shell":
        check_shell(manifest, os.environ)
    elif args.action == "head":
        verify(manifest)
        head(manifest)
    else:
        sys.exit(bootstrap(manifest))


if __name__ == "__main__":
    main()
