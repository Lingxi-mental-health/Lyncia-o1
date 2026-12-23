"""Prepare/check an isolated C6-75 validation; launch is an explicit separate mode."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex

from harness_rl.c6_revalidate import ENV, read, sha, validate_source, verify_manifest

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "exp/2026-10-14_r18-train"
DEFAULT_SOURCE = "/workspace/Counsel-o1/training/exp/2026-10-14_r18-train/runs/formal/C6/attempt_0012"


def quota_directory(output):
    # Quotas are divided by host. Each host must own its ledger on local tmpfs;
    # a shared PFS directory is not a cross-host locking implementation.
    # Keep the same path for all processes on a node, but isolate separate runs.
    run = hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()
    return str(Path("/dev/shm") / "harness-c6-revalidation" / run)


def load_launcher():
    spec = importlib.util.spec_from_file_location(
        "r18_revalidation_bootstrap", HOME / "scripts/launch.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_agent_env(source, stage="C6"):
    logs = list((Path(source) / "log").glob("*.log"))
    if len(logs) != 1:
        raise ValueError("Require one source launch log")
    with logs[0].open() as stream:
        line = next((line for line in stream if "Running entrypoint for job " in line), None)
    if line is None:
        raise ValueError("Missing original launch command")
    tokens = shlex.split(line.split(": ", 1)[1])
    start = tokens.index("--agent-env") + 1
    values = {}
    for token in tokens[start:]:
        if token.startswith("--"):
            break
        key, value = token.split("=", 1)
        if not key.startswith("HARNESS_") and key not in ("DEEPSEEK_4_1_FLASH_MODEL_NAME",):
            continue
        if key.endswith(("_API_KEY", "_SECRET", "_ACCESS_TOKEN", "_AUTH_TOKEN")):
            continue
        values[key] = value
    if values.get("HARNESS_CURRICULUM") != stage:
        raise ValueError("Original agent environment is not " + stage)
    return values


def build_env(manifest, inherited, defaults):
    source, output = Path(manifest["source"]), Path(manifest["output"])
    config = read(source / "resolved_config.json")
    env = dict(defaults)
    env.update({k: str(v) for k, v in config.items() if v is not None})
    env.update(manifest["agent_env"])
    # Patient endpoints and hostname-based quota allocation belong to the NEW job.
    for key in (
        "HARNESS_PATIENT_ENDPOINTS",
        "PATIENT_ENDPOINTS",
        "HARNESS_V6_QUOTA_HOSTS",
        "R16_STAGE_POLICY_FILE",
        "R16_WANDB_ENV_FILE",
        "WANDB_RUN_ID",
        "R17_JOB_TOKEN",
        "R17_WATCHDOG_NODES",
        "R16_RUN_HOME",
        "R18_RUN_HOME",
        "HARNESS_JUDGE_ENDPOINTS",
        "RAY_NO_WAIT",
    ):
        env.pop(key, None)
    for key in ("PATIENT_ENDPOINTS", "HARNESS_V6_QUOTA_HOSTS", "RENDEZVOUS_ID", "RDV_DIR"):
        if inherited.get(key):
            env[key] = inherited[key]
    env.update(
        {
            ENV: str(output),
            "EXP_HOME": str(output),
            "EXP_DIR": str(output),
            "HARNESS_EPISODE_DIR": str(output / "episodes"),
            "HARNESS_R18_ADMISSION_DIR": str(output / "admissions"),
            "HARNESS_V6_QUOTA_DIR": quota_directory(output),
            "HARNESS_V6_TELEMETRY": str(output / "quota_telemetry.jsonl"),
            "HARNESS_JUDGE_CONTROL_DIR": str(output / "judge_control"),
            "HARNESS_DIR": str(ROOT),
            "NUM_GPUS_TOTAL": "48",
            "LOAD_CKPT": str(source / "checkpoints"),
            "RESUME": "1",
            "R16_RESUME_FULL_STATE": "1",
            "R16_START_ROLLOUT_ID": "75",
            "NUM_ROLLOUT": "75",
            "SAVE_INTERVAL": "25",
            "EVAL_INTERVAL": "25",
            "R16_CUDA_GRAPH_REQUIRED": "1",
            "HARNESS_V6_QUOTA_RPM": "4341",
            "HARNESS_V6_QUOTA_TPM": "32391000",
            "WANDB_MODE": "disabled",
            "MODEL_NAME": "r18-C6-step75-revalidation",
            "RUN_SCRIPT": str(HOME / "scripts/run_c6_revalidation.sh"),
            "PYTHONPATH": str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
            "HARNESS_SKIP_DOTENV": "1",
        }
    )
    return env


def verify_runtime(env):
    m = verify_manifest(env[ENV])
    fixed = {
        ENV: m["output"],
        "EXP_HOME": m["output"],
        "EXP_DIR": m["output"],
        "LOAD_CKPT": str(Path(m["source"]) / "checkpoints"),
        "RESUME": "1",
        "R16_RESUME_FULL_STATE": "1",
        "R16_START_ROLLOUT_ID": "75",
        "NUM_ROLLOUT": "75",
        "HARNESS_MAX_TURNS": "45",
        "HARNESS_CURRICULUM": "C6",
        "WANDB_MODE": "disabled",
        "HARNESS_SKIP_DOTENV": "1",
        "HARNESS_EPISODE_DIR": str(Path(m["output"]) / "episodes"),
        "HARNESS_R18_ADMISSION_DIR": str(Path(m["output"]) / "admissions"),
    }
    fixed.update(
        HARNESS_V6_QUOTA_DIR=quota_directory(m["output"]),
        HARNESS_V6_QUOTA_RPM="4341",
        HARNESS_V6_QUOTA_TPM="32391000",
    )
    if any(env.get(k) != v for k, v in fixed.items()) or env.get("R16_STAGE_POLICY_FILE"):
        raise ValueError("Unsafe or overridden independent evaluation environment")
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "prepare", "launch", "run-head", "verify-runtime"):
        modes.add_argument("--" + name, action="store_true")
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.verify_runtime:
        verify_runtime(os.environ)
        return
    if args.run_head:
        m = verify_manifest(os.environ[ENV])
        launcher = load_launcher()
        env = build_env(m, os.environ, launcher.configure())
        verify_runtime(env)
        os.chdir(ROOT)
        os.execve("/bin/bash", ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")], env)
    if not args.output:
        parser.error("--output is required")
    output = Path(args.output).resolve()
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(output)):
        raise ValueError("Use a simple absolute output path without spaces or shell characters")
    if args.check or args.prepare:
        m = validate_source(args.source, output)
        m["agent_env"] = source_agent_env(args.source)
        # Freeze implementation/scoring sources as well as original evidence.
        for folder in ("harness_rl",):
            for file in (ROOT / folder).rglob("*"):
                if file.is_file() and file.suffix in (".py", ".json", ".txt", ".yaml"):
                    m["hashes"][str(file)] = sha(file)
        for file in (
            ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh",
            HOME / "scripts/run_c6_revalidation.sh",
            HOME / "scripts/launch.py",
            HOME / "scripts/curriculum.py",
            load_launcher().BOOTSTRAP,
        ):
            m["hashes"][str(file)] = sha(file)
        if output.exists():
            raise FileExistsError("Use a new output directory; never reuse an evaluation")
        if args.prepare:
            output.mkdir(parents=True, exist_ok=False)
            with (output / "manifest.json").open("x") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
        print(
            json.dumps(
                {
                    k: m[k]
                    for k in (
                        "source",
                        "output",
                        "updates",
                        "expected",
                        "valid_rate",
                        "optimizer_updates",
                    )
                },
                indent=2,
            )
        )
        return
    m = verify_manifest(output)
    if not str(output).startswith("/workspace/"):
        raise ValueError("Remote execution outputs must be under /workspace/")
    launcher = load_launcher()
    defaults = launcher.configure()
    env = build_env(m, {}, defaults)
    rank, role = launcher.topology(env)
    # Reject completed runs before creating services.
    if (output / "evaluation_summary.json").exists():
        raise FileExistsError("Evaluation already finished; choose a new output directory")
    launcher.check_relax_recovery(env)
    launcher.HOME = output  # rendezvous files must not enter the formal experiment
    launcher.rendezvous(env, rank)
    env.update(ROLE=role, RANK=str(rank), WORLD_SIZE="8")
    verify_runtime(env)
    os.chdir(ROOT)
    os.execve("/bin/bash", ["bash", str(launcher.BOOTSTRAP)], env)


if __name__ == "__main__":
    main()
