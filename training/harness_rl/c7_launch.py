"""Explicit eight-node C7 engineering trial; formal experimental gates stay separate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import time
from typing import Any, Mapping

from harness_rl.c7_cluster import allocate_tokens, rendezvous, supervise, topology
from harness_rl.c7_manifest import file_sha256, _validate_baseline
from harness_rl.c7_runtime import publish_window, transition_window
from harness_rl.schema.rubric_training import content_hash, RewardBundle
from harness_rl.util.atomic_io import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = (
    ROOT / "exp/2026-08-21_gspo-qwen3omni-30b-r14-emotion14-150step/scripts/launch_8node_gspo.sh"
)
PYTHON = "/workspace/relax_env/relax/bin/python"
ENGINE = "/workspace/Counsel-o1/training/third_party/Relax"
ENGINE_SHA = "6d9ecdf0f44fd2214500f993c3f4de4b608c6bdb"


def validate_trial(manifest: Mapping[str, Any]) -> None:
    if manifest.get("patient_mamba_scheduler_strategy", "no_buffer") not in (
        "no_buffer",
        "extra_buffer",
    ):
        raise ValueError("patient_mamba_scheduler_strategy must be no_buffer or extra_buffer")
    contract = manifest.get("sampling_contract")
    if contract is not None:
        if contract != "c7-drain30-v1" or not isinstance(
            manifest.get("engine_provider_receipt"), str
        ):
            raise ValueError("unknown sampling contract or missing isolated provider")
        if not Path(manifest["engine_provider_receipt"]).is_absolute():
            raise ValueError("provider receipt must be absolute")
    if (
        manifest["purpose"] != "engineering"
        or type(manifest["nodes"]) is not int
        or manifest["nodes"] != 8
    ):
        raise ValueError("this launcher only admits an eight-node engineering trial")
    if type(manifest["updates"]) is not int or not 1 <= manifest["updates"] <= 2:
        raise ValueError("engineering trials are limited to one or two optimizer updates")
    for name in ("max_seconds", "api_tokens"):
        if type(manifest[name]) is not int or manifest[name] <= 0:
            raise ValueError("positive explicit trial budget required: " + name)
    if manifest["max_seconds"] > 14400 or manifest["api_tokens"] < 6:
        raise ValueError("engineering trial exceeds its four-hour time envelope")
    source, output = Path(manifest["source_run"]).resolve(), Path(manifest["output"]).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("trial output must be isolated from the source run")


def build_env(manifest: Mapping[str, Any], inherited: Mapping[str, str]) -> dict[str, str]:
    validate_trial(manifest)
    env = {
        k: v
        for k, v in inherited.items()
        if not k.startswith(("HARNESS_", "R16_", "R17_", "R18_", "C5_", "C6_", "WANDB_"))
    }
    env.update(manifest["environment"])
    for key in (
        "BAIDU_API_KEY",
        "RAY_NO_WAIT",
        "HARNESS_PATIENT_ENDPOINTS",
        "HARNESS_JUDGE_ENDPOINTS",
        "HARNESS_EMOTION_EXTRACTOR_ENDPOINTS",
        "HARNESS_V6_QUOTA_HOSTS",
    ):
        env.pop(key, None)
    env.pop("PATIENT_MAMBA_SCHEDULER_STRATEGY", None)
    if "patient_mamba_scheduler_strategy" in manifest:
        env["PATIENT_MAMBA_SCHEDULER_STRATEGY"] = manifest["patient_mamba_scheduler_strategy"]
    output = Path(manifest["output"])
    local = str(Path("/dev/shm/harness-c7") / manifest["run_id"])
    env.update(
        HARNESS_DIR=str(ROOT),
        RELAX_DIR=ENGINE,
        RELAX_ENV_PREFIX=str(Path(PYTHON).parent.parent),
        HARNESS_C7="1",
        HARNESS_C7_SCORING_RETRIES="3",
        HARNESS_R18="1",
        HARNESS_CURRICULUM="C7",
        HARNESS_MAX_TURNS="45",
        HARNESS_REWARD_MODE="r16_v5",
        HARNESS_R16_RUBRICS="v6",
        HARNESS_V6_BACKEND="qianfan",
        HARNESS_PATIENT_BACKEND="local",
        HARNESS_EXTRACTOR_BACKEND="local",
        HARNESS_EXTRACTOR_MODEL="qwen3.5-9b",
        HARNESS_JUDGE_BACKEND="qianfan",
        HARNESS_JUDGE_SHARED_V6_QUOTA="1",
        HARNESS_REQUEST_RETRIES="0",
        HARNESS_JUDGE_RETRIES="0",
        HARNESS_JUDGE_TRANSPORT_RETRIES="0",
        HARNESS_V6_TRANSPORT_RETRIES="0",
        HARNESS_PATIENT_TRANSPORT_RETRIES="3",
        HARNESS_C7_BUNDLE_FILE=str(output / "bundle.json"),
        HARNESS_C7_BUNDLE_SHA256=manifest["bundle_sha256"],
        HARNESS_C7_WINDOW_ROOT=str(output / "windows"),
        HARNESS_C7_WINDOW_ID="w0",
        HARNESS_C7_API_BUDGET_ROOT=local + "/budget",
        HARNESS_V6_QUOTA_DIR=local + "/rate",
        HARNESS_V6_TELEMETRY=str(output / "quota_telemetry.jsonl"),
        HARNESS_R18_ADMISSION_DIR=str(output / "admissions"),
        HARNESS_EPISODE_DIR=str(output / "episodes"),
        HARNESS_JUDGE_CONTROL_DIR=str(output / "judge_control"),
        HARNESS_PSYCHEVAL_DATA_DIR=manifest["psycheval_data"],
        EXP_HOME=str(output),
        EXP_DIR=str(output),
        PROMPT_DATA=manifest["inputs"]["train"],
        EVAL_PROMPT_DATA=manifest["inputs"]["evaluation"],
        N_TRAIN="6",
        N_PATIENT="2",
        N_EMOTION="0",
        NUM_GPUS="8",
        NUM_GPUS_TOTAL="48",
        HARNESS_EMOTION_EXTRACTOR_MODE="shared",
        RESUME="1",
        LOAD_CKPT=manifest["baseline"],
        REF_CKPT=manifest["reference"],
        SFT_CKPT=manifest["reference"],
        R16_RESUME_FULL_STATE="0",
        R16_START_ROLLOUT_ID="0",
        NUM_ROLLOUT=str(manifest["updates"]),
        SAVE_INTERVAL=str(manifest["updates"]),
        EVAL_INTERVAL="1",
        EVAL_SAMPLES_PER_PROMPT="8",
        ROLLOUT_BATCH_SIZE="24",
        GLOBAL_BATCH_SIZE="192",
        OVER_SAMPLING_BATCH_SIZE="24",
        AGENTIC_PREPARE_POOL_SIZE="0",
        HARNESS_SKIP_DOTENV="1",
        MODEL_NAME="r18-alpha-engineering",
        HARNESS_C7_RAY_JOB_ID=manifest["run_id"],
        RENDEZVOUS_ID=manifest["run_id"],
        RUN_SCRIPT=str(output / "run-head.sh"),
        PYTHONPATH=str(ROOT),
        GCS_PORT="6379",
        DASHBOARD_PORT="8265",
        PATIENT_PORT="30001",
        PATIENT_TP="1",
        PATIENT_DP="8",
        PATIENT_ENABLE_CUDA_GRAPH="1",
        PATIENT_JSON_MODEL_OVERRIDE_ARGS='{"eos_token_id":[248044,248046]}',
    )
    if manifest.get("sampling_contract") == "c7-drain30-v1":
        env.update(
            RELAX_DIR=str(Path(manifest["engine_provider_receipt"]).parent),
            HARNESS_C7_DRAIN_ADMITTED="1",
            OVER_SAMPLING_BATCH_SIZE="30",
            AGENTIC_PREPARE_POOL_SIZE="24",
            EVAL_INTERVAL=str(manifest["updates"]),
        )
    else:
        env.pop("HARNESS_C7_DRAIN_ADMITTED", None)
    return env


def load_tracking_env(env: Mapping[str, str]) -> dict[str, str]:
    """Load only reviewed W&B fields before Ray starts; never serialize the key."""
    reader = runpy.run_path(str(ROOT / "bin/wandb_config_env.py"))["read_settings"]
    values = reader(env.get("HARNESS_V6_ENV_FILE", str(ROOT / ".env")))
    return {
        **env,
        "WANDB_PROJECT": "counselor-harness-rl",
        "WANDB_MODE": "online",
        "WANDB_BASE_URL": "https://api.wandb.ai",
        **values,
        "WANDB_RUN_GROUP": "r18-alpha-engineering",
        "R16_WANDB_RUN_GROUP": "r18-alpha-engineering",
    }


def source_inventory(root: Path) -> dict[str, str]:
    return {
        str(path): file_sha256(path)
        for directory in ("harness_rl", "prompts", "rubrics", "patches")
        for path in (root / directory).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    }


def prepare_trial(request: Mapping[str, Any]) -> Path:
    """Publish approved, byte-preserved engineering inputs; never invent formal gates."""
    from harness_rl.c7_inputs import import_rows, select_development, validate_row_identity
    from harness_rl.data.course_states import load_state, load_annotated_case
    from harness_rl.r18_history import apply_frozen_history

    validate_trial(request)
    provider = None
    if request.get("sampling_contract") == "c7-drain30-v1":
        from harness_rl.c7_engine import verify_provider

        provider = verify_provider(Path(request["engine_provider_receipt"]))
    inventory_path = Path(request["checkpoint_inventory"])
    inventory = json.loads(inventory_path.read_text())
    source = Path(request["source_run"]).resolve()
    source_repo = Path(request["source_repo"]).resolve()
    output = Path(request["output"]).resolve()
    if output.exists():
        raise FileExistsError("trial output exists; reconcile rather than preparing again")
    config_path = source / "resolved_config.json"
    config = json.loads(config_path.read_text())
    if file_sha256(config_path) != inventory["source_config_sha256"]:
        raise ValueError("baseline source configuration changed")
    ckpt = Path(inventory["root"])
    before = {
        str(ckpt / name): [p.stat().st_size, p.stat().st_mtime_ns]
        for name in inventory["files"]
        for p in [ckpt / name]
    }
    _validate_baseline(inventory, verify_files=True)
    after = {name: [Path(name).stat().st_size, Path(name).stat().st_mtime_ns] for name in before}
    if before != after:
        raise ValueError("baseline changed during streaming hash verification")
    if (ckpt.parent / "latest_checkpointed_iteration.txt").read_text().strip() != "299":
        raise ValueError("baseline checkpoint pointer is not S299")
    reference = Path(config["REF_CKPT"]).resolve()
    if (reference / "latest_checkpointed_iteration.txt").read_text().strip() != "271":
        raise ValueError("fixed KL reference must remain original SFT271")
    data_root = source_repo.parent / "PsychEval/data"

    def rows(path: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    train = rows(config["PROMPT_DATA"])
    original_evaluation = rows(config["EVAL_PROMPT_DATA"])
    for row in train + original_evaluation:
        state = load_state(row["metadata"]["state_ref"], root=source_repo / "artifacts")
        validate_row_identity(row, state)
    evaluation = select_development(train, original_evaluation)
    # Only numeric/string non-secret recipe settings are carried into manifests.
    allowed = {
        "LR",
        "KL_LOSS_COEF",
        "MAX_TOKENS_PER_GPU",
        "ROLLOUT_MAX_RESPONSE_LEN",
        "OMNI_HF",
        "PATIENT_MODEL",
        "DEEPSEEK_4_1_FLASH_MODEL_NAME",
        "R16_INPUT_TOKEN_LIMIT",
        "R16_RESPONSE_BUDGET",
        "R16_CUDA_GRAPH_REQUIRED",
        "CONTEXT_PARALLEL_SIZE",
        "EPS_CLIP",
    }
    original_env = {**config, **json.loads((source / "manifest.json").read_text())["agent_env"]}
    environment = {
        k: str(v)
        for k, v in original_env.items()
        if (k.startswith("HARNESS_") or k in allowed)
        and not k.endswith(("_API_KEY", "_SECRET", "_AUTH_TOKEN", "_ACCESS_TOKEN", "_PASSWORD"))
        and isinstance(v, (str, int, float))
    }
    environment["HARNESS_V6_QUOTA_RPM"] = "4341"
    environment["HARNESS_V6_QUOTA_TPM"] = "32391000"
    imported, files = import_rows(
        train + evaluation,
        source_artifacts=source_repo / "artifacts",
        target_artifacts=ROOT / "artifacts",
        history_root=Path(config["PROMPT_DATA"]).parent.parent,
        namespace=request["run_id"],
    )
    # Validate source states, frozen histories and patient identities before run publication.
    for row in imported:
        meta = row["metadata"]
        state = apply_frozen_history(load_state(meta["state_ref"]), meta)
        validate_row_identity(row, state)
        therapy, stem = state.case_id.split("_", 1)
        load_annotated_case(therapy, stem, data_dir=data_root)
        patient = data_root / therapy / (stem + ".json")
        files[str(patient)] = file_sha256(patient)
    output.mkdir(parents=True, exist_ok=False)
    input_paths = {}
    for label, selected in [
        ("train", imported[: len(train)]),
        ("evaluation", imported[len(train) :]),
    ]:
        path = output / (label + ".jsonl")
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
        input_paths[label] = str(path)
        files[str(path)] = file_sha256(path)
    bundle = dict(
        config=RewardBundle(mixing=0).as_dict(), definitions=[], evidence={}, splits={}, new_ids=[]
    )
    atomic_write_json(output / "bundle.json", bundle)
    files[str(output / "bundle.json")] = file_sha256(output / "bundle.json")
    manifest_path = output / "manifest.json"
    head = output / "run-head.sh"
    head.write_text(
        "#!/bin/bash\nset -euo pipefail\nexec "
        + shlex.quote(PYTHON)
        + " -B -m harness_rl.c7_launch run-head --manifest "
        + shlex.quote(str(manifest_path))
        + "\n"
    )
    files[str(head)] = file_sha256(head)
    files.update(source_inventory(ROOT))
    if provider is not None:
        files.update(
            {
                str(Path(provider["root"]) / name): digest
                for name, digest in provider["files"].items()
            }
        )
        files[request["engine_provider_receipt"]] = file_sha256(
            Path(request["engine_provider_receipt"])
        )
    for path in (
        BOOTSTRAP,
        ROOT / "bin/wandb_config_env.py",
        ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh",
        inventory_path,
        ckpt.parent / "latest_checkpointed_iteration.txt",
        config_path,
    ):
        files[str(path)] = file_sha256(path)
    reference_files = {}
    for path in reference.rglob("*"):
        if path.is_file() and path.name in (
            "latest_checkpointed_iteration.txt",
            ".metadata",
            "metadata.json",
            "common.pt",
        ):
            reference_files[str(path)] = file_sha256(path)
    files.update(reference_files)
    from harness_rl.c7_acceptance import EVALUATION_GATE_CONTRACT, engineering_evaluation_schedule

    manifest = {
        **request,
        "output": str(output),
        "inputs": input_paths,
        "reference": str(reference),
        "baseline": str(ckpt.parent),
        "psycheval_data": str(data_root),
        "bundle_sha256": files[str(output / "bundle.json")],
        "environment": environment,
        "files": files,
        "checkpoint_stats": after,
        "checkpoint_inventory_sha256": file_sha256(inventory_path),
        "reference_identity": content_hash(reference_files),
        "reference_identity_scope": "metadata; full reference shard hashes not claimed",
        "dynamic_items_admitted": 0,
        "judge_transport_contract": "json-object-local-validation-v5",
        "tracking_contract": "c7-wandb-reviewed-file-v1",
        "skill_batch_contract": "c7-flat-skills-v1",
        "readability_batch_contract": "c7-causal-readability-v3",
        "technique_batch_contract": "c7-causal-technique-v1",
        "emotion_label_contract": "c7-canonical-emotion-prompt-v1",
        "json_validation_retries": 3,
        "scoring_retries": 3,
        "max_scoring_http_attempts": 4,
        "judge_failure_policy": "c7-retry3-discard-v1",
        "evaluation_gate_contract": EVALUATION_GATE_CONTRACT,
        "evaluation_schedule": engineering_evaluation_schedule(request["updates"]),
        "formal_quality_claim_allowed": False,
    }
    if provider is not None:
        from harness_rl.c7_acceptance import PERFORMANCE_EVALUATION_CONTRACT

        schedule = engineering_evaluation_schedule(request["updates"])
        manifest.update(
            evaluation_gate_contract=PERFORMANCE_EVALUATION_CONTRACT,
            evaluation_schedule=[schedule[0], schedule[-1]],
        )
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def verify_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    validate_trial(manifest)
    for name, expected in manifest["files"].items():
        if file_sha256(Path(name)) != expected:
            raise ValueError("trial input/code identity changed: " + name)
    for name, expected in manifest["checkpoint_stats"].items():
        stat = Path(name).stat()
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise ValueError("baseline checkpoint changed after complete hash audit")
    if manifest.get("sampling_contract") == "c7-drain30-v1":
        from harness_rl.c7_engine import verify_provider

        receipt = Path(manifest["engine_provider_receipt"])
        provider = verify_provider(receipt)
        required = {
            str(Path(provider["root"]) / name): digest for name, digest in provider["files"].items()
        }
        required[str(receipt)] = file_sha256(receipt)
        if any(manifest["files"].get(name) != digest for name, digest in required.items()):
            raise ValueError("provider files are not fully bound by manifest")
        return manifest
    actual = subprocess.check_output(
        ["git", "-C", ENGINE, "rev-parse", "HEAD"], text=True, timeout=10
    ).strip()
    if actual != ENGINE_SHA:
        raise ValueError("trial requires the pinned real Relax engine")
    return manifest


def prepare_window(manifest: Mapping[str, Any], root: Path, tokens: int) -> None:
    window = dict(
        window_id="w0",
        run_id=manifest["run_id"],
        state="prepared",
        start_update=0,
        updates=25,
        bundle_sha256=manifest["bundle_sha256"],
        checkpoint_sha256=manifest["checkpoint_inventory_sha256"],
        reference_sha256=manifest["reference_identity"],
        parent=None,
        remaining_api_tokens=tokens,
        remaining_gpu_hours=64 * manifest["max_seconds"] / 3600,
    )
    publish_window(root, window)
    transition_window(root, "w0", "prepared", "admitted")


def launch_node(path: Path) -> int:
    started = time.monotonic()
    manifest = verify_manifest(path)
    rank, role = topology(os.environ)
    output = Path(manifest["output"])
    env = build_env(manifest, os.environ)
    bootstrap_started = False
    try:
        env = load_tracking_env(env)
        # No bootstrap or GPU service starts until every node agrees and locks pass.
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=15
        ).splitlines()
        if len(devices) != 8 or len(set(devices)) != 8:
            raise ValueError("each trial node must expose eight distinct GPUs")
        members = rendezvous(output / "rendezvous", rank, content_hash(manifest))
        env["HARNESS_V6_QUOTA_HOSTS"] = ",".join(m["host"] for m in members[:6])
        env.update(
            ROLE=role, RANK=str(rank), WORLD_SIZE="8", RDV_DIR=str(output / "rendezvous/bootstrap")
        )
        if rank < 6:
            prepare_window(
                manifest,
                Path(env["HARNESS_C7_API_BUDGET_ROOT"]),
                allocate_tokens(manifest["api_tokens"], rank),
            )
        if rank == 0:
            prepare_window(manifest, output / "windows", manifest["api_tokens"])
        remaining = manifest["max_seconds"] - int(time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("trial deadline reached during startup")
        bootstrap_started = True
        return supervise(["bash", str(BOOTSTRAP)], env, output, rank, remaining)
    except (ValueError, OSError, TimeoutError, subprocess.SubprocessError) as exc:
        atomic_write_json(
            output / f"node-{rank}-exit.json",
            {"rank": rank, "exit_code": 1, "error_type": type(exc).__name__},
        )
        raise
    finally:
        if bootstrap_started:
            stop_ray_job(env, output, rank)
        budget = Path(env["HARNESS_C7_API_BUDGET_ROOT"]) / "w0.json"
        if rank < 6 and budget.exists():
            atomic_write_json(output / f"budget-node-{rank}.json", json.loads(budget.read_text()))


def stop_ray_job(env: Mapping[str, str], output: Path, rank: int) -> None:
    """Request cancellation only for this run's explicitly named Ray submission."""
    if rank != 0:
        return
    with (output / "ray-cleanup.log").open("a") as log:
        try:
            subprocess.run(
                [
                    str(Path(PYTHON).with_name("ray")),
                    "job",
                    "stop",
                    env["HARNESS_C7_RAY_JOB_ID"],
                    "--address=http://127.0.0.1:8265",
                ],
                env=dict(env),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.write("Ray cancellation could not be confirmed: " + type(exc).__name__ + "\n")


def head_env(manifest: Mapping[str, Any], inherited: Mapping[str, str]) -> dict[str, str]:
    # Preserve discovered endpoints/host allocations while rebuilding all pinned settings.
    env = build_env(manifest, inherited)
    for key in ("PATIENT_ENDPOINTS", "HARNESS_V6_QUOTA_HOSTS", "RDV_DIR", "RAY_SUBMIT_ADDRESS"):
        if key in inherited:
            env[key] = inherited[key]
    env["HARNESS_PATIENT_ENDPOINTS"] = env["PATIENT_ENDPOINTS"]
    env["HARNESS_JUDGE_ENDPOINTS"] = env["PATIENT_ENDPOINTS"]
    return env


def run_head(path: Path) -> None:
    manifest = verify_manifest(path)
    env = load_tracking_env(head_env(manifest, os.environ))
    os.chdir(ROOT)
    os.execve("/bin/bash", ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")], env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "check", "launch", "run-head"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.operation == "prepare":
        if args.request is None:
            parser.error("--request is required for prepare")
        path = prepare_trial(json.loads(args.request.read_text()))
        print(json.dumps({"manifest": str(path), "training_started": False}))
        return 0
    if args.manifest is None:
        parser.error("--manifest is required")
    if args.operation == "check":
        m = verify_manifest(args.manifest)
        print(
            json.dumps(
                {
                    "run_id": m["run_id"],
                    "nodes": m["nodes"],
                    "updates": m["updates"],
                    "purpose": m["purpose"],
                    "structural_check": True,
                    "gpu_verified": False,
                }
            )
        )
        return 0
    if args.operation == "run-head":
        run_head(args.manifest)
        return 0
    return launch_node(args.manifest)


if __name__ == "__main__":
    raise SystemExit(main())
