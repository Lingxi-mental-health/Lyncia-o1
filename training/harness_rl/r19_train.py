"""Plan or explicitly launch one R19 curriculum stage. Default is offline dry-run."""

from __future__ import annotations

import argparse
import json
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, cast

from harness_rl.r19_curriculum import FORMAL_UPDATES as UPDATES, formal_turn_cap
from harness_rl.reward.r19_dispatch import load_profile
from harness_rl.reward.r19_online import fingerprint
from harness_rl.reward.r19_admission import policy_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "recipes/r19.json"
PILOT_UPDATES = dict(C1=25, C2=25, C3=10, C4=10, C5=10, C6=10)
DEPLOYMENT_KEYS = (
    "sft_checkpoint",
    "train_data",
    "eval_data",
    "c6_train_data",
    "c6_eval_data",
    "output_root",
    "engine_root",
    "environment_prefix",
    "model_root",
    "state_root",
    "psycheval_data",
)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("experiment") == "r19_local":
        if "launch_allowed" in config or "acceptance_receipt" in config:
            raise ValueError("local deployments cannot reuse formal acceptance fields")
    pilot = config.get("experiment") == "r19_pilot"
    if pilot and config != pilot_config(
        load_config(),
        c3_handoff=config["deployment"]["output_root"] == C3_PILOT_OUTPUT,
        c5_handoff=config["deployment"]["output_root"] == C5_PILOT_OUTPUT,
        c6_handoff=config["deployment"]["output_root"] == C6_PILOT_OUTPUT,
    ):
        raise ValueError("R19 pilot differs from the bounded stage recipe")
    updates = PILOT_UPDATES if pilot else UPDATES
    if config.get("experiment") == "r19_c6_drtulu_s299":
        updates = dict(UPDATES, C6=300)
    if (
        config["version"] != ("r19-train/10" if pilot else "r19-train/11")
        or type(config.get("sft_iteration")) is not int
        or config["sft_iteration"] != (271 if pilot else 335)
        or config["updates"] != updates
    ):
        raise ValueError("R19 curriculum/config version mismatch")
    from harness_rl.reward.r19_runtime import VERSION, implementation_hash

    if config.get("patient_reward") != {
        "version": VERSION,
        "implementation_sha256": implementation_hash(),
    }:
        raise ValueError("R19 patient reward implementation differs from the frozen recipe")
    if config.get("admission") != policy_config():
        raise ValueError("R19 admission policy differs from approved coverage thresholds")
    fixed = dict(
        lr=1e-6,
        kl_loss_coef=0.005,
        rollout_groups=24,
        oversampling_groups=30,
        trajectories=8,
        global_batch=192,
        prepare_pool=24,
        save_interval=25,
        eval_interval=25,
        eval_trajectories=1,
        cuda_graph=True,
    )
    if config["parameters"] != fixed:
        raise ValueError("R19 parameters differ from the release recipe")
    if config.get("validation") != dict(
        version="r19-fixed-protocol-v1", weights=[50, 40, 10], seed=1904
    ):
        raise ValueError("fixed validation protocol mismatch")
    profile = load_profile(ROOT / config["profile"])
    if profile["batch_items"] != 12 or profile["grouping"] != "source-role-v1":
        raise ValueError("R19 batch configuration differs from selected profile")
    if config["candidate_hash"] != profile["candidate_hash"]:
        raise ValueError("R19 recipe candidate drift")
    data_keys = {"train_data", "eval_data", "c6_train_data", "c6_eval_data"}
    if set(config.get("data_sha256", {})) != data_keys or any(
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
        for value in config["data_sha256"].values()
    ):
        raise ValueError("R19 requires exact data hashes")
    if set(config["deployment"]) != set(DEPLOYMENT_KEYS):
        raise ValueError("R19 deployment keys mismatch")
    from harness_rl.r19_curriculum import validate

    validate(config["difficulty"])
    patient_environment(config)
    return cast(dict[str, Any], config)


C3_PILOT_OUTPUT = "/workspace/artifacts/r19_pilot_c3_10step_scoped"


C5_PILOT_OUTPUT = "/workspace/artifacts/r19_crisis_drtulu_c5c6_20261119_scoring_v2"


C6_PILOT_OUTPUT = "/workspace/artifacts/r19_pilot_c6_rejected_transport"


def pilot_config(
    base: Mapping[str, Any],
    *,
    c3_handoff: bool = False,
    c5_handoff: bool = False,
    c6_handoff: bool = False,
) -> dict[str, Any]:
    """Derive only the authorized six-stage pilot from the frozen formal recipe."""
    output = Path(base["deployment"]["output_root"]).with_name("r19_pilot_quota_refill")
    deployment = {
        **base["deployment"],
        "output_root": str(output),
        "engine_root": "/workspace/Lyncia-o1/training/.runtime/Relax",
        "sft_checkpoint": (
            "/workspace/Lyncia-o1/training/"
            "exp/2026-09-13_sft-qwen3omni-30b-r16-crisis-16k/checkpoints"
        ),
    }
    if c3_handoff or c5_handoff or c6_handoff:
        deployment.update(
            output_root=C6_PILOT_OUTPUT
            if c6_handoff
            else C5_PILOT_OUTPUT
            if c5_handoff
            else C3_PILOT_OUTPUT,
            engine_root="/workspace/Lyncia-o1/training/.runtime/Relax",
        )
    return {
        **{k: v for k, v in base.items() if k not in ("adaptive_refill_stages", "refill_policy")},
        **({"adaptive_refill_stages": ["C5", "C6"]} if c5_handoff or c6_handoff else {}),
        **(
            {"refill_policy": {"version": "smooth-binomial-v1", "window": 3, "confidence": 0.9}}
            if c5_handoff
            else {}
        ),
        "experiment": "r19_pilot",
        "version": "r19-train/10",
        "sft_iteration": 271,
        "updates": dict(PILOT_UPDATES),
        "deployment": deployment,
        "launch_allowed": False,
        "acceptance_receipt": None,
    }


def patient_environment(config: Mapping[str, Any]) -> dict[str, str]:
    """External provider identity is part of the frozen recipe, never an ambient override."""
    patient = config.get("patient", {})
    if set(patient) != {"factory", "source_root", "source_sha256", "config"}:
        raise ValueError("R19 patient binding is required")
    if not Path(patient["source_root"]).is_absolute():
        raise ValueError("R19 patient source root must be absolute")
    if patient["factory"] != "user.providers.patient_agent_v2_pro:create_environment":
        raise ValueError("R19 requires the approved patient agent v2_pro")
    digest = patient["source_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("R19 patient source SHA256 is required")
    return {
        "HARNESS_PATIENT_FACTORY": patient["factory"],
        "HARNESS_PATIENT_SOURCE_ROOT": patient["source_root"],
        "HARNESS_PATIENT_SOURCE_SHA256": digest,
        "HARNESS_PATIENT_CONFIG": json.dumps(
            patient["config"], sort_keys=True, separators=(",", ":")
        ),
    }


def stage_environment(
    config: Mapping[str, Any],
    stage: str,
    *,
    load: str | None = None,
    resume_update: int | None = None,
) -> dict[str, str]:
    """Explicit stage environment, no hidden inherited HARNESS/C7 configuration."""
    if stage not in UPDATES:
        raise ValueError("unknown R19 curriculum stage")
    deployment = config["deployment"]
    missing = [key for key in DEPLOYMENT_KEYS if not deployment.get(key)]
    if missing:
        raise ValueError("unbound deployment paths: " + ", ".join(missing))
    if any(not Path(deployment[key]).is_absolute() for key in DEPLOYMENT_KEYS):
        raise ValueError("R19 deployment paths must be absolute")
    if stage != "C1" and not load:
        raise ValueError("later stages require the preceding checkpoint explicitly")
    if resume_update is None and stage == "C1" and load and load != deployment["sft_checkpoint"]:
        raise ValueError("R19 C1 must initialize from the configured SFT reference")
    output = Path(deployment["output_root"]) / stage
    profile_path = ROOT / config["profile"]
    profile = load_profile(profile_path)
    p = config["parameters"]
    final_interval = (
        config["updates"][stage]
        if config.get("experiment") == "r19_pilot" or stage == "C1"
        else None
    )
    formal = config.get("experiment") != "r19_pilot"
    initial_cap = formal_turn_cap(stage, resume_update + 1 if resume_update is not None else 0)
    if not formal and stage == "C5":
        initial_cap = 45
    env = dict(
        HARNESS_R19="1",
        HARNESS_R19_DR_TULU=("after-100" if formal else "1") if stage == "C6" else "0",
        HARNESS_CRISIS_API_URL=config.get("crisis_api_url", "http://127.0.0.1:3244/predict"),
        HARNESS_CRISIS_API_TIMEOUT="180",
        HARNESS_CRISIS_API_MAX_INFLIGHT="32",
        HARNESS_CRISIS_API_QPS="20",
        HARNESS_CRISIS_API_QUEUE_TIMEOUT="1800",
        HARNESS_R19_DIFFICULTY="1",
        HARNESS_R19_JOURNAL=str(output / "restricted-curriculum"),
        HARNESS_R18="1",
        HARNESS_C7="0",
        HARNESS_REWARD_MODE="r16_v5",
        HARNESS_R16_RUBRICS="v7",
        HARNESS_RISK_REQUIRED="1",
        HARNESS_EMOTION_SET="v2",
        HARNESS_TERMINATION="1",
        HARNESS_PATIENT_BACKEND="local",
        HARNESS_PATIENT_PROMPT="v2_pro",
        HARNESS_PATIENT_TRANSCRIPT="full",
        HARNESS_CURRICULUM=stage,
        HARNESS_COURSE_SESSIONS="1",
        HARNESS_MAX_TURNS=str(initial_cap),
        HARNESS_R19_FORMAL_TURNS="1" if formal else "0",
        HARNESS_READABILITY_WEIGHT="0" if stage == "C1" else "1",
        HARNESS_R16_EARLY_EMPATHY="0",
        HARNESS_R16_EARLY_RISK="1",
        HARNESS_R16_EARLY_EMOTION="1",
        HARNESS_JUDGE_BACKEND="qianfan",
        HARNESS_V6_BACKEND="qianfan",
        HARNESS_JUDGE_MODEL=profile["model"],
        HARNESS_JUDGE_WORKERS="64",
        DEEPSEEK_4_1_FLASH_MODEL_NAME=profile["model"],
        HARNESS_JUDGE_SHARED_V6_QUOTA="1",
        HARNESS_REQUEST_RETRIES="0",
        HARNESS_JUDGE_RETRIES="0",
        HARNESS_JUDGE_TRANSPORT_RETRIES="0",
        HARNESS_R19_PROFILE=str(profile_path),
        HARNESS_R19_LEDGER=str(output / "restricted-judge"),
        HARNESS_R19_CONFIG=str(DEFAULT_CONFIG),
        HARNESS_R19_CONFIG_HASH=fingerprint(config),
        HARNESS_V6_QUOTA_RPM=str(profile["rpm"]),
        HARNESS_V6_QUOTA_TPM=str(profile["tpm"]),
        HARNESS_R18_ADMISSION_DIR=str(output / "admissions"),
        HARNESS_EPISODE_DIR=str(output / "episodes"),
        HARNESS_R19_STATE_ROOT=deployment["state_root"],
        HARNESS_PSYCHEVAL_DATA_DIR=deployment["psycheval_data"],
        HARNESS_DIR=str(ROOT),
        RELAX_DIR=deployment["engine_root"],
        RELAX_ENV_PREFIX=deployment["environment_prefix"],
        MODEL_DIR=deployment["model_root"],
        HARNESS_R19_REFERENCE_STEP=str(config["sft_iteration"]),
        SFT_CKPT=deployment["sft_checkpoint"],
        REF_CKPT=deployment["sft_checkpoint"],
        LOAD_CKPT=load or deployment["sft_checkpoint"],
        RESUME="1",
        R16_RESUME_FULL_STATE="0",
        R16_START_ROLLOUT_ID="0",
        PROMPT_DATA=deployment["c6_train_data" if stage == "C6" else "train_data"],
        EVAL_PROMPT_DATA=deployment["c6_eval_data" if stage == "C6" else "eval_data"],
        EXP_HOME=str(output),
        EXP_DIR=str(output),
        NUM_ROLLOUT=str(config["updates"][stage]),
        ROLLOUT_BATCH_SIZE=str(p["rollout_groups"]),
        OVER_SAMPLING_BATCH_SIZE=str(p["oversampling_groups"]),
        GLOBAL_BATCH_SIZE=str(p["global_batch"]),
        NUM_GPUS_TOTAL="48",
        MAX_TOKENS_PER_GPU="32768",
        R16_INPUT_TOKEN_LIMIT="32768",
        AGENTIC_PREPARE_POOL_SIZE=str(p["prepare_pool"]),
        LR=str(p["lr"]),
        KL_LOSS_COEF=str(p["kl_loss_coef"]),
        SAVE_INTERVAL=str(final_interval or p["save_interval"]),
        EVAL_INTERVAL=str(final_interval or p["eval_interval"]),
        EVAL_SAMPLES_PER_PROMPT=str(p["eval_trajectories"]),
        R16_CUDA_GRAPH_REQUIRED="1",
        PATIENT_ENABLE_CUDA_GRAPH="1",
        ROLLOUT_MAX_RESPONSE_LEN="20480",
        HARNESS_MAX_TOKENS="1024",
        MODEL_NAME="r19-" + stage,
        HARNESS_SKIP_DOTENV="1",
    )
    env.update(patient_environment(config))
    if stage == "C1" and resume_update is None:
        env["HARNESS_R19_INITIAL_STEP"] = str(config["sft_iteration"])
    if stage != "C1" and resume_update is None:
        from harness_rl.r19_recovery import preceding_checkpoint

        _, initial_step = preceding_checkpoint(config, stage, Path(env["LOAD_CKPT"]))
        env["HARNESS_R19_INITIAL_STEP"] = str(initial_step)
    if resume_update is not None:
        from harness_rl.r19_journal import Journal
        from harness_rl.r19_recovery import verify_checkpoint, verify_initial_checkpoint

        if type(resume_update) is not int or not -1 <= resume_update < config["updates"][stage] - 1:
            raise ValueError("resume update outside unfinished stage")
        if not load:
            raise ValueError("same-stage resume requires an explicit checkpoint")
        if not Path(env["HARNESS_R19_JOURNAL"]).is_dir():
            raise ValueError("same-stage recovery journal missing")
        store = Journal(Path(env["HARNESS_R19_JOURNAL"]))
        if resume_update >= 0:
            if Path(load).resolve() != (output / "checkpoints").resolve():
                if config.get("experiment") == "r19_local":
                    raise ValueError("local resume requires this stage's checkpoint directory")
                if resume_update == 149:
                    from harness_rl.r19_handoff150 import verify_origin
                else:
                    from harness_rl.r19_handoff125 import verify_origin

                verify_origin(store, config, Path(load), resume_update)
            verify_checkpoint(store, Path(load), resume_update)
        else:
            initial = verify_initial_checkpoint(store, Path(load))
            env["HARNESS_R19_INITIAL_STEP"] = str(initial["iteration"])
        manifest = store.read("run_manifest.json")
        from harness_rl.r19_curriculum import digest

        if manifest["config_hash"] != digest(config) or manifest["stage"] != stage:
            raise ValueError("resume recipe differs from original run")
        env.update(
            R16_RESUME_FULL_STATE="1" if resume_update >= 0 else "0",
            R16_START_ROLLOUT_ID=str(resume_update + 1),
            HARNESS_R19_RESUME_UPDATE=str(resume_update),
        )
    if config.get("experiment") == "r19_c6_no_drtulu":
        from harness_rl.r19_c6_ablation import recipe, phase_limits

        if stage != "C6" or resume_update is None or config != recipe():
            raise ValueError("invalid C6 ablation configuration")
        target, interval = phase_limits(resume_update)
        env.update(
            HARNESS_R19_DR_TULU="0",
            NUM_ROLLOUT=str(target),
            SAVE_INTERVAL=str(interval),
            EVAL_INTERVAL=str(interval),
        )
    if config.get("experiment") == "r19_c6_drtulu_s299":
        from harness_rl.r19_c6_ablation import FRESH_OUTPUT, RECOVERY_OUTPUT, RESTART_OUTPUT, recipe

        restart = config["deployment"]["output_root"] == str(RESTART_OUTPUT)
        fresh = restart or config["deployment"]["output_root"] == str(FRESH_OUTPUT)
        recovery = config["deployment"]["output_root"] == str(RECOVERY_OUTPUT)
        start = 224 if recovery else 199
        if (
            stage != "C6"
            or resume_update is None
            or resume_update < start
            or config != recipe(continuation=True, recovery=recovery, fresh=fresh, restart=restart)
        ):
            raise ValueError("invalid S199 continuation")
        if resume_update < start + 2:
            env.update(NUM_ROLLOUT=str(resume_update + 2), SAVE_INTERVAL="1", EVAL_INTERVAL="1")
    return env


def check_launch(config: Mapping[str, Any], env: Mapping[str, str]) -> None:
    """Validate a deployment before shell or Ray side effects."""
    if config.get("experiment") == "r19_local":
        check_deployment(config, env)
        return
    if config.get("experiment") == "r19_pilot":
        if config != pilot_config(
            load_config(),
            c3_handoff=config["deployment"]["output_root"] == C3_PILOT_OUTPUT,
            c5_handoff=config["deployment"]["output_root"] == C5_PILOT_OUTPUT,
            c6_handoff=config["deployment"]["output_root"] == C6_PILOT_OUTPUT,
        ):
            raise ValueError("R19 pilot configuration drift")
    elif config.get("experiment") == "r19_c6_drtulu_s299" and int(
        env["HARNESS_R19_RESUME_UPDATE"]
    ) in (199, 200, 224, 225):
        from harness_rl.r19_c6_ablation import FRESH_OUTPUT, RECOVERY_OUTPUT, RESTART_OUTPUT, recipe

        resume = int(env["HARNESS_R19_RESUME_UPDATE"])
        restart = config["deployment"]["output_root"] == str(RESTART_OUTPUT)
        fresh = restart or config["deployment"]["output_root"] == str(FRESH_OUTPUT)
        recovery = config["deployment"]["output_root"] == str(RECOVERY_OUTPUT)
        if not recovery and resume >= 224:
            check_formal_receipt(config, env)
        elif (
            config != recipe(continuation=True, recovery=recovery, fresh=fresh, restart=restart)
            or resume not in ((224, 225) if recovery else (199, 200))
            or env["HARNESS_R19_DR_TULU"] != "after-100"
            or (env["NUM_ROLLOUT"], env["SAVE_INTERVAL"], env["EVAL_INTERVAL"])
            != (str(resume + 2), "1", "1")
        ):
            raise ValueError("unbound C6 continuation acceptance")
    elif (
        config.get("experiment") == "r19_c6_no_drtulu"
        and int(env["HARNESS_R19_RESUME_UPDATE"]) < 101
    ):
        from harness_rl.r19_c6_ablation import recipe, phase_limits

        target, interval = phase_limits(int(env["HARNESS_R19_RESUME_UPDATE"]))
        if (
            config != recipe()
            or env["HARNESS_R19_DR_TULU"] != "0"
            or (env["NUM_ROLLOUT"], env["SAVE_INTERVAL"], env["EVAL_INTERVAL"])
            != (str(target), str(interval), str(interval))
        ):
            raise ValueError("unbound counted GPU acceptance")
    else:
        check_formal_receipt(config, env)
    if config.get("experiment") == "r19_c6_drtulu_s299":
        from harness_rl.r19_recovery import check_future_evaluations

        check_future_evaluations(
            Path(env["HARNESS_R19_JOURNAL"]), int(env["HARNESS_R19_RESUME_UPDATE"])
        )
    check_deployment(config, env)


def check_formal_receipt(config: Mapping[str, Any], env: Mapping[str, str]) -> None:
    if config["launch_allowed"] is not True:
        raise ValueError(
            "Archived formal run requires its original receipts. Use harness_rl.r19_local for new runs."
        )
    # Current artifact never asserts calibration/acceptance; future release must supply receipts.
    if not config.get("acceptance_receipt"):
        raise ValueError("R19 requires an acceptance receipt bound to this configuration")
    receipt = json.loads(Path(config["acceptance_receipt"]).read_text())
    profile = load_profile(Path(env["HARNESS_R19_PROFILE"]))
    from harness_rl.reward.r19_runtime import implementation_hash

    identity = {
        k: v for k, v in config.items() if k not in ("launch_allowed", "acceptance_receipt")
    }
    if (
        receipt.get("implementation_hash") != implementation_hash()
        or receipt.get("config_hash") != fingerprint(identity)
        or receipt.get("profile_hash") != fingerprint(profile)
        or any(receipt.get(key) is not True for key in ("authorized", "l2_passed", "l3_passed"))
    ):
        raise ValueError("R19 acceptance receipt mismatch or incomplete acceptance")


def check_deployment(config: Mapping[str, Any], env: Mapping[str, str]) -> None:
    from harness_rl.env.factory import resolve_factory

    resolve_factory(env)
    from harness_rl.r19_engine import verify_provider

    verify_provider(Path(config["deployment"]["engine_root"]) / "r19-provider.json")
    if env["HARNESS_CURRICULUM"] != "C1" and "HARNESS_R19_RESUME_UPDATE" not in env:
        from harness_rl.r19_recovery import verify_preceding_checkpoint

        verify_preceding_checkpoint(config, env["HARNESS_CURRICULUM"], Path(env["LOAD_CKPT"]))
    for key in DEPLOYMENT_KEYS:
        if key != "output_root" and not Path(config["deployment"][key]).exists():
            raise ValueError("R19 deployment input missing: " + key)
    for key, digest in config["data_sha256"].items():
        path = Path(config["deployment"][key])
        if config.get("experiment") == "r19_local":
            from harness_rl.r19_local import input_digest

            actual = input_digest(path, config["deployment"], c6=key.startswith("c6_"))
        else:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError("R19 training data drift: " + key)
    checkpoint = Path(config["deployment"]["sft_checkpoint"])
    iteration = config["sft_iteration"]
    marker = checkpoint / "latest_checkpointed_iteration.txt"
    if (
        not marker.is_file()
        or marker.read_text().strip() != str(iteration)
        or not (checkpoint / f"iter_{iteration:07d}").is_dir()
    ):
        raise ValueError(f"R19 requires an SFT checkpoint root pinned to iter_{iteration:07d}")
    if Path(env["EXP_HOME"]).exists() and "HARNESS_R19_RESUME_UPDATE" not in env:
        raise ValueError("R19 stage output already exists; explicit recovery review required")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=tuple(UPDATES), default="C1")
    parser.add_argument("--load", help="preceding-stage checkpoint, never the KL reference")
    parser.add_argument(
        "--resume-update",
        type=int,
        help="saved rollout ID; -1 replays original initialization before the first stage checkpoint",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--check-launch", action="store_true")
    mode.add_argument("--check-shell", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)

    if (
        not args.launch
        and not args.check_launch
        and not args.check_shell
        and any(not v for v in config["deployment"].values())
    ):
        print(
            json.dumps(
                dict(
                    status="deployment_unbound",
                    config=config,
                    total_updates=sum(config["updates"].values()),
                ),
                indent=2,
            )
        )
        return
    env = stage_environment(config, args.stage, load=args.load, resume_update=args.resume_update)
    env["HARNESS_R19_CONFIG"] = str(args.config.resolve())
    if args.launch or args.check_launch or args.check_shell:
        check_launch(config, env)
        if args.check_shell:
            for key, value in env.items():
                if key != "HARNESS_R19_CONFIG" and os.environ.get(key) != value:
                    raise ValueError("R19 shell environment drift: " + key)
    if args.launch or args.check_launch:
        inherited = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("HARNESS_", "R16_", "R18_", "R19_", "C5_", "C6_", "COUNSELOR_"))
        }
        # Service endpoints and host allocation are deployment inputs, never guessed.
        for key in (
            "HARNESS_PATIENT_ENDPOINTS",
            "HARNESS_V6_QUOTA_HOSTS",
            "HARNESS_V6_QUOTA_DIR",
        ):
            if not os.environ.get(key):
                raise ValueError("missing explicit service setting: " + key)
            inherited[key] = os.environ[key]
        env_file = Path(os.environ.get("HARNESS_V6_ENV_FILE", ROOT / ".env"))
        if not env_file.is_absolute() or not env_file.is_file():
            raise ValueError("set HARNESS_V6_ENV_FILE to an absolute shared file")
        inherited["HARNESS_V6_ENV_FILE"] = str(env_file)
        if not Path(inherited["HARNESS_V6_QUOTA_DIR"]).is_absolute():
            raise ValueError("HARNESS_V6_QUOTA_DIR must be absolute")
        from harness_rl.reward.v6_cloud import settings, judge_base_url

        model, _ = settings()
        judge_base_url()
        if model != env["HARNESS_JUDGE_MODEL"]:
            raise ValueError("judge model differs from the selected profile")
        if args.check_launch:
            print(json.dumps({"status": "deployment_checked", "stage": args.stage}))
            return
        subprocess.run(
            ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
            env={**inherited, **env},
            cwd=ROOT,
            check=True,
            timeout=7 * 24 * 3600,
        )
    elif not args.check_shell:
        print(
            json.dumps(
                dict(
                    status="dry_run", environment=env, total_updates=sum(config["updates"].values())
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
