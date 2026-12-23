"""Eight-node launch of explicit formal or bounded acceptance runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from typing import Any, Callable, cast

from harness_rl.r19_train import (
    DEFAULT_CONFIG,
    ROOT,
    check_deployment,
    check_launch,
    load_config,
    stage_environment,
)
from harness_rl.util.atomic_io import atomic_write_json

WANDB_ENTITY = os.environ.get("COUNSEL_WANDB_ENTITY", "counsel-o1")
WANDB_USERNAME = os.environ.get("COUNSEL_WANDB_USERNAME", "")

CREDS = "/workspace/Counsel-o1/training/.env"
HERE = ROOT / "exp/2026-11-20_r19-formal"
R18 = runpy.run_path(str(ROOT / "exp/2026-10-14_r18-train/scripts/launch.py"))


def verify_source(expected: str) -> None:
    """Only deploy a clean, exact locally committed native candidate."""

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True, timeout=30
        ).strip()

    if git("rev-parse", "HEAD") != expected or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("native candidate is dirty or has the wrong revision")
    shadows = git(
        "ls-files", "--others", "--exclude-standard", "--", "harness_rl", "scripts", "recipes"
    )
    if any(not Path(name).name.startswith("._") for name in shadows.splitlines()):
        raise ValueError("unbound executable source in candidate checkout")


def wandb_settings() -> tuple[dict[str, str], dict[str, Any]]:
    """Probe credentials privately in this container; never expose keys or proxy URLs."""
    reader = runpy.run_path(str(ROOT / "bin/wandb_config_env.py"))["read_settings"]
    configured = reader(CREDS, extra_keys=("WANDB_HTTPS_PROXY", "WANDB_HTTP_PROXY"))
    if configured["WANDB_ENTITY"] != WANDB_ENTITY:
        raise ValueError("configured W&B entity differs from " + WANDB_ENTITY)
    if (
        configured.get("WANDB_BASE_URL", "https://api.wandb.ai").rstrip("/")
        != "https://api.wandb.ai"
    ):
        raise ValueError("unexpected W&B endpoint")
    base = dict(WANDB_ENTITY=WANDB_ENTITY, WANDB_PROJECT="counselor-harness-rl")
    env = {**os.environ, **configured, **base, "WANDB_MODE": "online"}
    for key in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    proxies = {}
    for protocol in ("HTTP", "HTTPS"):
        value = configured.get("WANDB_" + protocol + "_PROXY")
        if value:
            proxies["WANDB_" + protocol + "_PROXY"] = value
            env[protocol + "_PROXY"] = value
            env[protocol.lower() + "_proxy"] = value
    code = (
        "import wandb; api=wandb.Api(timeout=20); "
        f"assert api.viewer.username == {WANDB_USERNAME!r}; "
        f"run=wandb.init(entity={WANDB_ENTITY!r},project='counselor-harness-rl',"
        "job_type='connectivity',name='r19-formal-connectivity',"
        "settings=wandb.Settings(init_timeout=30)); "
        f"assert run.entity == {WANDB_ENTITY!r}; run.finish(); print('identity_and_run_ok')"
    )
    try:
        probe = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=75
        )
        reachable = probe.returncode == 0 and "identity_and_run_ok" in probe.stdout
    except subprocess.TimeoutExpired:
        reachable = False
    if reachable:
        base.update(WANDB_MODE="online", WANDB_API_KEY=configured["WANDB_API_KEY"], **proxies)
    else:
        base["WANDB_MODE"] = "offline"
    return base, {
        "entity": base["WANDB_ENTITY"],
        "mode": base["WANDB_MODE"],
        "run_probe_passed": reachable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "acceptance",
            "c4-acceptance",
            "c5-acceptance",
            "refill-acceptance",
            "generation-probe",
            "formal",
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--start-stage", choices=[f"C{i}" for i in range(1, 7)], default="C1")
    parser.add_argument("--load", type=Path, help="explicit same-stage checkpoint root")
    parser.add_argument("--resume-update", type=int, help="latest complete same-stage rollout ID")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if (args.load is None) != (args.resume_update is None):
        parser.error("same-stage recovery requires both --load and --resume-update")
    if args.resume_update is not None and args.mode != "formal":
        parser.error("explicit same-stage recovery is only supported in formal mode")
    verify_source(args.expected_sha)
    if args.mode == "refill-acceptance":
        from harness_rl.r19_refill_handoff import validate_config

        if args.start_stage != "C5" or args.config == DEFAULT_CONFIG:
            parser.error("refill acceptance requires its prepared C5 configuration")
        config = load_config(args.config)
        validate_config(config, acceptance=True)
    elif args.mode != "formal":
        from harness_rl.r19_acceptance import acceptance_config

        stage = {"c4-acceptance": "C4", "c5-acceptance": "C5"}.get(args.mode, "C1")
        if args.config != DEFAULT_CONFIG or args.start_stage != stage:
            parser.error("acceptance uses the exact default candidate and its designated stage")
        config = acceptance_config(stage)
        if args.mode == "generation-probe":
            from harness_rl.r19_generation_probe import config as probe_config

            config = probe_config()
    else:
        config = load_config(args.config)
    output = Path(config["deployment"]["output_root"])
    previous = int(args.start_stage[1:]) - 1
    load = str(output / f"C{previous}/checkpoints") if previous else None
    resume = None
    if args.resume_update is not None:
        if args.load.resolve() != (output / args.start_stage / "checkpoints").resolve():
            from harness_rl.r19_handoff150 import PARENT as HANDOFF150, destination

            if (
                args.start_stage != "C4"
                or args.resume_update != 149
                or args.load.resolve() != HANDOFF150 / "checkpoints"
                or output != destination(config)
            ):
                parser.error(
                    "same-stage recovery requires this stage or the identified C4-150 origin"
                )
        load, resume = str(args.load.resolve()), args.resume_update
    elif (
        args.mode == "formal"
        and args.start_stage == "C4"
        and output.name.startswith("r19_c4_handoff125_")
    ):
        from harness_rl.r19_handoff125 import PARENT, destination

        if output != destination(released=True):
            raise ValueError("formal C4 handoff requires the released child output")
        load, resume = str(PARENT / "checkpoints"), 124
    if args.mode == "c4-acceptance":
        from harness_rl.r19_handoff125 import PARENT

        load, resume = str(PARENT / "checkpoints"), 124
    if args.mode == "c5-acceptance":
        load, resume = str(output / "C5/checkpoints"), 124
    if args.mode == "refill-acceptance":
        load = str(output / "C5/checkpoints")
        resume = validate_config(config, acceptance=True)
    stage_env = stage_environment(config, args.start_stage, load=load, resume_update=resume)
    (check_deployment if args.mode != "formal" else check_launch)(config, stage_env)
    os.environ["HARNESS_V6_ENV_FILE"] = CREDS
    from harness_rl.reward.v6_cloud import settings

    profile = json.loads(Path(stage_env["HARNESS_R19_PROFILE"]).read_text())
    read_judge = cast(Callable[[], tuple[Any, ...]], settings)
    if read_judge()[0] != profile["model"]:
        raise ValueError("judge configuration differs from frozen profile")
    from harness_rl.reward.crisis_api import _post, parse_response

    post_crisis = cast(Callable[[str, str, int], Any], _post)
    parse_crisis = cast(Callable[[Any], dict[str, Any]], parse_response)
    parse_crisis(
        post_crisis(stage_env["HARNESS_CRISIS_API_URL"], "今天工作有些压力，希望能慢慢调整。", 180)
    )
    if args.preflight:
        print(json.dumps({"preflight": "passed", "mode": args.mode, "sha": args.expected_sha}))
        return
    rank, role = R18["topology"](os.environ)
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0 and args.mode not in (
        "formal",
        "c4-acceptance",
        "c5-acceptance",
        "refill-acceptance",
    ):
        with (output / "recipe.json").open("x") as stream:
            json.dump(config, stream, indent=2)
    # Synchronize before choosing W&B so every node uses the head's observed mode.
    R18["rendezvous"](os.environ, rank, home=output)
    rdv = Path(os.environ["RDV_DIR"])
    wandb_file = rdv / "wandb-check.json"
    if rank == 0:
        wandb_env, evidence = wandb_settings()
        atomic_write_json(wandb_file, evidence)
    else:
        deadline = time.monotonic() + 100
        while not wandb_file.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("W&B mode selection timed out")
            time.sleep(1)
        evidence = json.loads(wandb_file.read_text())
        wandb_env = dict(
            WANDB_MODE=evidence["mode"],
            WANDB_ENTITY=evidence["entity"],
            WANDB_PROJECT="counselor-harness-rl",
        )
        if evidence["mode"] == "online":
            reader = runpy.run_path(str(ROOT / "bin/wandb_config_env.py"))["read_settings"]
            values = reader(CREDS, extra_keys=("WANDB_HTTP_PROXY", "WANDB_HTTPS_PROXY"))
            wandb_env.update(
                {
                    k: v
                    for k, v in values.items()
                    if k in ("WANDB_API_KEY", "WANDB_HTTP_PROXY", "WANDB_HTTPS_PROXY")
                }
            )
    quota_hosts = os.environ["HARNESS_V6_QUOTA_HOSTS"]
    for key in list(os.environ):
        if key.startswith(
            ("HARNESS_", "R16_", "R17_", "R18_", "R19_", "C5_", "C6_", "COUNSELOR_", "WANDB_")
        ) or key in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "http_proxy",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "RAY_NO_WAIT",
            "LAUNCH_PROBE",
        ):
            del os.environ[key]
    os.environ.update(
        **wandb_env,
        HARNESS_DIR=str(ROOT),
        RELAX_DIR=stage_env["RELAX_DIR"],
        RELAX_ENV_PREFIX=stage_env["RELAX_ENV_PREFIX"],
        MODEL_DIR=stage_env["MODEL_DIR"],
        SFT_CKPT=stage_env["SFT_CKPT"],
        EXP_HOME=str(output),
        RUN_SCRIPT=str(HERE / "stages.sh"),
        R19_RUN_MODE=args.mode,
        R19_RUN_CONFIG=str(args.config.resolve()),
        R19_START_STAGE=args.start_stage,
        R19_HANDOFF125_LOAD=load if resume == 124 else "",
        R19_RESUME_LOAD=load if args.resume_update is not None else "",
        R19_RESUME_UPDATE=str(resume) if args.resume_update is not None else "",
        HARNESS_V6_ENV_FILE=CREDS,
        HARNESS_SKIP_DOTENV="1",
        HARNESS_EMOTION_EXTRACTOR_MODE="shared",
        PATIENT_ENABLE_CUDA_GRAPH="1",
        PATIENT_JSON_MODEL_OVERRIDE_ARGS='{"eos_token_id":[248044,248046]}',
        N_TRAIN="6",
        N_PATIENT="2",
        N_EMOTION="0",
        NUM_GPUS="8",
        PATIENT_MODEL=str(Path(stage_env["MODEL_DIR"]) / "Qwen3.5-9B"),
        WANDB_RUN_NAME="r19-formal-" + args.mode,
        WANDB_RUN_GROUP=output.name,
        WANDB_DIR=str(output),
        HARNESS_V6_QUOTA_DIR="/dev/shm",
        HARNESS_V6_QUOTA_HOSTS=quota_hosts,
        HARNESS_V6_QUOTA_RPM=str(profile["rpm"]),
        HARNESS_V6_QUOTA_TPM=str(profile["tpm"]),
        ROLE=role,
        RANK=str(rank),
        WORLD_SIZE="8",
    )
    print(
        json.dumps({"mode": args.mode, "rank": rank, "wandb": evidence, "output": str(output)}),
        flush=True,
    )
    os.execve("/bin/bash", ["bash", str(R18["BOOTSTRAP"])], os.environ)


if __name__ == "__main__":
    main()
