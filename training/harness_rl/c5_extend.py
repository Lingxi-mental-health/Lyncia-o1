"""Isolated, full-state C5 update-100 -> update-300 continuation."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil

from harness_rl import curriculum_control as control
from harness_rl.c6_revalidate import read, sha, verify_manifest
from harness_rl.c6_revalidate_launch import ROOT, HOME, load_launcher, source_agent_env
from harness_rl.c6_revalidate_launch import (
    build_env as evaluation_env,
    quota_directory as quota_directory,
)

ENV = "C5_EXTENSION_DIR"


def build_env(manifest, inherited, defaults):
    env = evaluation_env(manifest, inherited, defaults)
    env.pop("R18_C6_REVALIDATE_DIR", None)
    env.update(
        {
            ENV: manifest["output"],
            "NUM_ROLLOUT": "300",
            "R16_START_ROLLOUT_ID": "100",
            "R16_RESUME_FULL_STATE": "1",
            "R16_EARLY_STOP_ENABLED": "0",
            "STAGES": "C5",
            "R16_STAGE_POLICY_FILE": str(Path(manifest["output"]) / "stage_policy.json"),
            "MODEL_NAME": "r18-C5-extend100to300",
            "WANDB_MODE": "online",
            "R16_WANDB_ENV_FILE": defaults.get(
                "R16_WANDB_ENV_FILE",
                "/workspace/Counsel-o1/training/.env",
            ),
            "WANDB_RUN_GROUP": "r18-c5-extension",
            "RUN_SCRIPT": str(HOME / "scripts/run_c5_extension.sh"),
        }
    )
    return env


def validate_source(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    formal = source.parents[1]
    if output == formal or formal in output.parents or output in formal.parents:
        raise ValueError("Extension must be separate from formal run")
    policy, config = read(source / "stage_policy.json"), read(source / "resolved_config.json")
    if (
        policy["stage"] != "C5"
        or policy.get("evaluation_mode") != "fixed_budget"
        or policy["settings"]["enabled"]
        or policy["settings"]["valid_rate"] != 0.98
        or policy["settings"]["max_updates"] != 100
        or len(policy["expected"]) != 261
    ):
        raise ValueError("Require C5 update-100 original fixed-budget 261-row policy")
    checkpoint = source / "checkpoints"
    if (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() != "99":
        raise ValueError("Source must point to iteration99")
    state = read(policy["state_path"])
    if state["last_updates"] != 100 or state["signature"] != policy["signature"]:
        raise ValueError("Source validation state must match update100")
    rows = [
        json.loads(x)
        for x in Path(config["EVAL_PROMPT_DATA"]).read_text().splitlines()
        if x.strip()
    ]
    if Counter(control.identity(r["metadata"]) for r in rows) != Counter(
        map(tuple, policy["expected"])
    ):
        raise ValueError("Validation identities changed")
    shards = list((checkpoint / "iter_0000099").glob("*.distcp"))
    if len(shards) != 48 or any(f.stat().st_size == 0 for f in shards):
        raise ValueError("Require48 nonempty shards")
    required = [
        source / "stage_policy.json",
        source / "resolved_config.json",
        checkpoint / "latest_checkpointed_iteration.txt",
        checkpoint / "iter_0000099/common.pt",
        checkpoint / "iter_0000099/.metadata",
        checkpoint / "dataset/global_dataset_state_dict_99.pt",
        Path(config["PROMPT_DATA"]),
        Path(config["EVAL_PROMPT_DATA"]),
        Path(policy["state_path"]),
        formal / "curriculum_state.json",
    ]
    required.extend(
        p
        for p in (ROOT / "harness_rl").rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".yaml", ".txt")
    )
    required.extend(
        [
            ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh",
            HOME / "scripts/run_c5_extension.sh",
            HOME / "scripts/launch.py",
            HOME / "scripts/curriculum.py",
            load_launcher().BOOTSTRAP,
        ]
    )
    return dict(
        source=str(source),
        output=str(output),
        iteration=99,
        start_updates=100,
        additional_updates=200,
        target_updates=300,
        expected=261,
        valid_rate=0.98,
        agent_env=source_agent_env(source, "C5"),
        hashes={str(p): sha(p) for p in required},
        shards={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in shards},
    )


def prepare(source, output):
    m = validate_source(source, output)
    output = Path(m["output"])
    output.mkdir(parents=True, exist_ok=False)
    original = read(Path(m["source"]) / "stage_policy.json")
    shutil.copyfile(original["state_path"], output / "early_stop_state.json")
    env = build_env(m, {}, load_launcher().configure())
    settings = deepcopy(original["settings"])
    settings["max_updates"] = 300
    policy_env = dict(env)
    # The original driver freezes policy before the shared shell injects the
    # patient served-name into agent-env. Preserve that signature convention;
    # the runtime still uses the exact original agent model name.
    policy_env.pop("HARNESS_PATIENT_MODEL", None)
    policy = control.prepare("C5", output, output, policy_env, settings, 100, 100)
    if policy["signature"] != original["signature"] or policy["expected"] != original["expected"]:
        raise ValueError("Original scoring identity not preserved")
    m["hashes"][str(output / "stage_policy.json")] = sha(output / "stage_policy.json")
    control.atomic_json(output / "manifest.json", m)
    public = {k: v for k, v in env.items() if not any(x in k for x in ("KEY", "SECRET", "TOKEN"))}
    control.atomic_json(output / "resolved_config.json", public)
    return m


def verify_runtime(env):
    m = verify_manifest(env[ENV])
    expected = build_env(m, env, {})
    for key in (
        "LOAD_CKPT",
        "EXP_HOME",
        "EXP_DIR",
        "NUM_ROLLOUT",
        "R16_START_ROLLOUT_ID",
        "R16_RESUME_FULL_STATE",
        "R16_STAGE_POLICY_FILE",
        "HARNESS_CURRICULUM",
        "HARNESS_V6_QUOTA_DIR",
        "STAGES",
        "SAVE_INTERVAL",
        "EVAL_INTERVAL",
    ):
        if env.get(key) != expected[key]:
            raise ValueError("Unsafe extension environment: " + key)
    if env.get("R18_C6_REVALIDATE_DIR"):
        raise ValueError("Evaluation-only environment inherited")
    p = read(env["R16_STAGE_POLICY_FILE"])
    original = read(Path(m["source"]) / "stage_policy.json")
    expected_policy = deepcopy(original)
    expected_policy.update(
        state_path=str(Path(m["output"]) / "early_stop_state.json"),
        checkpoint=str(Path(m["output"]) / "checkpoints"),
        completed_before_attempt=100,
        start_rollout_id=100,
    )
    expected_policy["settings"]["max_updates"] = 300
    if p != expected_policy:
        raise ValueError("Only budget and isolated paths may change in C5 policy")
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "launch", "run-head"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.prepare:
        if not args.source or not args.output:
            parser.error("prepare requires source and output")
        m = prepare(args.source, args.output)
        print(
            json.dumps({k: v for k, v in m.items() if k not in ("hashes", "shards", "agent_env")})
        )
        return
    output = args.output or os.environ.get(ENV, "")
    if not re.fullmatch(r"/workspace/[A-Za-z0-9_./-]+", output):
        raise ValueError("Execution output must be under /workspace")
    m = verify_manifest(output)
    launcher = load_launcher()
    env = build_env(m, os.environ if args.run_head else {}, launcher.configure())
    launcher.load_wandb_settings(env)
    env["WANDB_RUN_GROUP"] = "r18-c5-extension"
    env.pop("R16_WANDB_ENV_FILE", None)
    verify_runtime(env)
    if args.run_head:
        with (Path(output) / "head_started.json").open("x") as f:
            json.dump(dict(start=100, target=300), f)
        os.chdir(ROOT)
        os.execve("/bin/bash", ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")], env)
    if (Path(output) / "head_started.json").exists():
        raise FileExistsError("Extension already launched; no automatic restart")
    rank, role = launcher.topology(env)
    launcher.check_relax_recovery(env)
    from harness_rl.c5_quota_gate import check_nodes

    check_nodes(output, rank)
    launcher.HOME = Path(output)
    launcher.rendezvous(env, rank)
    env.update(ROLE=role, RANK=str(rank), WORLD_SIZE="8")
    verify_runtime(env)
    os.chdir(ROOT)
    os.execve("/bin/bash", ["bash", str(launcher.BOOTSTRAP)], env)


if __name__ == "__main__":
    main()
