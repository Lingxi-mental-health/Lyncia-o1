"""Isolated C6 update-75 evaluation. Never promote curriculum or train/save."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ENV = "R18_C6_REVALIDATE_DIR"
ITERATION = 74


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_source(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    formal = source.parents[1]
    if output == formal or formal in output.parents or output in formal.parents:
        raise ValueError("Output must be separate from the formal run")
    policy = read(source / "stage_policy.json")
    config = read(source / "resolved_config.json")
    if (
        policy["stage"] != "C6"
        or policy.get("evaluation_mode") != "fixed_budget"
        or policy["settings"]["valid_rate"] != 0.98
        or policy["settings"]["enabled"]
        or policy["settings"]["max_updates"] != 100
        or len(policy["expected"]) != 198
    ):
        raise ValueError("Require original C6 fixed-budget 198-row policy with 98% validity")
    if config.get("HARNESS_R18") != "1" or config.get("HARNESS_MAX_TURNS") != "45":
        raise ValueError("Require original R18 45-turn config")
    ckpt = source / "checkpoints"
    if (ckpt / "latest_checkpointed_iteration.txt").read_text().strip() != "74":
        raise ValueError("Source marker must still point to iteration 74")
    required = [
        source / "stage_policy.json",
        source / "resolved_config.json",
        ckpt / "latest_checkpointed_iteration.txt",
        ckpt / "iter_0000074/common.pt",
        ckpt / "iter_0000074/.metadata",
        ckpt / "dataset/global_dataset_state_dict_74.pt",
        Path(config["EVAL_PROMPT_DATA"]),
    ]
    shards = list((ckpt / "iter_0000074").glob("*.distcp"))
    if len(shards) != 48 or any(f.stat().st_size == 0 for f in shards):
        raise ValueError("Require 48 nonempty checkpoint shards")
    from collections import Counter
    from harness_rl.curriculum_control import identity

    rows = [json.loads(line) for line in Path(config["EVAL_PROMPT_DATA"]).read_text().splitlines()]
    if Counter(identity(r["metadata"]) for r in rows) != Counter(map(tuple, policy["expected"])):
        raise ValueError("Validation input differs from frozen expected identities")
    # Freeze small provenance artifacts; large weights are stat-fingerprinted.
    for path in (formal / "curriculum_state.json", source.parent / "early_stop_state.json"):
        if path.exists():
            required.append(path)
    return dict(
        source=str(source),
        output=str(output),
        iteration=74,
        updates=75,
        expected=198,
        valid_rate=0.98,
        optimizer_updates=0,
        hashes={str(f): sha(f) for f in required},
        shards={str(f): [f.stat().st_size, f.stat().st_mtime_ns] for f in shards},
    )


def verify_manifest(directory):
    m = read(Path(directory) / "manifest.json")
    if str(Path(directory).resolve()) != m["output"]:
        raise ValueError("Manifest/output mismatch")
    for path, digest in m["hashes"].items():
        if sha(path) != digest:
            raise ValueError("Source changed: " + path)
    for path, stat in m["shards"].items():
        f = Path(path)
        if [f.stat().st_size, f.stat().st_mtime_ns] != stat:
            raise ValueError("Checkpoint shard changed: " + path)
    return m


def forbid(*args, **kwargs):
    raise RuntimeError(
        "Independent C6 validation forbids training, checkpoint saves and train cursor operations"
    )


def guard_backend(cls):
    for name in ("train", "train_actor", "save_model"):
        if not hasattr(cls, name):
            raise RuntimeError("Unsupported Relax backend: " + name)
        setattr(cls, name, forbid)


def install_backend_guard():
    if os.environ.get(ENV):
        from relax.backends.megatron.actor import MegatronTrainRayActor

        guard_backend(MegatronTrainRayActor)


def guard_manager(cls):
    for name in ("generate", "save", "load"):
        if not hasattr(cls, name):
            raise RuntimeError("Unsupported Relax rollout manager: " + name)
        setattr(cls, name, forbid)


def install_manager_guard():
    if os.environ.get(ENV):
        from relax.distributed.ray.rollout import RolloutManager

        guard_manager(
            RolloutManager.__ray_metadata__.modified_class
            if hasattr(RolloutManager, "__ray_metadata__")
            else RolloutManager
        )


def validate_args(args, manifest):
    from harness_rl.curriculum_runtime import validate

    validate(args)
    if (
        args.start_rollout_id != 75
        or args.num_rollout != 75
        or args.n_samples_per_eval_prompt != 1
        or args.custom_eval_rollout_log_function_path != "harness_rl.c6_revalidate.log_eval"
        or args.use_wandb
        or args.use_health_check
        or args.debug_train_only
        or args.debug_rollout_only
        or args.partial_rollout
    ):
        raise ValueError("Unsafe independent evaluation arguments")
    if os.environ.get("R16_STAGE_POLICY_FILE"):
        raise ValueError("Formal curriculum hooks must not be enabled")
    source, output = Path(manifest["source"]), Path(manifest["output"])
    if Path(args.load).resolve() != source / "checkpoints":
        raise ValueError("Wrong checkpoint")
    if Path(args.save).resolve() != output / "checkpoints":
        raise ValueError("All debug artifacts must be isolated")
    config = read(source / "resolved_config.json")
    if args.eval_prompt_data != ["counseling", config["EVAL_PROMPT_DATA"]]:
        raise ValueError("Wrong validation dataset")
    actual = dict(item.split("=", 1) for item in args.agent_env)
    from harness_rl.c6_revalidate_launch import quota_directory

    if actual.get("HARNESS_V6_QUOTA_DIR") != quota_directory(output):
        raise ValueError("Unsafe independent evaluation agent quota directory")
    runtime_keys = {
        "HARNESS_PATIENT_ENDPOINTS",
        "HARNESS_EPISODE_DIR",
        "HARNESS_R18_ADMISSION_DIR",
        "HARNESS_V6_QUOTA_HOSTS",
        "HARNESS_V6_QUOTA_DIR",
        "HARNESS_V6_TELEMETRY",
        "HARNESS_JUDGE_CONTROL_DIR",
        "HARNESS_JUDGE_ENDPOINTS",
    }
    for key, value in manifest["agent_env"].items():
        if key not in runtime_keys and actual.get(key) != value:
            raise ValueError("Original scoring environment changed: " + key)


async def evaluate_once(controller):
    """Use ordinary weight sync and eval; never call any service.run()."""
    actor = controller.serve_dict["actor"]
    rollout = controller.serve_dict["rollout"]
    manager = await rollout.get_rollout_manager()
    await actor.set_rollout_manager(manager)  # includes checkpoint -> SGLang weight sync
    if await actor.get_step() != 75:
        raise RuntimeError("Restored actor step is not 75")
    for service in controller.serve_dict.values():
        await service.set_step(75)
    await manager.eval.remote(rollout_id=ITERATION)


def log_eval(rollout_id, args, data, extra_metrics=None):
    """Reuse the unchanged reliability/metric summarizer, with isolated output."""
    if rollout_id != ITERATION or set(data) != {"counseling"}:
        raise ValueError("Wrong evaluation identity")
    directory = Path(os.environ[ENV])
    manifest = verify_manifest(directory)
    from harness_rl.curriculum_control import summarize

    policy = read(Path(manifest["source"]) / "stage_policy.json")
    samples = data["counseling"]["samples"]
    if args.n_samples_per_eval_prompt != 1:
        raise ValueError("Require exactly one sample per validation prompt")
    summary = summarize(policy, samples)
    result = dict(
        iteration=74,
        updates=75,
        source=manifest["source"],
        optimizer_updates=0,
        summary=summary,
        formal_state_updated=False,
    )
    with (directory / "evaluation_summary.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    if not summary["reliable"]:
        raise RuntimeError("Independent evaluation unreliable: " + str(summary["errors"]))
    return True  # Do not write the active W&B run or curriculum state.


def main():
    directory = os.environ.get(ENV)
    if not directory:
        raise SystemExit("Missing independent evaluation directory")
    manifest = verify_manifest(directory)
    from harness_rl.relax_patches import install

    install()
    from relax.entrypoints import train
    from relax.utils.arguments import parse_args
    from relax.utils.async_utils import run

    args = parse_args()
    validate_args(args, manifest)

    def only_evaluate(controller):
        run(evaluate_once(controller))
        verify_manifest(directory)
        result = read(Path(directory) / "evaluation_summary.json")
        if not result["summary"]["reliable"]:
            raise RuntimeError("Evaluation did not pass")

    train.Controller.training_loop = only_evaluate
    train.main(args)


if __name__ == "__main__":
    main()
