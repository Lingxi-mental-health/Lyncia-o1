"""Run the pilot's terminal C6 history evaluation from its verified checkpoint."""

import json
import os
from pathlib import Path
import subprocess
import sys

from harness_rl.r19_curriculum import digest
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import verify_checkpoint
from harness_rl.r19_train import C6_PILOT_OUTPUT, ROOT, load_config, stage_environment

SOURCE = Path(C6_PILOT_OUTPUT) / "C6"
OUTPUT = SOURCE.parent.with_name("r19_pilot_c6_final_eval_protocol") / "C6"
RECIPE = ROOT / "recipes/r19_pilot_c6.json"
RECEIPT = "843f1849f39f98b7e43f1b7950b7446dda49fba535de80da05484abe41627662"


def environment():
    cfg = load_config(RECIPE)
    env = stage_environment(cfg, "C6", load=str(SOURCE.parent / "C5/checkpoints"))
    for name, value in env.items():
        if value == str(SOURCE) or value.startswith(str(SOURCE) + "/"):
            env[name] = str(OUTPUT) + value[len(str(SOURCE)) :]
    env.update(
        LOAD_CKPT=str(SOURCE / "checkpoints"),
        HARNESS_R19_INITIAL_STEP="9",
        HARNESS_R19_CONFIG=str(RECIPE),
        WANDB_MODE="disabled",
    )
    return env


def check(*, full=False):
    from harness_rl.env.factory import resolve_factory
    from harness_rl.r19_engine import verify_provider
    from harness_rl.r19_recovery import verify_inputs

    env = environment()
    cfg = load_config(RECIPE)
    store = Journal(SOURCE / "restricted-curriculum")
    checkpoint = SOURCE / "checkpoints"
    receipt = store.read("checkpoints/9.json")
    if (
        digest(receipt) != RECEIPT
        or receipt["completed_updates"] != 10
        or (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() != "9"
    ):
        raise ValueError("Unexpected terminal C6 checkpoint")
    manifest = store.read("run_manifest.json")
    provider = verify_provider(Path(env["RELAX_DIR"]) / "r19-provider.json")
    if manifest["engine_provider_hash"] != digest(provider):
        raise ValueError("Original C6 provider changed")
    resolve_factory(env)
    verify_inputs({cfg["deployment"][key]: sha for key, sha in cfg["data_sha256"].items()})
    if OUTPUT.resolve() != OUTPUT or OUTPUT.exists():
        raise ValueError("Evaluation requires a fresh independent directory")
    if full:
        verify_checkpoint(store, checkpoint, 9)


def log_eval(rollout_id, args, data, extra_metrics=None):
    metrics = extra_metrics or {}
    prefix = "eval/counseling_history_fixed_protocol/"
    counts = {k: metrics[prefix + k] for k in ("planned", "valid", "unknown", "validation_error")}
    if (
        rollout_id != 9
        or Path(args.load) != SOURCE / "checkpoints"
        or counts["planned"] != 198
        or counts["valid"] <= 0
        or sum(counts[k] for k in ("valid", "unknown", "validation_error")) != 198
        or sum(len(row["samples"]) for row in data.values()) != 198
    ):
        raise ValueError("Incomplete terminal C6 evaluation")
    with (OUTPUT / "evaluation_summary.json").open("x") as stream:
        json.dump(dict(checkpoint_receipt=RECEIPT, optimizer_updates=0, metrics=metrics), stream)
    return True


async def evaluate(controller):
    manager = await controller.serve_dict["rollout"].get_rollout_manager()
    await controller.serve_dict["actor"].set_rollout_manager(manager)
    await manager.eval.remote(rollout_id=9)


def main():
    if sys.argv[1:] == ["--launch"]:
        check(full=True)
        subprocess.run(
            ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
            env={**os.environ, **environment()},
            check=True,
            timeout=86400,
        )
        return
    if sys.argv[1:] == ["--check-shell"]:
        check()
        if any(os.environ.get(k) != v for k, v in environment().items()):
            raise ValueError("Evaluation environment drift")
        return
    from harness_rl.relax_patches import install

    install()
    from relax.entrypoints import train
    from relax.utils.arguments import parse_args
    from relax.utils.async_utils import run

    from harness_rl.relax_entrypoint import configure_agent_route

    configure_agent_route(sys.argv)
    args = parse_args()
    if (
        Path(args.load) != SOURCE / "checkpoints"
        or args.ckpt_step != 9
        or args.eval_function_path != "harness_rl.r19_rollout.generate_rollout"
        or Path(args.save) != OUTPUT / "checkpoints"
    ):
        raise ValueError("Wrong evaluation checkpoint or runtime")
    args.data_source_path = "relax.engine.rollout.data_source.RolloutDataSourceWithBuffer"

    def only_evaluate(controller):
        run(evaluate(controller))
        if not (OUTPUT / "evaluation_summary.json").is_file():
            raise RuntimeError("Missing terminal evaluation receipt")

    train.Controller.training_loop = only_evaluate
    train.main(args)


if __name__ == "__main__":
    main()
