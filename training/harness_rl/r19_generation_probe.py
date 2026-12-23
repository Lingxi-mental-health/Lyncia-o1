"""Evaluate the S6 initialization in isolation, without optimizer updates."""

from __future__ import annotations

import json
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, cast

from harness_rl.r19_train import ROOT, check_deployment, stage_environment
from harness_rl.util.atomic_io import atomic_write_json


def config() -> dict[str, Any]:
    from harness_rl.r19_acceptance import acceptance_config

    value = acceptance_config()
    value["deployment"]["output_root"] += "_generation_probe"
    return value


def environment() -> dict[str, str]:
    value = config()
    root = Path(value["deployment"]["output_root"])
    if json.loads((root / "recipe.json").read_text()) != value:
        raise ValueError("generation probe recipe drift")
    env = stage_environment(value, "C1")
    env.update(
        HARNESS_R19_CONFIG=str(root / "recipe.json"),
        R19_GENERATION_PROBE="1",
        NUM_ROLLOUT="1",
        HARNESS_SAVE_TRANSCRIPTS="all",
    )
    return env


async def evaluate(controller: Any) -> None:
    manager = await controller.serve_dict["rollout"].get_rollout_manager()
    await controller.serve_dict["actor"].set_rollout_manager(manager)
    await manager.eval.remote(rollout_id=0)


def main() -> None:
    if sys.argv[1:] == ["--launch"]:
        env = {**os.environ, **environment()}
        subprocess.run(
            ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
            cwd=ROOT,
            env=env,
            check=True,
            timeout=14400,
        )
        return
    if sys.argv[1:] == ["--check-shell"]:
        env = environment()
        if any(os.environ.get(k) != v for k, v in env.items()):
            raise ValueError("generation probe environment drift")
        check_deployment(config(), env)
        return
    from harness_rl.relax_patches import install
    from harness_rl.relax_entrypoint import configure_agent_route

    install()
    train = import_module("relax.entrypoints.train")
    parse_args = import_module("relax.utils.arguments").parse_args
    run = import_module("relax.utils.async_utils").run

    cast(Callable[[list[str]], None], configure_agent_route)(sys.argv)
    sys.argv.append("--no-use-metrics-service")
    if os.environ.get("WANDB_MODE") == "offline":
        sys.argv.extend(["--wandb-mode", "offline"])
    args = parse_args()
    value = config()
    root = Path(value["deployment"]["output_root"])
    if (
        Path(args.load) != Path(value["deployment"]["sft_checkpoint"])
        or args.ckpt_step != value["sft_iteration"]
        or Path(args.save) != root / "C1/checkpoints"
        or args.eval_function_path != "harness_rl.r19_rollout.generate_rollout"
    ):
        raise ValueError("generation probe checkpoint or runtime drift")
    args.data_source_path = "relax.engine.rollout.data_source.RolloutDataSourceWithBuffer"

    def only_evaluate(controller: Any) -> None:
        run(evaluate(controller))
        atomic_write_json(
            root / "result.json",
            {
                "optimizer_updates": 0,
                "sft_iteration": value["sft_iteration"],
                "status": "evaluation_completed_pending_generation_review",
                "formal_training": False,
            },
        )

    train.Controller.training_loop = only_evaluate
    train.main(args)


if __name__ == "__main__":
    main()
