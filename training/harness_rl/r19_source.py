"""Explicit indexed source for the bounded R19 provider; no speculative fetch cursor."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from relax.engine.rollout.data_source import RolloutDataSource

from harness_rl.r19_curriculum import digest
from harness_rl.r19_recovery import (
    journal,
    file_hash,
    harness_source_hash,
    verify_checkpoint,
    verify_preceding_checkpoint,
)
from harness_rl.util.atomic_io import contained_path


def input_files(metadata: dict[str, Any], config: dict[str, Any]) -> list[Path]:
    root = Path(config["deployment"]["state_root"])
    state = contained_path(root, metadata["state_ref"])
    data = json.loads(state.read_text())
    therapy, stem = data["case_id"].split("_", 1)
    files = [
        state,
        contained_path(Path(config["deployment"]["psycheval_data"]), f"{therapy}/{stem}.json"),
    ]
    files += [state.parent / name for name in ("truth.json", "course_trace.json")]
    if metadata.get("r18_history_ref"):
        files.append(Path(metadata["r18_history_ref"]))
    return files


class DifficultyDataSource(RolloutDataSource):
    def __init__(self, args: Any) -> None:
        # Native loading/tokenization remains authoritative. Stable original order;
        # our versioned counter sampler performs the shuffle, not the native epoch RNG.
        source_args = copy.copy(args)
        source_args.rollout_shuffle = False
        super().__init__(source_args)
        self.args = args
        if self.dataset is None or self._use_streaming or not self.dataset.samples:
            raise ValueError("R19 difficulty requires an eager nonempty native dataset")
        config = json.loads(Path(os.environ["HARNESS_R19_CONFIG"]).read_text())
        stage = os.environ["HARNESS_CURRICULUM"]
        key = "c6_train_data" if stage == "C6" else "train_data"
        if file_hash(Path(args.prompt_data)) != config["data_sha256"][key]:
            raise ValueError("R19 source data hash mismatch")
        store = journal()
        if stage != "C1" and not store.exists("run_manifest.json"):
            receipt = verify_preceding_checkpoint(config, stage, Path(args.load))
            if getattr(args, "ckpt_step", None) != receipt["completed_updates"] - 1:
                raise ValueError("stage initialization requires explicit predecessor iteration")
        self._run_lease = store.lock("engine-owner")
        self._run_lease.__enter__()  # held for this Ray actor's lifetime; OS releases on exit
        self.bound_inputs = []
        rows = []
        for sample in self.dataset.samples:
            bound = {}
            for path in input_files(sample.metadata, config):
                bound[str(path.resolve())] = (
                    store.blob(path.read_bytes()) if path.exists() else None
                )
            self.bound_inputs.append(bound)
            state_ref = sample.metadata["state_ref"]
            state_path = contained_path(Path(config["deployment"]["state_root"]), state_ref)
            state = json.loads(state_path.read_text())
            trace_path = state_path.parent / "course_trace.json"
            if trace_path.exists():
                trace = json.loads(trace_path.read_text())
                snapshots = trace.get("patient_init_by_session", {})
                if not isinstance(snapshots, dict) or str(state["session_index"]) in snapshots:
                    raise ValueError(
                        "difficulty input has a frozen patient snapshot; explicit policy required"
                    )
            rows.append(
                {
                    "case_id": state["case_id"],
                    "session_index": state["session_index"],
                    "state_ref": state_ref,
                    "state_hash": bound[str(state_path.resolve())],
                    "input_binding_hash": digest(bound),
                    "prompt_hash": digest(sample.prompt),
                }
            )
        from harness_rl.r19_engine import verify_provider

        provider = verify_provider(Path(config["deployment"]["engine_root"]) / "r19-provider.json")
        from harness_rl.reward.r19_runtime import implementation_hash

        tokenizer_root = Path(args.hf_checkpoint)
        tokenizer_files = {
            p.name: store.blob(p.read_bytes())
            for p in sorted(tokenizer_root.iterdir())
            if p.is_file()
            and p.name.startswith(
                ("tokenizer", "chat_template", "special_tokens", "added_tokens", "vocab", "merges")
            )
        }
        if not tokenizer_files:
            raise ValueError("R19 requires frozen tokenizer assets")
        from harness_rl.r19_recovery import checkpoint_identity

        if store.exists("run_manifest.json"):
            initial = store.read("run_manifest.json")["initial_checkpoint"]
            if initial != checkpoint_identity(Path(initial["root"]), initial["iteration"]):
                raise ValueError("original stage initialization changed")
            if not (getattr(args, "start_rollout_id", 0) or 0):
                selected = getattr(args, "ckpt_step", None)
                if selected is None:
                    selected = int(
                        (Path(args.load) / "latest_checkpointed_iteration.txt").read_text().strip()
                    )
                if (
                    Path(args.load).resolve() != Path(initial["root"])
                    or selected != initial["iteration"]
                ):
                    raise ValueError("initial replay must use the original stage checkpoint")
        else:
            initial = checkpoint_identity(Path(args.load), getattr(args, "ckpt_step", None))
        reference_root = Path(config["deployment"]["sft_checkpoint"])
        reference_step = config["sft_iteration"]
        if (
            getattr(args, "ref_ckpt_step", None) != reference_step
            or Path(args.ref_load).resolve() != reference_root.resolve()
        ):
            raise ValueError("KL reference differs from recipe checkpoint")
        if stage == "C1" and (
            initial["iteration"] != reference_step
            or initial["root"] != str(reference_root.resolve())
        ):
            raise ValueError("C1 initial weights differ from recipe checkpoint")
        reference = (
            initial
            if initial["root"] == str(reference_root.resolve())
            and initial["iteration"] == reference_step
            else checkpoint_identity(reference_root, reference_step)
        )
        manifest = {
            "version": 1,
            "stage": stage,
            "difficulty": config["difficulty"],
            "config_hash": digest(config),
            "recipe": config,
            "dataset_object": store.blob(Path(args.prompt_data).read_bytes()),
            "patient": config["patient"],
            "dataset_hash": file_hash(Path(args.prompt_data)),
            "row_count": len(self.dataset.samples),
            "inputs": self.bound_inputs,
            "rows": rows,
            "reward_implementation": implementation_hash(),
            "harness_source_hash": harness_source_hash(),
            "engine_provider_hash": digest(provider),
            "tokenizer_files": tokenizer_files,
            "initial_checkpoint": initial,
            "reference_checkpoint": reference,
            "native_parameters": {
                k: getattr(args, k, None)
                for k in (
                    "rollout_temperature",
                    "rollout_top_p",
                    "rollout_top_k",
                    "rollout_seed",
                    "rollout_max_response_len",
                    "global_batch_size",
                    "n_samples_per_prompt",
                    "tensor_model_parallel_size",
                    "pipeline_model_parallel_size",
                    "context_parallel_size",
                    "seed",
                    "lr",
                    "kl_loss_coef",
                )
            },
        }
        store.write("run_manifest.json", manifest)

    def get_samples(self, num_samples: int) -> list:
        raise RuntimeError("R19 difficulty forbids speculative source fetching")

    def planned_samples(self, plans: list[dict[str, Any]]) -> list[list[Any]]:
        groups = []
        for plan in plans:
            row = plan["row_index"]
            if type(row) is not int or not 0 <= row < len(self.dataset.samples):
                raise ValueError("planned source index out of range")
            group = []
            for i in range(8):
                sample = copy.deepcopy(self.dataset.samples[row])
                sample.group_index = plan["group_index"]
                sample.index = sample.group_index * 8 + i
                sample.metadata.update(
                    r19_difficulty=copy.deepcopy(plan), r19_input_files=self.bound_inputs[row]
                )
                group.append(sample)
            groups.append(group)
        return groups

    def save(self, rollout_id: int) -> None:
        # There is no mutable source cursor. The model-save hook publishes the
        # authoritative receipt; this event alone never marks a checkpoint complete.
        journal().write(f"source_saves/{rollout_id}.json", {"completed_updates": rollout_id + 1})

    def load(self, rollout_id: int | None = None) -> None:
        if rollout_id is not None and rollout_id >= 0:
            verify_checkpoint(journal(), Path(self.args.load), rollout_id)
