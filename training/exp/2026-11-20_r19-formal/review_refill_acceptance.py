"""Review actual bounded GPU evidence before publishing a refill release receipt."""

from __future__ import annotations

import argparse
import ast
import io
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
from typing import Any

from harness_rl.util.checkpoint_input import verified_bytes
from harness_rl.r19_curriculum import digest
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import inventory, verify_checkpoint, harness_source_hash
from harness_rl.r19_refill_handoff import recipe, validate_config
from harness_rl.r19_train import load_config, stage_environment
from harness_rl.reward.r19_dispatch import load_profile
from harness_rl.reward.r19_group import evaluate_with_audit
from harness_rl.reward.r19_online import fingerprint
from harness_rl.reward.r19_runtime import implementation_hash


def log_evidence(root: Path, update: int, stage: str = "C5") -> dict[str, Any]:
    """Require both real updates, full fixed evaluation, and exact restore flags."""
    metrics: dict[str, dict[int, dict[str, float]]] = {
        kind: {} for kind in ("train", "rollout", "perf", "eval")
    }
    text = "\n".join(
        p.read_text(errors="replace") for p in sorted((root / stage / "log").glob("*.log"))
    )
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    for line in text.splitlines():
        match = re.search(r"\b(perf|train|rollout|step|eval) (\d+): (\{.*\})", line)
        if match:
            kind = "train" if match[1] == "step" else match[1]
            metrics[kind].setdefault(int(match[2]), {}).update(ast.literal_eval(match[3]))
    supplemental = root / "fixed-eval-s225.json"
    if stage == "C6" and update == 224 and supplemental.exists():
        receipt = Journal(root / stage / "restricted-curriculum").read("checkpoints/225.json")
        evaluation = json.loads(supplemental.read_text())
        if evaluation["checkpoint"] != digest(receipt) or evaluation["optimizer_updates"] != 0:
            raise ValueError("supplemental S225 evaluation lineage changed")
        metrics["eval"][225] = evaluation["metrics"]
    expected_steps = {update + 1, update + 2}
    if any(set(values) != expected_steps for values in metrics.values()):
        raise ValueError("acceptance must contain exactly two new updates")
    for step in (update + 1, update + 2):
        for kind in metrics:
            if step not in metrics[kind]:
                raise ValueError(f"missing {kind} evidence at {step}")
            if any(
                isinstance(v, float) and not math.isfinite(v) for v in metrics[kind][step].values()
            ):
                raise ValueError("nonfinite acceptance metric")
        evaluation = metrics["eval"][step]
        prefixes = [k.removesuffix("/planned") for k in evaluation if k.endswith("/planned")]
        denominator = 198 if stage == "C6" else 261
        if not prefixes or any(
            evaluation.get(p + "/planned") != denominator
            or evaluation.get(p + "/valid") != denominator
            or evaluation.get(p + "/coverage") != 1
            or evaluation.get(p + "/unknown") != 0
            or evaluation.get(p + "/validation_error") != 0
            for p in prefixes
        ):
            raise ValueError("fixed evaluation is incomplete")
    for key, expected in {
        "no_load_optim": {"None"},
        "no_load_rng": {"None"},
        "finetune": {"False"},
        "sglang_disable_cuda_graph": {"False"},
        "ckpt_step": {str(update), str(update + 1)},
        "ref_ckpt_step": {"335"},
    }.items():
        actual = set(re.findall(r"\b" + key + r"\s+\.+\s+([^\r\n]+)", text))
        if actual != expected:
            raise ValueError("acceptance restore flag mismatch: " + key)
    for step in (update, update + 1):
        pattern = r"successfully loaded checkpoint from " + re.escape(
            str(root / stage / "checkpoints")
        )
        if not re.search(pattern + r"/?[^\n]* at iteration " + str(step) + r"\b", text):
            raise ValueError("exact full checkpoint load was not observed")
    return {"metrics": metrics, "restored_iterations": [update, update + 1]}


def review(
    update: int, *, publish: bool, c6_ablation: bool = False, c6_continuation: bool = False, fresh: bool = False, restart: bool = False
) -> dict[str, Any]:
    """Verify checkpoints and saved scoring records; never call an external judge."""
    import torch

    counted = c6_ablation or c6_continuation
    stage = "C6" if counted else "C5"
    if counted:
        from harness_rl.r19_c6_ablation import recipe as c6_recipe

        if update not in ((199, 224) if c6_continuation else (99,)):
            raise ValueError("C6 acceptance source iteration mismatch")
        config = c6_recipe(continuation=c6_continuation, recovery=update == 224, fresh=fresh, restart=restart)
    else:
        config = recipe(update, acceptance=True)
    root = Path(config["deployment"]["output_root"])
    if load_config(root / "recipe.json") != config or (
        not counted and validate_config(config, acceptance=True) != update
    ):
        raise ValueError("acceptance recipe changed")
    if not counted and json.loads((root / "result.json").read_text()) != {
        "updates": 2,
        "formal_training": False,
        "status": "pending_runtime_review",
    }:
        raise ValueError("bounded run did not complete")
    evidence = log_evidence(root, update, stage)
    store = Journal(root / stage / "restricted-curriculum")
    states = []
    coverage = []
    with store.lock("engine-owner"):
        verify_checkpoint(store, root / stage / "checkpoints", update + 2)
        for step in (update + 1, update + 2):
            checkpoint = root / stage / "checkpoints" / f"iter_{step:07d}"
            receipt = store.read(f"checkpoints/{step}.json")
            batch = store.read(f"updates/{step}/batch.json")
            if (
                receipt["files"] != inventory(checkpoint)
                or receipt["manifest_hash"] != digest(store.read("run_manifest.json"))
                or receipt["batch_hash"] != digest(batch)
            ):
                raise ValueError("acceptance checkpoint/batch identity changed")
            common_bytes = verified_bytes(checkpoint / "common.pt", receipt["files"], step)
            metadata = verified_bytes(checkpoint / ".metadata", receipt["files"], step)
            # Native Megatron state and DCP metadata need Python objects.
            # Both byte strings must match independently trusted local digests.
            common = torch.load(io.BytesIO(common_bytes), map_location="cpu", weights_only=False)
            keys = pickle.loads(metadata).state_dict_metadata
            state = dict(
                iteration=common["iteration"],
                scheduler_steps=common["opt_param_scheduler"]["num_steps"],
                max_lr=common["opt_param_scheduler"]["max_lr"],
                optimizer_entries=sum("optimizer" in k for k in keys),
                rng_entries=sum("rng" in k for k in keys),
                shards=len(list(checkpoint.glob("*.distcp"))),
            )
            if state != dict(
                iteration=step,
                scheduler_steps=192 * (step + 1),
                max_lr=1e-6,
                optimizer_entries=144,
                rng_entries=8,
                shards=48,
            ):
                raise ValueError("native full-state metadata mismatch")
            states.append(state)
            groups = torch.load(
                io.BytesIO(store.read_blob(batch["samples"])), map_location="cpu", weights_only=True
            )
            if len(groups) != 24 or any(len(g) != 8 for g in groups):
                raise ValueError("acceptance did not retain 24 complete groups")
            levels: dict[str, int] = {}
            for group in groups:
                if c6_ablation and any(
                    s["reward"].get("r19_admission", {}).get("dr_tulu") is not None
                    or s["metadata"]["r19_record"].get("dr_tulu_payload")
                    for s in group
                ):
                    raise ValueError("Dr.Tulu artifacts in counted ablation batch")
                values, audit = evaluate_with_audit([s["metadata"]["r19_record"] for s in group])
                if c6_continuation:
                    dr = group[0]["reward"]["r19_admission"]["dr_tulu"]
                    if dr["weight"] != 0.5 or any(
                        s["reward"]["r19_admission"]["dr_tulu"] != dr
                        or not math.isclose(base, fixed, abs_tol=1e-9)
                        for s, base, fixed in zip(group, values, dr["fixed_rewards"], strict=True)
                    ):
                        raise ValueError("DR Tulu fixed score or group audit differs")
                    values = [
                        max(-1.0, min(1.0, (base + method) / 2))
                        if record["safety"] == "pass" and record["protocol"] >= 1
                        else base
                        for record, base, method in zip(
                            [s["metadata"]["r19_record"] for s in group],
                            values,
                            dr["method_scores"],
                            strict=True,
                        )
                    ]
                if audit.get("valid") is not True or any(
                    not math.isclose(s["reward"]["score"], v, rel_tol=0, abs_tol=1e-10)
                    for s, v in zip(group, values)
                ):
                    raise ValueError("saved service scoring evidence mismatch")
                level = group[0]["metadata"]["r19_difficulty"]["difficulty"]
                levels[level] = levels.get(level, 0) + 1
            if set(levels) != {"easy", "medium", "hard"}:
                raise ValueError("acceptance lacks full groups at each difficulty")
            coverage.append({"iteration": step, "groups_by_difficulty": levels, "samples": 192})
    report = dict(
        evidence,
        native_states=states,
        service_groups=coverage,
        implementation_hash=implementation_hash(),
        harness_source_hash=harness_source_hash(),
        acceptance_root=str(root),
        formal_training=counted,
    )
    if publish:
        formal = config if counted else recipe(update, acceptance=False)
        output = Path(formal["deployment"]["output_root"])
        if not counted and validate_config(formal, acceptance=False) != update:
            raise ValueError("formal child was not prepared")
        env = stage_environment(
            formal,
            stage,
            load=str(output / stage / "checkpoints"),
            resume_update=update + 2 if counted else update,
        )
        profile = load_profile(Path(env["HARNESS_R19_PROFILE"]))
        identity = {
            k: v for k, v in formal.items() if k not in {"launch_allowed", "acceptance_receipt"}
        }
        release = dict(
            implementation_hash=implementation_hash(),
            config_hash=fingerprint(identity),
            profile_hash=fingerprint(profile),
            authorized=True,
            l2_passed=True,
            l3_passed=True,
            acceptance_evidence=report,
            review_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        if counted and (output / "acceptance.json").exists():
            if json.loads((output / "acceptance.json").read_text()) != json.loads(
                json.dumps(release)
            ):
                raise ValueError("existing C6 acceptance differs from observed evidence")
            return report
        with (output / "acceptance.json").open("x") as stream:
            json.dump(release, stream, indent=2)
            stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--c6-continuation", action="store_true")
    parser.add_argument("--c6-ablation", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            review(
                args.update,
                publish=args.publish,
                fresh=args.fresh,
                restart=args.restart,
                c6_ablation=args.c6_ablation,
                c6_continuation=args.c6_continuation,
            ),
            sort_keys=True,
        )
    )
