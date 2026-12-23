"""Read-only training-artifact bridge to separate W&B evaluation runs.

Never imports Relax, contacts Ray, scores text, writes run-home, or resumes a
training W&B run. Deploy a committed snapshot outside the active checkout.
"""

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

from harness_rl.curriculum_control import summarize
from harness_rl.reward.eval_reporting import metadata_metrics
from harness_rl.util.episode_metrics import read_metrics

WANDB_ENTITY = os.environ.get("COUNSEL_WANDB_ENTITY", "counsel-o1")
WANDB_USERNAME = os.environ.get("COUNSEL_WANDB_USERNAME", "")

LOG = logging.getLogger(__name__)


def batches(attempt):
    """A saved Relax eval dump fences both atomic and historical metric layouts."""
    attempt = Path(attempt)
    source, records = read_metrics(attempt / "episodes", "eval")
    if not records:
        return
    policy = json.loads((attempt / "stage_policy.json").read_text())
    grouped = defaultdict(list)
    for row in records:
        grouped[row["r18_completed_updates"]].append(row)
    for step, rows in sorted(grouped.items()):
        if not (attempt / f"checkpoints/rollout_result/eval/{step}.jsonl").exists():
            continue
        samples = [SimpleNamespace(metadata=r, reward=r["reward"]) for r in rows]
        summary = summarize(policy, samples)
        if not summary["reliable"]:
            LOG.warning("Incomplete/unreliable %s step %s: %s", attempt, step, summary["errors"])
            continue
        completed = policy["completed_before_attempt"] + step + 1 - policy["start_rollout_id"]
        if (
            completed % policy["settings"]["eval_interval"]
            and completed != policy["settings"]["max_updates"]
        ):
            raise ValueError("Unscheduled evaluation artifact")
        digest = hashlib.sha256(
            json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        payload = metadata_metrics(samples, "counseling")
        payload.update(
            {
                "eval/counseling": summary["reward"],
                "eval/step": completed - 1,
                "eval/completed_updates": completed,
                "eval/curriculum/reliable": 1,
                "eval/curriculum/evaluated": summary["evaluated"],
                "eval/curriculum/valid": summary["valid"],
            }
        )
        # Keep controller's veto/failed-score convention distinct from the
        # present-value means used by both training and validation dashboards.
        payload.update({f"eval/curriculum/{k}": v for k, v in summary["means"].items()})
        yield dict(
            stage=policy["stage"],
            step=completed - 1,
            payload=payload,
            digest=digest,
            source=str(source),
            rollout_id=step,
        )


class Publisher:
    def __init__(self, api, wandb, prefix, directory):
        self.api, self.wandb, self.prefix, self.directory = api, wandb, prefix, directory

    def publish(self, batch):
        """Cloud history is the idempotency journal, including crash recovery."""
        stage, step = batch["stage"], batch["step"]
        rid = self.prefix + "-" + stage.lower()
        path = WANDB_ENTITY + "/counselor-harness-rl/" + rid
        seen = []
        # Query the stage runs using a filter: absence is not inferred from a
        # network/auth exception. Errors must propagate and be retried later.
        runs = list(self.api.runs(WANDB_ENTITY + "/counselor-harness-rl", filters={"name": rid}))
        if runs:
            cloud = runs[0]
            if cloud.config.get("r18_eval_bridge") != 1 or cloud.group != "r18-review":
                raise ValueError("Refusing to write to a non-bridge run")
            seen = [
                r
                for r in cloud.scan_history(keys=["_step", "eval/source_sha256"])
                if "eval/source_sha256" in r
            ]
        for row in seen:
            if row["_step"] == step:
                if row["eval/source_sha256"] != batch["digest"]:
                    raise ValueError("Conflicting source for an already published step")
                return dict(action="already_present", run=path, step=step)
        if seen and max(r["_step"] for r in seen) > step:
            raise ValueError("Refusing out-of-order W&B history insertion")
        run = self.wandb.init(
            entity=WANDB_ENTITY,
            project="counselor-harness-rl",
            id=rid,
            resume="allow",
            group="r18-review",
            job_type="eval-artifact-bridge",
            name=f"R18 {stage} 验证（原始产物回补与持续上报）",
            dir=str(self.directory),
            config={
                "r18_eval_bridge": 1,
                "stage": stage,
                "source_kind": "saved_R18_validation",
                "aggregation": "present finite numeric values, same as training; no rescoring",
            },
            settings=self.wandb.Settings(init_timeout=90),
        )
        try:
            run.define_metric("eval/step")
            run.define_metric("eval/*", step_metric="eval/step")
            run.log(
                {
                    **batch["payload"],
                    "eval/source_sha256": batch["digest"],
                    "eval/source_path": batch["source"],
                    "eval/source_rollout_id": batch["rollout_id"],
                },
                step=step,
            )
        finally:
            run.finish()
        self.api.flush()
        cloud = self.api.run(path)
        matches = [
            r
            for r in cloud.scan_history(keys=["_step", "eval/source_sha256", "eval/counseling"])
            if r.get("_step") == step and "eval/source_sha256" in r
        ]
        if len(matches) != 1 or matches[0]["eval/source_sha256"] != batch["digest"]:
            raise RuntimeError("Cloud readback did not confirm uploaded evaluation")
        return dict(action="uploaded_and_verified", run=path, step=step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-home", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--credentials", type=Path)
    p.add_argument("--run-prefix", default="r18-eval-20261016")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "export.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    publisher = None
    if not args.dry_run:
        if not args.credentials:
            p.error("--credentials required for publishing")
        reader = runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "bin/wandb_config_env.py")
        )["read_settings"]
        values = reader(args.credentials)
        if values["WANDB_ENTITY"] != WANDB_ENTITY:
            raise ValueError("Wrong credential entity")
        os.environ.update(
            WANDB_API_KEY=values["WANDB_API_KEY"],
            WANDB_BASE_URL="https://api.wandb.ai",
            WANDB_MODE="online",
        )
        import wandb

        api = wandb.Api(timeout=30)
        if api.viewer.username != WANDB_USERNAME:
            raise ValueError("Wrong W&B owner")
        publisher = Publisher(api, wandb, args.run_prefix, args.output)
    journal_path = args.output / "verified.json"
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {}
    while True:
        try:
            state = json.loads((args.run_home / "curriculum_state.json").read_text())
            for attempt in state["attempts"]:
                if attempt["stage"] not in ("C3", "C4", "C5", "C6"):
                    continue
                for batch in batches(attempt["directory"]):
                    key = batch["stage"] + ":" + str(batch["step"])
                    if key in journal:
                        if journal[key]["digest"] != batch["digest"]:
                            raise ValueError("Published artifact changed: " + key)
                        continue
                    (args.output / (key.replace(":", "-") + ".json")).write_text(
                        json.dumps(batch, ensure_ascii=False, indent=2) + "\n"
                    )
                    if args.dry_run:
                        print(
                            json.dumps(
                                {k: batch[k] for k in ("stage", "step", "digest", "source")}
                            ),
                            flush=True,
                        )
                        continue
                    result = publisher.publish(batch)
                    journal[key] = dict(digest=batch["digest"], **result)
                    temporary = journal_path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(journal, indent=2) + "\n")
                    temporary.replace(journal_path)
                    LOG.info("%s", result)
            if not args.watch or state["stages"].get("C6", {}).get("complete"):
                return
        except Exception:
            LOG.exception("Export failed; training files remain untouched")
            if not args.watch:
                raise
        time.sleep(60)


if __name__ == "__main__":
    main()
