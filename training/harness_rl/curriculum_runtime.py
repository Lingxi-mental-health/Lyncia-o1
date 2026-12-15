"""Scoped adapters for Relax's colocated actor/evaluation boundary.

Only installed for jobs carrying R16_STAGE_POLICY_FILE. No Relax checkout edits,
no process termination, and no change to the optimizer's configured horizon.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from harness_rl.curriculum_control import digest, fixed_budget, read_json


def policy():
    path = os.environ.get("R16_STAGE_POLICY_FILE")
    return read_json(path) if path else None


def validate(config):
    if (
        getattr(config, "fully_async", False)
        or getattr(config, "hybrid", False)
        or not getattr(config, "colocate", False)
        or getattr(config, "use_critic", False)
        or getattr(config, "max_staleness", 0) != 0
    ):
        raise ValueError("Curriculum review requires colocated, zero-staleness actor-only training")


def decision_for(p, rollout_id):
    path = Path(p["checkpoint"]).parent / "stage_decision.json"
    if not path.exists():
        raise RuntimeError("Missing checkpoint-aligned stage decision")
    result = read_json(path)
    if (
        result["rollout_id"] != rollout_id
        or result["checkpoint"] != p["checkpoint"]
        or result["signature"] != p["signature"]
        or result["max_updates"] != p["settings"]["max_updates"]
        or result["rules_signature"]
        != digest({k: v for k, v in p["settings"].items() if k != "max_updates"})
    ):
        raise RuntimeError("Stale/mismatched stage decision")
    return result


def boundary(p, rollout_id):
    updates = p["completed_before_attempt"] + rollout_id + 1 - p["start_rollout_id"]
    return updates % p["settings"]["eval_interval"] == 0 or updates == p["settings"]["max_updates"]


def save_rollout_state(backend, rollout_id):
    """Publish the matching data cursor before evaluation can fail the step."""
    import ray
    import torch.distributed as dist
    from relax.utils.distributed_utils import get_gloo_group

    group = get_gloo_group()
    error = [None]
    if dist.get_rank(group=group) == 0:
        try:
            ray.get(backend.rollout_manager.save.remote(rollout_id), timeout=120)
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(error, src=0, group=group)
    if error[0] is not None:
        raise RuntimeError(f"Failed to save dataset state at rollout {rollout_id}: {error[0]}")


def patch_backend(cls):
    if getattr(cls, "_harness_curriculum", False):
        return
    original_eval, original_save = cls._run_step_evaluation, cls.save_model

    @functools.wraps(original_eval)
    def evaluate(self, rollout_id, **kwargs):
        p = policy()
        if p:
            validate(self.args)
        result = original_eval(self, rollout_id, **kwargs)
        if p and boundary(p, rollout_id):
            # This existing method synchronizes every rank while polling evaluation.
            self._wait_for_previous_eval()
        return result

    @functools.wraps(original_save)
    def save(self, rollout_id, force_sync=False):
        p = policy()
        if p:
            validate(self.args)
        result = original_save(self, rollout_id, force_sync=force_sync or p is not None)
        if p and fixed_budget(p) and getattr(self.args, "rollout_global_dataset", False):
            save_rollout_state(self, rollout_id)
        return result

    cls._run_step_evaluation, cls.save_model = evaluate, save
    cls._harness_curriculum = True


def patch_actor(cls):
    if getattr(cls, "_harness_curriculum", False):
        return
    original = cls._execute_training

    @functools.wraps(original)
    def execute(self):
        result = original(self)
        p = policy()
        if p and boundary(p, self.step):
            decision = decision_for(p, self.step)
            if decision["action"] == "early_stop_passed":
                # Service-local loop bound only: backend args/scheduler stay unchanged.
                self.config.num_rollout = self.step + 1
        return result

    cls._execute_training = execute
    cls._harness_curriculum = True


def patch_rollout(cls):
    if getattr(cls, "_harness_curriculum", False):
        return
    original_run, original_eval, original_should = (
        cls._async_run,
        cls._run_eval_with_mark,
        cls._should_eval,
    )

    @functools.wraps(original_run)
    async def run(self):
        p = policy()
        if p:
            validate(self.config)
            if not fixed_budget(p) and read_json(p["state_path"])["baseline"] is None:
                if p["completed_before_attempt"]:
                    raise RuntimeError("Cannot create baseline from a resumed model")
                # Actor weights have already been synchronized by Controller.
                await original_eval(self, -1)
                if read_json(p["state_path"])["baseline"] is None:
                    raise RuntimeError("Stage baseline hook did not run")
            self.config.skip_eval_before_train = True
        return await original_run(self)

    @functools.wraps(original_eval)
    async def evaluate(self, rollout_id):
        result = await original_eval(self, rollout_id)
        p = policy()
        if p and rollout_id >= 0 and boundary(p, rollout_id):
            decision = decision_for(p, rollout_id)
            if decision["action"] == "early_stop_passed":
                self.config.num_rollout = rollout_id + 1
        return result

    @functools.wraps(original_should)
    def should(self, rollout_id):
        p = policy()
        # Includes a final evaluation when max_updates is not a multiple of 25.
        return boundary(p, rollout_id) if p else original_should(self, rollout_id)

    cls._async_run, cls._run_eval_with_mark, cls._should_eval = run, evaluate, should
    cls._harness_curriculum = True


def install_backend():
    if policy():
        from relax.backends.megatron.actor import MegatronTrainRayActor

        patch_backend(MegatronTrainRayActor)


def install_actor():
    if policy():
        from relax.components import actor

        cls = actor.Actor.func_or_class
        patch_actor(cls)
        actor.Actor = actor.Actor.options(func_or_class=cls)


def install_rollout():
    if policy():
        from relax.components import rollout

        cls = rollout.Rollout.func_or_class
        patch_rollout(cls)
        rollout.Rollout = rollout.Rollout.options(func_or_class=cls)
