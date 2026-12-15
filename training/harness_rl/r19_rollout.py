"""Bounded native group execution, immutable training batches and crash replay."""

from __future__ import annotations

import asyncio
import io
import logging
import os
from dataclasses import replace
from pathlib import Path
from importlib import import_module
import uuid
import time
from typing import Any

from harness_rl.r19_curriculum import (
    LEVELS,
    certain_refill,
    digest,
    quotas,
    select_groups,
    wave_plan,
)
from harness_rl.r19_journal import Journal
from harness_rl.r19_wave import WaveComplete, WaveDecision, decision
from harness_rl.r19_recovery import attempt_plans, journal, require_settled_requests
from harness_rl.reward.r19_group import FIXED_EVAL, group_is_valid

logger = logging.getLogger(__name__)


def validate_engine(args: Any) -> None:
    for name in (
        "fully_async",
        "partial_rollout",
        "use_critic",
        "use_streaming_dataset",
        "rotate_ckpt",
        "no_save_optim",
        "no_save_rng",
        "debug_rollout_only",
        "debug_train_only",
    ):
        if getattr(args, name, False):
            raise ValueError("R19 recoverable curriculum does not support " + name)
    for name, expected in (
        ("colocate", True),
        ("n_samples_per_prompt", 8),
        ("rollout_batch_size", 24),
        ("global_batch_size", 192),
    ):
        if getattr(args, name, None) != expected:
            raise ValueError("R19 recovery engine mismatch: " + name)
    if getattr(args, "max_staleness", 0) != 0:
        raise ValueError("R19 recovery requires zero staleness")
    start = getattr(args, "start_rollout_id", 0) or 0
    if start > 0:
        if any(getattr(args, key, False) for key in ("finetune", "no_load_optim", "no_load_rng")):
            raise ValueError("same-stage recovery requires optimizer and RNG restore")
        if (
            getattr(args, "ckpt_step", None) != start - 1
            or str(getattr(args, "ref_ckpt_step", None))
            != os.environ.get("HARNESS_R19_REFERENCE_STEP")
            or not getattr(args, "use_checkpoint_opt_param_scheduler", False)
        ):
            raise ValueError(
                "same-stage recovery requires explicit checkpoint and scheduler restore"
            )


def dump_groups(groups: list[list[Any]]) -> str:
    torch = import_module("torch")

    stream = io.BytesIO()
    torch.save([[s.to_dict() for s in group] for group in groups], stream)
    return journal().blob(stream.getvalue())


def load_groups(sha: str, store: Journal | None = None) -> list[list[Any]]:
    torch = import_module("torch")
    Sample = import_module("relax.utils.types").Sample

    # Trusted owner-only, hash-verified artifacts from this run, never user uploads.
    rows = torch.load(
        io.BytesIO((store or journal()).read_blob(sha)), weights_only=False, map_location="cpu"
    )
    return [[Sample.from_dict(row) for row in group] for group in rows]


def replay_batch(store: Journal, update: int) -> list[list[Any]]:
    from harness_rl.r19_handoff125 import child_journal, verify_imported_batch

    batch = store.read(f"updates/{update}/batch.json")
    manifest_hash = digest(store.read("run_manifest.json"))
    if batch["manifest_hash"] != manifest_hash:
        raise ValueError("replay batch run identity mismatch")
    if 125 <= update <= 131 and child_journal(store):
        verify_imported_batch(batch, update, manifest_hash)
    if 150 <= update <= 171 and store.root.parent.parent.name.startswith("r19_c4_handoff150_"):
        from harness_rl.r19_handoff150 import verify_batch

        verify_batch(batch, update, manifest_hash)
    groups = load_groups(batch["samples"], store)
    if len(groups) != 24 or not all(group_is_valid(g) for g in groups):
        raise ValueError("replay requires 24 complete valid groups")
    return groups


def persist_group(group: list[Any]) -> None:
    store = journal()
    plan = group[0].metadata["r19_difficulty"]
    if (
        len(group) != 8
        or {s.index for s in group}
        != set(range(plan["group_index"] * 8, plan["group_index"] * 8 + 8))
        or {s.group_index for s in group} != {plan["group_index"]}
        or any(s.metadata.get("r19_difficulty") != plan for s in group)
    ):
        raise ValueError("R19 completed group identity mismatch")
    active = decision.get()
    if active is not None and active.pending_plans.get(plan["group_index"]) != plan:
        raise ValueError("completed R19 group differs from the dispatched plan")
    name = f"updates/{plan['update']}/groups/{plan['group_index']}.json"
    if store.exists(name):
        raise ValueError("completed R19 group must be replayed, not regenerated")
    valid = group_is_valid(group)
    store.write(
        name,
        {
            "plan": plan,
            "valid": valid,
            "samples": dump_groups([group]),
            "attempt": group[0].metadata["r19_attempt"],
            "finished_at": time.time(),
            "reason": None if valid else "r19_invalid_group",
        },
    )

    if active is not None:
        active.completed_groups[plan["group_index"]] = group
        active.finished(plan["group_index"], valid)


def _restore_results(plans: list[dict[str, Any]], update: int) -> dict[int, list[Any]]:
    store = journal()
    results = {}
    for plan in plans:
        name = f"updates/{update}/groups/{plan['group_index']}.json"
        if store.exists(name):
            record = store.read(name)
            if record["plan"] != plan:
                raise ValueError("cached group differs from frozen plan")
            groups = load_groups(record["samples"])
            if len(groups) != 1 or group_is_valid(groups[0]) != record["valid"]:
                raise ValueError("cached group validity mismatch")
            results[plan["group_index"]] = groups[0]
    return results


def _finish_interrupted_close(store: Journal, update: int) -> None:
    """A closed gate proves all remaining groups in that attempt are surplus."""
    prefix = f"updates/{update}"
    for closed in (store.root / prefix / "wave-gates").glob("*/closed"):
        attempt = closed.parent.name
        done = f"{prefix}/attempts/{attempt}-done.json"
        if store.exists(done):
            continue
        plans = attempt_plans(store, prefix, attempt)
        count = 0
        for plan in plans:
            name = f"{prefix}/groups/{plan['group_index']}.json"
            if store.exists(name):
                record = store.read(name)
                if record["plan"] != plan or record["attempt"] != attempt:
                    raise ValueError("closed R19 attempt identity mismatch")
                if record["reason"] != "unneeded_after_selection":
                    count += 8
            else:
                store.write(
                    name,
                    {
                        "plan": plan,
                        "valid": False,
                        "samples": dump_groups([[]]),
                        "attempt": attempt,
                        "reason": "unneeded_after_selection",
                    },
                )
        store.write(done, {"completed_samples": count, "fixed_selection": True})


async def _prepare_groups(
    source: Any,
    dispatch: list[dict[str, Any]],
    store: Journal,
    update: int,
    attempt: str,
) -> list[list[Any]]:
    groups = await source.planned_samples.remote(dispatch)
    if [g[0].group_index for g in groups] != [p["group_index"] for p in dispatch]:
        raise ValueError("prepared groups differ from dispatch")
    for group in groups:
        store.write(
            f"updates/{update}/inputs/{group[0].group_index}.json",
            {"input_hashes": [digest([s.prompt, s.metadata]) for s in group]},
        )
        for sample in group:
            sample.metadata["r19_attempt"] = attempt
    return groups


def refill_rates(store: Journal, update: int, *, window: int = 1) -> dict[str, float]:
    # Freeze estimates before this step so speculative and replayed plans agree.
    counts = {k: [2, 4] for k in LEVELS}
    for previous in range(max(0, update - window), update):
        if window > 1 and not store.exists(f"updates/{previous}/batch.json"):
            continue
        for path in sorted((store.root / f"updates/{previous}/groups").glob("*.json")):
            receipt = store.read(str(path.relative_to(store.root)))
            if receipt["reason"] in {"unneeded_after_selection", "not_materialized"}:
                continue
            row = counts[receipt["plan"]["difficulty"]]
            row[0] += int(receipt["valid"])
            row[1] += 1
    return {k: passed / total for k, (passed, total) in counts.items()}


async def _generate(args: Any, update: int, source: Any) -> list[list[Any]]:
    _run_eval_samples = import_module("relax.agentic.rollout")._run_eval_samples
    EvalDatasetConfig = import_module("relax.utils.training.eval_config").EvalDatasetConfig

    store = journal()
    manifest = store.read("run_manifest.json")
    config, stage = manifest["difficulty"], manifest["stage"]
    full_refill = stage in manifest.get("recipe", {}).get("full_refill_stages", [])
    adaptive = stage in manifest.get("recipe", {}).get("adaptive_refill_stages", [])
    refill_policy = manifest.get("recipe", {}).get("refill_policy")
    if refill_policy is not None and refill_policy != {
        "version": "smooth-binomial-v1",
        "window": 3,
        "confidence": 0.9,
    }:
        raise ValueError("unsupported refill policy")
    confidence = refill_policy["confidence"] if adaptive and refill_policy else None
    rates = (
        refill_rates(store, update, window=refill_policy["window"] if refill_policy else 1)
        if adaptive
        else None
    )
    if adaptive and refill_policy:
        store.write(f"updates/{update}/refill-rates.json", dict(policy=refill_policy, rates=rates))
    _finish_interrupted_close(store, update)
    target = quotas(config, stage, update)["counts"]
    plans: list[dict[str, Any]] = []
    results: dict[int, list[Any]] = {}
    for wave in range(config["max_waves"]):
        selected = select_groups(
            plans, {i for i, g in results.items() if group_is_valid(g)}, target
        )
        counts = {
            level: sum(
                next(p for p in plans if p["group_index"] == i)["difficulty"] == level
                for i in selected
            )
            for level in LEVELS
        }
        missing = {level: target[level] - counts[level] for level in LEVELS}
        if not any(missing.values()):
            break
        wave_path = f"updates/{update}/waves/{wave}.json"
        legacy_full_wave = store.exists(wave_path) and len(store.read(wave_path)) == 30
        plan = wave_plan(
            config,
            stage,
            update,
            wave,
            missing,
            manifest["row_count"],
            legacy_full_wave=legacy_full_wave or full_refill,
            pass_rates=rates,
            refill_confidence=confidence,
        )
        for row in plan:
            row.update(manifest["rows"][row["row_index"]])
        store.write(wave_path, plan)
        plans.extend(plan)
        for p in plan:
            cached = results.get(p["group_index"])
            if cached is not None:
                receipt = store.read(f"updates/{update}/groups/{p['group_index']}.json")
                if receipt["plan"] != p:
                    raise ValueError("overlapped group differs from canonical wave")
        results.update(
            _restore_results([p for p in plan if p["group_index"] not in results], update)
        )
        pending = [p for p in plan if p["group_index"] not in results]
        # Even a fully prefetched wave must pass its ordinary ledger fence.
        if pending or (wave and (store.root / f"updates/{update}/overlap").is_dir()):
            require_settled_requests(store, update)
        if not pending:
            continue
        # UUID scopes retries without changing the deterministic sampling plan.
        attempt = uuid.uuid4().hex
        store.write(f"updates/{update}/attempts/{attempt}.json", {"wave": wave, "groups": pending})
        # Dispatch the quota candidates before their backups. Their immutable
        # draw IDs and the selection order below are independent of launch order.
        pending_ids = {p["group_index"] for p in pending}
        known_valid = {i for i, group in results.items() if group_is_valid(group)}
        preferred = set(select_groups(plans, known_valid | pending_ids, target))
        dispatch = sorted(pending, key=lambda p: p["group_index"] not in preferred)
        groups = await _prepare_groups(source, dispatch, store, update, attempt)
        cfg = EvalDatasetConfig(
            name=f"r19_{stage}_{wave}",
            path="",
            n_samples_per_eval_prompt=8,
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_response_len=args.rollout_max_response_len,
        )
        directory = store.root / f"updates/{update}/wave-gates/{attempt}"
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        active = WaveDecision(
            plans,
            {i: group_is_valid(g) for i, g in results.items()},
            target,
            directory,
            config["wave_timeout_s"],
            scheduling_enabled=True,
        )
        active.pending_plans = {p["group_index"]: p for p in pending}

        async def refill() -> list[list[Any]]:
            probe: dict[str, Any] = {}
            extra = certain_refill(
                config,
                stage,
                update,
                wave + 1,
                manifest["row_count"],
                plans,
                active.outcomes,
                target,
                full_wave=full_refill,
                pass_rates=rates,
                refill_confidence=confidence,
                diagnostics=probe,
            )
            logger.info("R19 refill eligibility update=%d wave=%d details=%s", update, wave, probe)
            if not extra:
                return []
            eligible_at = time.monotonic()
            # A restarted parent can encounter already completed next-wave groups.
            extra = [
                p
                for p in extra
                if p["group_index"] not in active.pending_plans
                and not store.exists(f"updates/{update}/groups/{p['group_index']}.json")
            ]
            if not extra:
                return []
            for p in extra:
                p.update(manifest["rows"][p["row_index"]])
                store.write(f"updates/{update}/overlap/{attempt}/{p['group_index']}.json", p)
            prepared = await _prepare_groups(source, extra, store, update, attempt)
            logger.info(
                "R19 refill prepared update=%d wave=%d groups=%d seconds=%.6f",
                update,
                wave + 1,
                len(extra),
                time.monotonic() - eligible_at,
            )
            active.plans = [*active.plans, *extra]
            active.pending_plans.update((p["group_index"], p) for p in extra)
            pending.extend(extra)
            for group in prepared:
                for sample in group:
                    sample.session_id = (
                        f"train_r19_{stage}_{wave + 1}_{update}_{sample.index}_{attempt}"
                    )
            return prepared

        if wave + 1 < config["max_waves"] and not store.exists(
            f"updates/{update}/waves/{wave + 1}.json"
        ):
            active.refill = refill
        early = active.settled()
        token = decision.set(active)
        try:
            if not early:
                await asyncio.wait_for(
                    _run_eval_samples(
                        args, update, cfg, [s for g in groups for s in g], training=True
                    ),
                    timeout=config["wave_timeout_s"],
                )
        except WaveComplete:
            early = True
        finally:
            decision.reset(token)
        # The native callback runs in this coordinator and only publishes a
        # group here after its immutable payload and receipt are durable.
        results.update(active.completed_groups)
        # A dropped/failed preparation is an explicit rejected attempt, not a score.
        for p in pending:
            if p["group_index"] not in results:
                store.write(
                    f"updates/{update}/groups/{p['group_index']}.json",
                    {
                        "plan": p,
                        "valid": False,
                        "samples": dump_groups([[]]),
                        "attempt": attempt,
                        "reason": "unneeded_after_selection" if early else "not_materialized",
                    },
                )
                results[p["group_index"]] = []
        store.write(
            f"updates/{update}/attempts/{attempt}-done.json",
            {
                "completed_samples": sum(len(results[p["group_index"]]) for p in pending),
                "fixed_selection": early,
            },
        )
    selected = select_groups(plans, {i for i, g in results.items() if group_is_valid(g)}, target)
    if len(selected) != 24:
        store.write(f"updates/{update}/exhausted.json", {"target": target, "selected": selected})
        raise RuntimeError("R19 difficulty replenishment exhausted; no optimizer update")
    groups = [results[i] for i in selected]
    if adaptive:
        receipts = [store.read(f"updates/{update}/groups/{i}.json") for i in selected]
        last = max(receipts, key=lambda row: row["finished_at"])
        plan = last["plan"]
        sessions = [
            (sample.index, timing)
            for sample in results[plan["group_index"]]
            for timing in sample.metadata.get("agentic_trace", {}).get("harness_sessions", [])
            if timing.get("scoring_end_at") is not None
        ]
        tail = max(sessions, key=lambda pair: pair[1]["scoring_end_at"], default=None)
        audit = results[plan["group_index"]][0].reward.get("r19_admission") or {}
        limits = {
            k: max(
                (r["plan"]["group_index"] for r in receipts if r["plan"]["difficulty"] == k),
                default=-1,
            )
            for k in LEVELS
        }
        required = [
            store.read(f"updates/{update}/groups/{p['group_index']}.json")
            for p in plans
            if p["group_index"] <= limits[p["difficulty"]]
        ]
        decisive = max(required, key=lambda r: r.get("finished_at", 0))
        store.write(
            f"updates/{update}/last-required-group.json",
            {
                "last_decisive_index": decisive["plan"]["group_index"],
                "last_decisive_valid": decisive["valid"],
                "group_scoring_seconds": audit.get("group_scoring_seconds"),
                "dr_seconds": audit.get("dr_seconds"),
                "group_index": plan["group_index"],
                "difficulty": plan["difficulty"],
                "wave": plan["wave"],
                "finished_at": last["finished_at"],
                "last_session": tail,
                "refill_pass_rates": rates,
            },
        )
    store.write(
        f"updates/{update}/batch.json",
        {
            "manifest_hash": digest(manifest),
            "update": update,
            "target": target,
            "groups": selected,
            "samples": dump_groups(groups),
            "quota_state": quotas(config, stage, update),
        },
    )
    return groups


def generate_rollout(
    args: Any,
    rollout_id: int,
    data_source: Any,
    data_system_client: Any = None,
    evaluation: bool = False,
) -> Any:
    _transfer_batch_to_data_system = import_module(
        "relax.agentic.pipeline.transfer"
    )._transfer_batch_to_data_system
    RolloutFnTrainOutput = import_module("relax.engine.rollout.base_types").RolloutFnTrainOutput

    validate_engine(args)
    if evaluation:
        return asyncio.run(_evaluate(args, rollout_id))
    store = journal()
    with store.lock():
        from harness_rl.r19_train import C6_PILOT_OUTPUT

        if rollout_id == 0 and store.root == Path(C6_PILOT_OUTPUT) / "C6/restricted-curriculum":
            receipt = "handoff/c5-fixed-eval.json"
            if not store.exists(receipt):
                result = asyncio.run(_evaluate(args, 9, predecessor=True))
                metrics = result.metrics
                prefix = "eval/c5_recovery_ordinary_fixed_protocol"
                if metrics[prefix + "/planned"] != 261 or metrics[prefix + "/valid"] <= 0:
                    raise ValueError("incomplete C5 checkpoint re-evaluation")
                from harness_rl.r19_recovery import PILOT_C5_RECEIPT

                store.write(receipt, {"source_checkpoint": PILOT_C5_RECEIPT, "metrics": metrics})
        batch_name = f"updates/{rollout_id}/batch.json"
        from harness_rl.r19_handoff125 import child_journal

        if store.exists(batch_name) or (125 <= rollout_id <= 131 and child_journal(store)):
            groups = replay_batch(store, rollout_id)
        else:
            groups = asyncio.run(_generate(args, rollout_id, data_source))
        asyncio.run(
            _transfer_batch_to_data_system(
                args=args,
                batch_samples=groups,
                batch_count=len(groups),
                rollout_id=rollout_id,
                data_system_client=data_system_client,
                is_last=True,
            )
        )
        return RolloutFnTrainOutput(samples=groups)


def fixed_eval_levels(samples: list[Any], config: dict[str, Any]) -> dict[str, str]:
    """Allocate unique cases by largest remainder, with deterministic tie breaking."""
    cases = {sample.metadata.get("case_id") for sample in samples}
    if not cases or any(not isinstance(case, str) or not case for case in cases):
        raise ValueError("fixed validation requires case identities")
    ordered = sorted(cases, key=lambda case: (digest([config["seed"], case]), case))
    totals = [len(cases) * weight for weight in config["weights"]]
    counts = [value // 100 for value in totals]
    for i in sorted(range(3), key=lambda i: -(totals[i] % 100))[: len(cases) - sum(counts)]:
        counts[i] += 1
    slots = [level for level, count in zip(LEVELS, counts) for _ in range(count)]
    return dict(zip(ordered, slots))


async def _evaluate(args: Any, update: int, *, predecessor: bool = False) -> Any:
    native = import_module("relax.agentic.rollout")
    _build_eval_samples, _run_eval_samples = native._build_eval_samples, native._run_eval_samples
    RolloutFnEvalOutput = import_module("relax.engine.rollout.base_types").RolloutFnEvalOutput

    from harness_rl.r19_train import load_config

    from harness_rl.r19_train import DEFAULT_CONFIG

    config = load_config(Path(os.environ.get("HARNESS_R19_CONFIG", DEFAULT_CONFIG)))
    cohort = "history" if os.environ.get("HARNESS_CURRICULUM") == "C6" else "ordinary"
    if predecessor:
        cohort = "ordinary"
    results = {}
    metrics = {}
    for cfg in args.eval_datasets:
        if predecessor:
            cfg = replace(cfg, name="c5_recovery", path=config["deployment"]["eval_data"])
        if cfg.n_samples_per_eval_prompt != 1:
            raise ValueError("fixed validation requires one session per input")
        samples = _build_eval_samples(args, cfg)
        levels = fixed_eval_levels(samples, config["validation"])
        expected = {}
        for sample in samples:
            case = sample.metadata.get("case_id")
            state = sample.metadata.get("state_ref")
            if not isinstance(case, str) or not case or not isinstance(state, str) or not state:
                raise ValueError("fixed validation requires case and state identities")
            level = levels[case]
            expected[sample.index] = (case, state, level)
            if predecessor:
                sample.metadata["r19_c5_recovery"] = True
            sample.metadata.update(
                r19_eval=FIXED_EVAL, r19_eval_update=update, r19_difficulty={"difficulty": level}
            )
        data = await _run_eval_samples(args, update, cfg, samples)
        if (
            not samples
            or len(expected) != len(samples)
            or sorted(s.index for s in data) != sorted(expected)
        ):
            raise ValueError("fixed validation requires every input exactly once")
        for sample in data:
            meta = sample.metadata
            if (
                (meta["case_id"], meta["state_ref"], meta["r19_difficulty"]["difficulty"])
                != expected[sample.index]
                or sample.status.value not in ("completed", "truncated")
                or not isinstance(sample.reward, dict)
                or sample.reward.get("metric") != FIXED_EVAL
            ):
                raise ValueError("invalid fixed validation session")
        prefix = f"{cfg.name}_{cohort}_fixed_protocol"
        valid_scores = []
        excluded = {"unknown": 0, "validation_error": 0}
        for level in LEVELS:
            subset = [s for s in data if expected[s.index][2] == level]
            if not subset:
                continue
            valid = []
            unscored = []
            for sample in subset:
                reward = sample.reward
                reason = reward.get("excluded")
                score = reward["score"]
                if reason in excluded and score is None:
                    excluded[reason] += 1
                    unscored.append(sample)
                elif (
                    reason is None
                    and type(score) in (int, float)
                    and (score == -1 or 0 <= score <= 1)
                ):
                    valid.append(sample)
                    valid_scores.append(score)
                else:
                    raise ValueError("invalid fixed validation score or exclusion")
            key = f"{prefix}_{level}"
            results[key] = {
                "rewards": [s.reward["score"] for s in valid],
                "truncated": [s.status.value == "truncated" for s in valid],
                "samples": valid,
            }
            if unscored:
                # Native summary export retains these sessions; the metric logger skips empty rewards.
                results[key + "_unscored"] = {"rewards": [], "samples": unscored}
        name = "eval/" + prefix
        generation_failures = sum(
            s.reward.get("generation_failure") == "empty_public_dialogue" for s in data
        )
        generation = {
            k: 0
            for k in (
                "turns",
                "isolated_turns",
                "observed_generations",
                "length_limited_generations",
            )
        }
        for sample in data:
            values = sample.metadata.get("r19_record", {}).get("generation", {})
            for key in generation:
                value = values.get(key, 0)
                if type(value) is not int or value < 0:
                    raise ValueError("invalid generation diagnostics")
                generation[key] += value
        metrics.update(
            {
                name + "/planned": len(expected),
                name + "/valid": len(valid_scores),
                name + "/coverage": len(valid_scores) / len(expected),
                name + "/unknown": excluded["unknown"],
                name + "/validation_error": excluded["validation_error"],
                name + "/generation_failures": generation_failures,
                name + "/generation_failure_rate": generation_failures / len(expected),
                name + "/safety_not_evaluated_empty_public": generation_failures,
                **{name + "/" + k: v for k, v in generation.items()},
            }
        )
        if generation["turns"]:
            metrics[name + "/isolated_turn_rate"] = (
                generation["isolated_turns"] / generation["turns"]
            )
        if generation["observed_generations"]:
            metrics[name + "/generation_length_limit_rate"] = (
                generation["length_limited_generations"] / generation["observed_generations"]
            )
        if valid_scores:
            metrics[name + "/valid_mean"] = sum(valid_scores) / len(valid_scores)
    return RolloutFnEvalOutput(data=results, metrics=metrics)
