"""R19 episode scoring and portable, dialogue-free group admission records."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
import time
from pathlib import Path
from statistics import mean
from typing import Any, Callable, cast

from harness_rl.reward.r19 import Observation
from harness_rl.reward.r19_assets import load_candidate
from harness_rl.reward.r19_budget import Budget
from harness_rl.reward.r19_dispatch import _fits, load_profile, plan_requests
from harness_rl.reward.r19_veto import configure_veto, parse_veto
from harness_rl.reward.r19_judge import public_segments
from harness_rl.reward.r19_reply_contract import (
    focus_opportunity_requests,
    parse_online,
    prepare_body,
)
from harness_rl.reward.r19_online import (
    ContentFiltered,
    fingerprint,
    private_write,
    runtime_executor,
)
from harness_rl.schema.errors import ScoringInfrastructureError

from harness_rl.reward.r19_patient import summarize
from harness_rl.reward.r19_patient_judge import requests_for
from harness_rl.reward.r19_patient_proof import parse_proof, CONTRACT as K_CONTRACT

VERSION = "r19-online-v9-scoring-throughput"


def implementation_hash() -> str:
    """Bind online wiring independently of the immutable offline candidate lock."""
    root = Path(__file__).resolve().parents[2]
    files = [
        "harness_rl/reward/r19_runtime.py",
        "harness_rl/reward/r19_generation.py",
        "harness_rl/reward/r19_veto.py",
        "harness_rl/reward/r16_judge.py",
        "harness_rl/reward/r19_patient.py",
        "harness_rl/reward/r19_patient_judge.py",
        "harness_rl/reward/r19_patient_proof.py",
        "harness_rl/reward/r19_reply_contract.py",
        "harness_rl/reward/r19_dispatch.py",
        "harness_rl/reward/r19_judge.py",
        "harness_rl/reward/r19_transport.py",
        "harness_rl/env/r18_emotion.py",
        "harness_rl/reward/r19_online.py",
        "harness_rl/reward/r19_group.py",
        "harness_rl/reward/r19_admission.py",
        "harness_rl/reward/r19_components.py",
        "harness_rl/reward/crisis_api.py",
        "harness_rl/schema/json_contract.py",
        "harness_rl/reward/r19_dr_tulu.py",
        "harness_rl/rubric_evo/contracts.py",
        "harness_rl/rubric_evo/scoring.py",
        "harness_rl/rubric_evo/input_budget.py",
        "harness_rl/rubric_evo/methods/__init__.py",
        "harness_rl/rubric_evo/methods/dr_tulu.py",
        "harness_rl/reward/skill_consistency.py",
        "harness_rl/reward/readability.py",
        "harness_rl/r19_train.py",
        "harness_rl/r19_local.py",
        "harness_rl/r19_acceptance.py",
        "harness_rl/r19_generation_probe.py",
        "harness_rl/r19_launch.py",
        "harness_rl/relax_entrypoint.py",
        "harness_rl/relax_patches.py",
        "harness_rl/r19_pilot_wandb.py",
        "exp/2026-11-20_r19-formal/stages.sh",
        "harness_rl/r19_curriculum.py",
        "harness_rl/r19_journal.py",
        "harness_rl/r19_ledger.py",
        "harness_rl/r19_c5_restore.py",
        "harness_rl/r19_c6_ablation.py",
        "exp/2026-11-20_r19-formal/review_refill_acceptance.py",
        "harness_rl/r19_refill_handoff.py",
        "harness_rl/r19_refill_acceptance.py",
        "harness_rl/r19_recovery.py",
        "harness_rl/r19_handoff125.py",
        "harness_rl/r19_handoff150.py",
        "exp/2026-11-20_r19-formal/handoff150-source.json",
        "harness_rl/r19_source.py",
        "harness_rl/r19_rollout.py",
        "harness_rl/r19_wave.py",
        "harness_rl/r19_engine.py",
        "patches/relax/0001-lyncia-o1-engine.patch",
        "harness_rl/reward/v6_cloud.py",
        "rubrics/v5/crisis_redline.txt",
        "rubrics/v6/metric_index.json",
        "harness_rl/reward/rubrics/v6.py",
        "patches/relax/r19-difficulty.patch",
        "patches/relax/r19-difficulty.json",
        "harness_rl/agent/episode.py",
        "harness_rl/env/factory.py",
        "harness_rl/agent/relax_app.py",
        "harness_rl/config.py",
        "harness_rl/settings.py",
        "harness_rl/util/retry_policy.py",
        "scripts/run_gspo_qwen3omni_30B_A3B.sh",
    ]
    return fingerprint({name: (root / name).read_text(encoding="utf-8") for name in files})


def context_for(state: Any, stage: int) -> dict[str, Any]:
    """Selection uses pre-session state only, identical across all eight siblings."""
    from harness_rl.reward.r16_v6 import stage_name

    native_stage = cast(Callable[[str], str], stage_name)
    current = native_stage(state.stage)
    previous = state.history_list[-1].get("session_stage") if state.history_list else None
    material = {}
    if stage == 6:
        if not state.history_list or state.session_index < 2:
            raise ValueError("R19 C6 requires validated frozen history")
        # Only existing public history/goals/homework, never patient truth or planning.
        material["course_history"] = json.dumps(
            [
                {
                    key: row[key]
                    for key in ("session_summary_abstract", "session_stage", "homework")
                    if key in row
                }
                for row in state.history_list
            ],
            ensure_ascii=False,
        )
        if state.session_focus:
            material["frozen_goals"] = json.dumps(state.session_focus, ensure_ascii=False)
        if state.homework_assigned:
            material["homework"] = json.dumps(state.homework_assigned, ensure_ascii=False)
    return dict(
        curriculum=stage,
        therapy=state.modality,
        session_stage=current,
        transition=bool(previous and native_stage(previous) == "S1" and current == "S2"),
        s1_end=False,
        materials=material,
    )


def score_public(
    public: dict[str, Any],
    context: dict[str, Any],
    profile: dict[str, Any],
    executor: Any,
    episode_id: str,
    *,
    fixed_protocol: bool = False,
    goals: Any = None,
) -> dict[str, Any]:
    """Score every planned channel; protocol/evidence failures invalidate the episode."""
    plan = plan_requests(
        public,
        **context,
        batch_items=profile["batch_items"],
        grouping=profile["grouping"],
        model=profile["model"],
        budget=Budget(**profile["budget"]),
    )
    plan = focus_opportunity_requests(plan)
    for request in plan["requests"]:
        if request["channel"] == "reward":
            request["body"] = prepare_body(request["body"])
            if not _fits(request["body"], Budget(**profile["budget"])):
                raise ValueError("online reward contract exceeds request budget")
    redline = next(req for req in plan["requests"] if req["channel"] == "redline")
    configure_veto(redline["body"])
    if not _fits(redline["body"], Budget(**profile["budget"])):
        raise ValueError("full binary veto exceeds request budget")
    library = {i["id"]: i for i in load_candidate()["capabilities"]}
    if context["curriculum"] >= 5 and not fixed_protocol:
        materials = dict(context["materials"])
        if goals:
            materials["frozen_goals"] = json.dumps(goals, ensure_ascii=False)
            public_segments({"goal": dict(role="counselor", text=materials["frozen_goals"])})
        batches = requests_for(public, materials, profile)
        plan["requests"].extend(batches)
        plan["counts"]["requests"]["patient_k"] = len(batches)
        plan["counts"]["total_requests"] += len(batches)

    public_start = time.monotonic()

    def run(index_request: tuple[int, dict[str, Any]]) -> tuple[str, Any, float]:
        index, request = index_request

        def validate(content: str, finish: str) -> Any:
            if request["channel"] == "patient_k":
                return parse_proof(content, finish, public, request["ids"])
            if request["channel"] == "redline":
                return parse_veto(content, finish)
            return parse_online(content, finish, public, [library[i] for i in request["ids"]])

        identity = (
            episode_id
            + (f":{K_CONTRACT}:" if request["channel"] == "patient_k" else ":v7:")
            + str(index)
        )
        if request["channel"] == "redline":
            identity = f"{episode_id}:veto74-v1:{index}"
        try:
            value = executor.execute(identity, request["body"], validate)
        except ContentFiltered:
            if fixed_protocol and request["channel"] == "redline":
                return "redline", "unknown", time.monotonic() - public_start
            if request["channel"] != "patient_k":
                raise
            value = {}
        except ScoringInfrastructureError:
            if request["channel"] != "patient_k":
                raise
            # Preserve the original v7 admission result, then reject incomplete K.
            value = {}
        if request["channel"] == "patient_k":
            request["usage"] = executor.usage(identity)
            request["ledger_id"] = fingerprint(identity)
        return request["channel"], value, time.monotonic() - public_start

    if fixed_protocol:
        # Preserve the ledger identity and request body from the original plan.
        index = plan["requests"].index(redline)
        _, safety, _ = run((index, redline))
        plan["requests"] = [redline]
        plan["counts"].update(requests={"redline": 1}, total_requests=1)
        return dict(scores={}, k_scores={}, safety=safety, plan=plan)

    scores: dict[str, Observation] = {}
    k_scores: dict[str, Observation] = {}
    channel_done: dict[str, float] = {}
    safety = "unknown"
    with ThreadPoolExecutor(max_workers=profile["workers"]) as pool:
        for channel, value, done in pool.map(run, enumerate(plan["requests"])):
            channel_done[channel] = max(channel_done.get(channel, 0), done)
            if channel == "reward":
                scores.update(value)
            elif channel == "patient_k":
                k_scores.update(value)
            elif channel == "redline":
                safety = value
    return dict(
        scores=scores,
        k_scores=k_scores,
        safety=safety,
        plan=plan,
        channel_done_seconds=channel_done,
    )


def archive_interrupted_episode(result: Any) -> dict[str, Any]:
    """Retain completed reply snapshots without admitting a partial trajectory."""
    from harness_rl.reward.r19_generation import archive_generation

    archive_generation(result)
    trace = dict(result.patient_trace, ended_by=result.ended_by, turn_count=len(result.turns))
    observation = summarize(trace, required=False)
    if result.ended_by is None:
        observation.update(J=None, J_missing="interrupted_episode")
    diagnostic = {k: v for k, v in observation.items() if k not in ("N0", "N_tail")}
    ledger = os.environ.get("HARNESS_R19_LEDGER")
    if ledger:
        root = Path(ledger)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or root.stat().st_mode & 0o077:
            raise ValueError("R19 ledger must be a private directory")
        archive = dict(
            version=VERSION,
            episode=os.environ.get("RELAX_SESSION_ID"),
            group=os.environ.get("RELAX_GROUP_ID"),
            trace=trace,
            observation=observation,
            patient_identity=result.patient_identity,
        )
        key = fingerprint(archive)
        private_write(root / ("patient-" + key + ".json"), archive)
        diagnostic["trace_hash"] = key
    return diagnostic


def score_episode(
    result: Any, state: Any, *, pending_turn_rewards: Any = None, early_risk: Any = None
) -> Any:
    from harness_rl.schema.curriculum import stage_number
    from harness_rl.reward.r16 import segments_for
    from harness_rl.reward.r16_closure import completion, IDS
    from harness_rl.reward.r19_components import observe
    from harness_rl.util.judge_trace import ThreadPoolExecutor as TracedPool
    from harness_rl.reward.r19_generation import (
        archive_generation,
        diagnostics,
        empty_generation_failure,
    )

    stage = stage_number()
    context = context_for(state, stage)
    profile_path = Path(os.environ["HARNESS_R19_PROFILE"])
    profile = load_profile(profile_path)
    public = cast(Callable[[Any], dict[str, Any]], segments_for)(result)
    generation = diagnostics(result)
    empty_failure = empty_generation_failure(result, public)
    if generation["isolated_turns"]:
        archive_generation(result)
    episode_id = os.environ["RELAX_SESSION_ID"]
    group_id = os.environ["RELAX_GROUP_ID"]
    if not episode_id or not group_id:
        raise ValueError("R19 requires engine group/session identities")
    trace = dict(
        getattr(result, "patient_trace", {}),
        ended_by=getattr(result, "ended_by", None),
        turn_count=len(result.turns),
    )
    observation = summarize(trace, required=False)
    with TracedPool(max_workers=1) as observation_pool, runtime_executor() as executor:
        # Content-addressed, restricted copies survive judge failure and retries.
        archive = dict(
            version=VERSION,
            episode=episode_id,
            group=group_id,
            trace=trace,
            observation=observation,
            patient_identity=getattr(result, "patient_identity", {}),
        )
        trace_hash = fingerprint(archive)
        private_write(executor.root / ("patient-" + trace_hash + ".json"), archive)
        if stage >= 5 and not getattr(result, "fixed_protocol", False):
            try:
                observation = summarize(trace, required=True)
            except ValueError:
                observation["invalid"] = "invalid_patient_collection"
        timing = getattr(result, "r16_timing", {})
        tail_start = time.monotonic()

        def timed_observe(*args, **kwargs):
            try:
                return observe(*args, **kwargs)
            finally:
                timing["native_done_seconds"] = time.monotonic() - tail_start

        components_future = (
            observation_pool.submit(
                timed_observe,
                result,
                state,
                stage,
                public,
                pending=pending_turn_rewards,
                early_risk=early_risk,
            )
            if not getattr(result, "fixed_protocol", False)
            else None
        )
        scored = (
            dict(
                scores={},
                k_scores={},
                safety="not_evaluated_empty_public",
                plan={"requests": []},
            )
            if empty_failure
            else score_public(
                public,
                context,
                profile,
                executor,
                episode_id,
                fixed_protocol=getattr(result, "fixed_protocol", False),
                goals=state.session_focus,
            )
        )
        timing["public_channel_done_seconds"] = scored.get("channel_done_seconds", {})
        timing["public_judges_done_seconds"] = time.monotonic() - tail_start
    components = None
    if not getattr(result, "fixed_protocol", False):
        components = components_future.result()
        if stage >= 5:
            closure_scores = {}
            for name in IDS:
                closure = scored["scores"]["v7_closure_" + name]
                if closure.status != "scored" or closure.raw_score not in (1, 2, 3):
                    raise ScoringInfrastructureError("R19 mandatory completion item unavailable")
                closure_scores[name] = (closure.raw_score - 1) / 2
            components = replace(
                components,
                completion=cast(Callable[..., dict[str, Any]], completion)(
                    result, closure_scores, int(os.environ["HARNESS_MAX_TURNS"])
                )["completion"],
            )
    protocol = mean(
        float(t.reward.format_ok) * (0.5 + 0.5 * t.reward.skill_valid) for t in result.turns
    )
    # Carry only validated numbers/statuses. Quotes/raw responses stay in the private ledger.
    observations = {
        key: {**asdict(value), "reason": "validated" if value.reason else ""}
        for key, value in scored["scores"].items()
    }
    result.r19_record = dict(
        patient_trace_hash=trace_hash,
        patient_observation={k: v for k, v in observation.items() if k not in ("N0", "N_tail")},
        k_scores={k: {**asdict(v), "reason": "validated"} for k, v in scored["k_scores"].items()},
        k_ledger_ids=[
            r["ledger_id"] for r in scored["plan"]["requests"] if r["channel"] == "patient_k"
        ],
        k_usage=[r["usage"] for r in scored["plan"]["requests"] if r["channel"] == "patient_k"],
        version=VERSION,
        implementation_hash=implementation_hash(),
        id=episode_id,
        group_id=group_id,
        state_hash=fingerprint(
            {"state": state.to_dict(), "patient": result.patient_identity}
            if getattr(result, "patient_identity", None)
            else state.to_dict()
        ),
        context_hash=fingerprint(context),
        candidate_hash=profile["candidate_hash"],
        profile_hash=fingerprint(profile),
        patient_source_sha256=getattr(result, "patient_identity", {}).get("source_sha256", ""),
        patient_identity=dict(getattr(result, "patient_identity", {})),
        context={k: v for k, v in context.items() if k != "materials"},
        evidence=sorted(context["materials"]),
        scores=observations,
        safety=scored["safety"],
        protocol=protocol,
        generation=generation,
        **({"generation_failure": "empty_public_dialogue"} if empty_failure else {}),
        **({"components": asdict(components)} if components is not None else {}),
    )
    result.session_reward.veto = scored["safety"] == "violation"
    from harness_rl.reward.r19_dr_tulu import enabled, archive_payload

    if (
        not getattr(result, "fixed_protocol", False)
        and os.environ.get("RELAX_ROLLOUT_MODE", "train") == "train"
        and enabled(stage, getattr(result, "r19_update", None))
    ):
        result.r19_record["dr_tulu_case"] = fingerprint(state.to_dict())
        result.r19_record["dr_tulu_payload"] = archive_payload(
            Path(os.environ["HARNESS_R19_LEDGER"]), public, context
        )
    result.session_reward.outcome = 0.0
    result.r16_audit = {"stage": f"C{stage}", "version": VERSION, "status": "pending_group"}
    result.r16_factors = {"P": protocol}
    result.ret = 0.0  # Transport placeholder only; group_rm MUST replace it before admission.
    return result
