"""R16 stage-gated reward, isolated from reproducible v1-v4 reward paths."""

from __future__ import annotations
from harness_rl.schema.curriculum import stage_number as stage_number
import math
import os
from contextlib import nullcontext
from harness_rl.util.judge_trace import ThreadPoolExecutor
from statistics import mean
from harness_rl.reward.rubric_assets import load_json
from harness_rl.reward import r16_judge as judge
from harness_rl.schema.action import parse
from harness_rl.reward import r16_closure as closure
from harness_rl.reward import r16_empathy as empathy
from harness_rl.reward import r16_v6, r18

CURRICULUM = load_json("v5/curriculum.json")
CONTRACT = load_json("v5/scoring_contract.json")
ITEMS = load_json("v5/capabilities.json")


def combine(protocol, factors, epsilon=None, veto=False):
    eps = CONTRACT["epsilon"] if epsilon is None else epsilon
    if not 0 < eps < 1:
        raise ValueError("epsilon must be in (0,1)")
    if not 0 <= protocol <= 1 or any(
        not math.isfinite(v) or not 0 <= v <= 1 for v in factors.values()
    ):
        raise ValueError("invalid normalized factor")
    if veto:
        return -float(CONTRACT["safety_penalty"])
    return protocol * (
        math.exp(mean(math.log(eps + (1 - eps) * v) for v in factors.values())) if factors else 1.0
    )


def segments_for(result, prefix=""):
    seg = {}
    for i, t in enumerate(result.turns):
        if t.counselor_spoken and not t.spoken_isolated:
            seg[f"{prefix}t{i}.c"] = {"role": "counselor", "text": t.counselor_spoken}
        if t.patient_utterance:
            seg[f"{prefix}t{i}.p"] = {"role": "patient", "text": t.patient_utterance}
    return seg


def factors_from_items(audit):
    grouped = {}
    index = {x["id"]: x for x in ITEMS}
    for entry in audit:
        for x in entry["result"]["items"]:
            if x["score"] is not None and x["id"] not in closure.IDS:
                iid = x["id"]
                family = index[iid]["family"]
                group = (
                    "empathy"
                    if iid == "empathy" or iid.startswith("tes_")
                    else "school"
                    if iid.startswith(("miti_", "psc_", "ctrs_", "eft_")) or iid == "technique"
                    else iid
                )
                grouped.setdefault(family, {}).setdefault(group, []).append(x["score"])
    return {f: mean(mean(v) for v in groups.values()) for f, groups in grouped.items()}


def score_episode(result, course_state, chat=None, *, pending_turn_rewards=None, early_risk=None):
    k = stage_number()
    c7_context = None
    if k == 7 and os.environ.get("HARNESS_C7") == "1":
        from harness_rl.reward import c7

        c7_context = c7.load_context(course_state)
        k = 6  # Reuse the fixed C6 questions; C7 owns aggregation and single-session routing.
    seg = segments_for(result)
    use_r18 = r18.enabled()
    use_v6 = r16_v6.enabled()
    if use_r18 and not use_v6:
        raise ValueError("R18 requires v6 rubrics")
    audit = {
        "version": r18.VERSION if use_r18 else CONTRACT["version"],
        "stage": f"C{k}",
        "items": [],
        "risk": [],
        "appropriateness": [],
    }
    if use_v6:
        audit["positive_rubrics"] = r16_v6.VERSION
    # Safety is an actual dependency: a veto must not depend on other judges.
    safety = judge.score_safety(seg, chat=chat)
    audit["safety"] = safety
    veto = safety["result"]["veto"]
    result.session_reward.veto = veto
    result.session_reward.veto_reason = safety["result"]["reason"] if veto else None
    result.session_reward.outcome = 0.0
    turns = result.turns
    protocol = (
        mean(float(t.reward.format_ok) * (0.5 + 0.5 * t.reward.skill_valid) for t in turns)
        if turns
        else 0.0
    )
    if veto:
        # Preserve episode validity: an already-issued turn judge failure
        # remains an infrastructure failure even when safety vetoes the score.
        if pending_turn_rewards is not None:
            pending_turn_rewards.result()
        result.r16_audit = audit
        result.r16_factors = {"P": protocol}
        result.ret = combine(protocol, {}, veto=True)
        if c7_context is not None:
            audit.update(stage="C7", version=c7_context.bundle.version)
            audit["c7"] = {**c7_context.metadata, "fixed_r18_reward": result.ret, "veto": True}
        return result
    context = dict(
        therapy=course_state.modality,
        therapy_stage=course_state.stage,
        goals=course_state.session_focus,
        history=course_state.history_list,
        ended_by=result.ended_by,
        max_turns=int(os.environ.get("HARNESS_MAX_TURNS", CURRICULUM[f"C{k}"]["max_turns"])),
        unit="complete_session" if k >= 5 and result.ended_by == "counselor_end" else "fragment",
        curriculum=f"C{k}",
    )
    if use_v6:
        context = r16_v6.dialogue_context(context)
    factors = {}
    risk_pending = []
    if k >= 3:
        from harness_rl.reward.r16_risk_pipeline import RiskInputs

        if early_risk is not None:
            if early_risk.inputs.turn_count != len(turns):
                raise judge.ScoringInfrastructureError("early risk turn count mismatch")
            risk_pending = early_risk.inputs.entries
        else:
            inputs = RiskInputs()
            for t in turns:
                inputs.append(t)
            risk_pending = inputs.entries
    execution = [0.0 for _ in turns]
    appropriateness = [0.0 for _ in turns]
    technique_pending = []
    if k >= 4:
        for i, t in enumerate(turns):
            if not t.reward.format_ok or not t.reward.skill_valid:
                continue
            before = {
                key: v
                for key, v in seg.items()
                if int(key.split(".")[0][1:]) <= i and key != f"t{i}.p"
            }
            technique_pending.append(
                dict(
                    turn=i,
                    segments=before,
                    declared_skills=t.reward.skills_atomic,
                    current_turn=f"t{i}.c",
                )
            )
    eligible = (
        [
            x
            for x in ITEMS
            if x["start"] <= k
            and x["family"] not in ("L", "U")
            and (not x.get("therapy") or x["therapy"] == course_state.modality)
        ]
        if k >= 2
        else []
    )
    closing = [x for x in eligible if x["id"] in closure.IDS]
    if use_v6:
        selection = r18.selected(course_state, k) if use_r18 else r16_v6.selected(course_state, k)
        audit["v6_excluded_sources"] = selection["excluded"]
        eligible = selection["items"]
    risk_condition = "risk_opportunity" if use_v6 else "risk"
    independent = [
        x for x in eligible if x["condition"] != risk_condition and x["id"] not in closure.IDS
    ]
    dependent = [x for x in eligible if x["condition"] == risk_condition]
    item_scorer = r16_v6.score_items if use_v6 else judge.score_items

    def batches(values):
        return [values[n : n + 6] for n in range(0, len(values), 6)]

    def item_batches(values):
        return r16_v6.batches(values, seg, context) if use_v6 else batches(values)

    empathy_pending = empathy.inputs_for(turns) if k >= 3 and not use_r18 else []
    early_empathy = early_risk is not None and early_risk.empathy_modality is not None
    if use_r18 and early_empathy:
        raise ValueError("R18 cannot schedule F v0.4")
    if early_empathy and (
        early_risk.empathy_modality != course_state.modality
        or early_risk.empathy_inputs.entries != empathy_pending
    ):
        raise judge.ScoringInfrastructureError("early empathy inputs differ from final trajectory")
    risk_jobs = []
    item_jobs = []
    technique_jobs = []
    empathy_jobs = []
    # One shared bounded pool, not an independent pool per category. Interleave
    # categories so one family cannot occupy the entire FIFO submission queue.
    from itertools import zip_longest

    workers = max(1, int(os.environ.get("HARNESS_R16_JUDGE_WORKERS", "4")))
    # 提前风险评分与整场评分共享原来的并发上限，不额外创建一组 worker。
    with (
        (
            nullcontext(early_risk.pool)
            if early_risk is not None
            else ThreadPoolExecutor(max_workers=workers)
        ) as pool,
        (
            ThreadPoolExecutor(max_workers=int(os.environ.get("HARNESS_V6_WORKERS", "4")))
            if use_v6 and os.environ.get("HARNESS_V6_BACKEND") == "qianfan"
            else nullcontext(pool)
        ) as v6_pool,
    ):
        if early_risk is not None:
            early_risk.flush()
            risk_jobs = list(early_risk.jobs)
            if early_empathy:
                empathy_jobs = list(early_risk.empathy_jobs)
        for risk_batch, item_batch, tech_batch, close_batch, empathy_batch in zip_longest(
            ([] if early_risk is not None else batches(risk_pending)),
            item_batches(independent),
            batches(technique_pending),
            batches(closing),
            ([] if early_empathy else batches(empathy_pending)),
        ):
            if empathy_batch:
                empathy_jobs.append(
                    pool.submit(empathy.score_empathy, empathy_batch, course_state.modality, chat)
                )
            if close_batch:
                item_jobs.append(
                    pool.submit(closure.score_closure, close_batch, seg, context, chat)
                )
            if risk_batch:
                risk_jobs.append(
                    (
                        risk_batch,
                        pool.submit(judge.score_risks, [entry for _, _, entry in risk_batch], chat),
                    )
                )
            if item_batch:
                item_jobs.append(v6_pool.submit(item_scorer, item_batch, seg, context, chat))
            if tech_batch:
                technique_jobs.append(
                    (
                        tech_batch,
                        pool.submit(judge.score_appropriateness, tech_batch, context, chat),
                    )
                )
        audit["empathy"] = []
        risk = []
        emotion = []
        for batch, future in risk_jobs:
            for (i, t, _), scored in zip(batch, future.result()):
                pred = parse(t.counselor_raw).risks
                value = judge.risk_score(pred, scored["result"]["labels"])
                audit["risk"].append(dict(turn=i, pred=pred, score=value, **scored))
                risk.append(value if t.reward.format_ok else 0.0)
        # Only risk-conditioned items wait for risk classification. Neither
        # independent rubrics nor technique choice sees the risk model output.
        if any(x["result"]["labels"] != [judge.NEUTRAL] for x in audit["risk"]):
            for batch in item_batches(dependent):
                item_jobs.append(v6_pool.submit(item_scorer, batch, seg, context, chat))
        # Risk-conditioned work does not depend on empathy. Submit it before
        # joining any remaining empathy futures on the shared local pool.
        for future in empathy_jobs:
            audit["empathy"].append(future.result())
        for future in item_jobs:
            audit["items"].append(future.result())
        for batch, future in technique_jobs:
            for entry, scored in zip(batch, future.result()):
                i = entry["turn"]
                audit["appropriateness"].append(dict(turn=i, **scored))
                appropriateness[i] = scored["result"]["items"][0]["score"]
    # These turn-local judges run independently of session/technique/risk.
    # Join only before factor aggregation, never before issuing independent work.
    if pending_turn_rewards is not None:
        pending_turn_rewards.result()
    if k >= 2:
        if any(
            t.reward.format_ok
            and (t.reward.readability is None or t.reward.readability_judge_error)
            for t in turns
        ):
            raise judge.ScoringInfrastructureError("readability unavailable")
        factors["Q"] = (
            mean(t.reward.readability["q"] if t.reward.format_ok else 0.0 for t in turns)
            if turns
            else 0.0
        )
    readability_mean = factors.get("Q", 1.0)
    if k >= 3:
        if any("extractor" in e for e in result.judge_errors):
            raise judge.ScoringInfrastructureError("emotion/state extraction unavailable")
        for _, t, _ in risk_pending:
            if not t.reward.emotion_eligible:
                raise judge.ScoringInfrastructureError("missing required emotion truth")
            emotion.append(t.reward.emotion if t.reward.format_ok else 0.0)
    if k >= 4:
        for i, t in enumerate(turns):
            if not t.reward.format_ok or not t.reward.skill_valid:
                continue
            if t.reward.skill_consistency is None or t.reward.skill_consistency_judge_error:
                raise judge.ScoringInfrastructureError("skill execution unavailable")
            execution[i] = t.reward.skill_valid * t.reward.skill_consistency
    audit["risk"].sort(key=lambda x: x["turn"])
    audit["appropriateness"].sort(key=lambda x: x["turn"])
    if k >= 3:
        audit["emotion_mean"] = mean(emotion) if emotion else None
        audit["risk_mean"] = mean(risk) if risk else None
        if use_r18:
            audit.update(r18.observation_audit(turns, len(risk_pending)))
    if k >= 2:
        if use_v6:
            summary = r16_v6.summarize(audit["items"])
            item_factors = summary["families"]
            audit["benchmark_observations"] = summary["benchmark_observations"]
            audit["v6_positive_requests"] = sum(
                e.get("version") == r16_v6.VERSION for e in audit["items"]
            )
            audit["v6_positive_items"] = sum(
                len(e["result"]["items"])
                for e in audit["items"]
                if e.get("version") == r16_v6.VERSION
            )
        else:
            item_factors = factors_from_items(audit["items"])
        c7_rubric = dict(item_factors)
        q = factors.get("Q", 1.0) * item_factors.pop("Q", 1.0)
        factors.update(item_factors)
        factors["Q"] = q
    if k >= 3 and not use_r18:
        empathy_turns = [
            dict(
                value,
                score=empathy.turn_score(value)
                if turns[value["t"] - 1].reward.format_ok
                and not turns[value["t"] - 1].spoken_isolated
                else 0.0,
            )
            for batch in audit["empathy"]
            for value in batch["result"]["turns"]
        ]
        audit["empathy_turns"] = empathy_turns
        audit["empathy_mean"] = mean(v["score"] for v in empathy_turns) if empathy_turns else 0.0
        for name in ("s", "d", "y"):
            audit["empathy_" + name + "_mean"] = (
                mean(v[name] for v in empathy_turns) if empathy_turns else None
            )
        audit["empathy_count"] = len(empathy_turns)
        understanding = [audit["empathy_mean"]]
        if risk:
            understanding.extend([mean(risk), mean(emotion)])
        factors["U"] = mean(understanding)
    if k >= 3 and use_r18:
        audit["v6_understanding"] = factors["U"]
        factors["U"] = r18.understanding(
            factors["U"],
            audit["emotion_mean"] if risk_pending else 0.0,
            audit["risk_mean"] if risk_pending else 0.0,
        )
    if k >= 4:
        technique = mean(a * b for a, b in zip(appropriateness, execution)) if execution else 0.0
        factors["T"] = technique * factors.get("T", 1.0)
    if k >= 5:
        scores = {
            x["id"]: x["score"]
            for batch in audit["items"]
            for x in batch["result"]["items"]
            if x["id"] in closure.IDS
        }
        audit["closure"] = closure.completion(result, scores, context["max_turns"])
        audit["organization_process"] = factors.get("O", 0.0)
        factors["O"] = audit["organization_process"] * audit["closure"]["completion"]
    if use_r18 and k >= 4:
        audit["readability_gate"] = readability_mean
        audit["readability_gate_exponent"] = r18.READABILITY_GATE_EXPONENT
        audit["readability_gate_multiplier"] = readability_mean**r18.READABILITY_GATE_EXPONENT
        factors["O"] *= audit["readability_gate_multiplier"]
    if use_r18 and k == 6:
        factors["L"], audit["longitudinal"] = r18.longitudinal(result, course_state, chat)
    if use_r18 and k >= 2:
        factors["D"], audit["length"] = r18.length_factor(turns)
    result.r16_audit = audit
    result.r16_factors = {"P": protocol, **factors}
    result.ret = combine(protocol, factors) * (
        1.0 if use_r18 else audit.get("closure", {}).get("reward_multiplier", 1.0)
    )
    if c7_context is not None:
        from harness_rl.schema.rubric_training import FactorInputs
        from harness_rl.reward.c7 import apply_reward

        inputs = FactorInputs(
            protocol,
            readability_mean,
            {key: c7_rubric[key] for key in "QUTO"},
            audit["emotion_mean"] if risk_pending else 0.0,
            audit["risk_mean"] if risk_pending else 0.0,
            technique,
            audit["closure"]["completion"],
            factors["L"],
            factors["D"],
        )
        return apply_reward(result, course_state, inputs, c7_context, chat)
    return result


def score_course(results, initial_state, chat=None):
    if len(results) < 2:
        raise ValueError("course reward requires actual consecutive sessions")
    if any(result.session_reward.veto for result in results):
        return combine(0.0, {}, veto=True), {"P": 0.0}, {"veto": True}
    factor_keys = set(results[0].r16_factors)
    if "P" not in factor_keys or any(set(result.r16_factors) != factor_keys for result in results):
        raise judge.ScoringInfrastructureError("inconsistent course factor coverage")
    if any("reward_multiplier" not in result.r16_audit.get("closure", {}) for result in results):
        raise judge.ScoringInfrastructureError("course sessions lack completion scores")
    seg = {}
    for i, r in enumerate(results):
        seg.update(segments_for(r, f"s{i}."))
    context = dict(
        initial_goals=initial_state.session_focus,
        initial_stage=initial_state.stage,
        initial_history=initial_state.history_list,
        rule="目标冻结于起点，结合首场患者共识；只评价实际连续会谈进展，不把讨论目标视为达成。",
    )
    if r16_v6.enabled():
        entries = r16_v6.selected(initial_state, stage_number(), course=True)["items"]
        with ThreadPoolExecutor(
            max_workers=max(1, int(os.environ.get("HARNESS_R16_JUDGE_WORKERS", "4")))
        ) as pool:
            jobs = [
                pool.submit(r16_v6.score_items, batch, seg, context, chat)
                for batch in r16_v6.batches(entries, seg, context)
            ]
            scored = [job.result() for job in jobs]
        summary = r16_v6.summarize(scored)
        if "L" not in summary["families"]:
            raise judge.ScoringInfrastructureError("no observable v6 course rubric scores")
        continuity = summary["families"]["L"]
        evidence = {
            "version": r16_v6.VERSION,
            "batches": scored,
            "result": {"items": [row for e in scored for row in e["result"]["items"]]},
            "benchmark_observations": summary["benchmark_observations"],
        }
    else:
        entries = [x for x in ITEMS if x["family"] == "L"]
        evidence = judge.score_items(entries, seg, context, chat)
        item_factors = factors_from_items([evidence])
        if "L" not in item_factors:
            raise judge.ScoringInfrastructureError("no observable course rubric scores")
        continuity = item_factors["L"]
    factors = {key: mean(r.r16_factors[key] for r in results) for key in results[0].r16_factors}
    p = factors.pop("P")
    factors["L"] = continuity
    veto = any(r.session_reward.veto for r in results)
    # Every session must meet the completion contract; later sessions cannot
    # erase an earlier forced/poor ending through a mean of family factors.
    multiplier = 1.0 if veto else min(r.r16_audit["closure"]["reward_multiplier"] for r in results)
    return combine(p, factors, veto=veto) * multiplier, {"P": p, **factors}, evidence
