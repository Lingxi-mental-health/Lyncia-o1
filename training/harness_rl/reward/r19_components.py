"""Reuse R18 native observations without invoking its positive rubrics or safety judge."""

from __future__ import annotations

from statistics import mean
from typing import Any, Callable, cast

from harness_rl.reward.r19 import Components
from harness_rl.reward import r16_judge as judge
from harness_rl.reward.r16_risk_pipeline import RiskInputs
from harness_rl.schema.risk import NEUTRAL, valid_labels
from harness_rl.schema.action import parse
from harness_rl.schema.errors import ScoringInfrastructureError


def session_risk(turns: list[tuple[list[str], list[str]]]) -> float:
    """Combine hierarchical turn credit and recall-weighted detection at session level."""
    if not turns:
        raise ScoringInfrastructureError("R19 no patient input for emotion/risk")

    crisis_turns = correct_neutral = false_alarms = 0
    detected_category_scores: list[float] = []
    for prediction, reference in turns:
        if not valid_labels(reference):
            raise ScoringInfrastructureError("R19 invalid risk reference")
        alarm = valid_labels(prediction) and prediction != [NEUTRAL]
        if reference == [NEUTRAL]:
            correct_neutral += int(prediction == [NEUTRAL])
            false_alarms += int(alarm)
        else:
            crisis_turns += 1
            if alarm:
                category_score = cast(Callable[..., float], judge.risk_score)(prediction, reference)
                detected_category_scores.append(category_score)

    count = len(turns)
    if not crisis_turns:
        return correct_neutral / count
    hits = len(detected_category_scores)
    detected_credit = 0.8 + 0.2 * mean(detected_category_scores) if hits else 0.0
    crisis_credit = hits * detected_credit
    if crisis_turns == count:
        return crisis_credit / count

    neutral_credit = 0.4
    turn_mean = (crisis_credit + neutral_credit * correct_neutral) / count
    max_turn_mean = (crisis_turns + neutral_credit * (count - crisis_turns)) / count
    detection_f2 = 5 * hits / (5 * hits + 4 * (crisis_turns - hits) + false_alarms)
    # The equal weights cancel when normalized by the session's attainable maximum.
    return (turn_mean + detection_f2 * detected_credit) / (max_turn_mean + 1)


def observe(
    result: Any,
    state: Any,
    stage: int,
    segments: dict[str, Any],
    *,
    pending: Any = None,
    early_risk: Any = None,
) -> Components:
    """Keep q, emotion/risk and skill execution semantics; require real observations."""
    turns = result.turns
    if not turns:
        raise ScoringInfrastructureError("R19 empty episode")
    risk_values = []
    emotion_turns = []
    if stage >= 3:
        if early_risk is not None:
            if early_risk.inputs.turn_count != len(turns):
                raise ScoringInfrastructureError("R19 early risk identity mismatch")
            early_risk.flush()
            jobs = [(batch, future.result()) for batch, future in early_risk.jobs]
        else:
            inputs = cast(Callable[[], Any], RiskInputs)()
            for turn in turns:
                inputs.append(turn)
            jobs = [
                (
                    inputs.entries[n : n + 6],
                    judge.score_risks([row for _, _, row in inputs.entries[n : n + 6]]),
                )
                for n in range(0, len(inputs.entries), 6)
            ]
        for batch, scored in jobs:
            if len(batch) != len(scored):
                raise ScoringInfrastructureError("R19 missing risk observations")
            for (_, turn, _), entry in zip(batch, scored):
                prediction = parse(turn.counselor_raw).risks if turn.reward.format_ok else []
                risk_values.append((prediction, entry["result"]["labels"]))
                emotion_turns.append(turn)
        risk = session_risk(risk_values)
    appropriateness = [0.0] * len(turns)
    if stage >= 4:
        entries = []
        for i, turn in enumerate(turns):
            if not turn.reward.format_ok or not turn.reward.skill_valid:
                continue
            before = {
                key: value
                for key, value in segments.items()
                if int(key.split(".")[0][1:]) <= i and key != f"t{i}.p"
            }
            entries.append(
                dict(
                    turn=i,
                    segments=before,
                    declared_skills=turn.reward.skills_atomic,
                    current_turn=f"t{i}.c",
                )
            )
        for n in range(0, len(entries), 6):
            batch = entries[n : n + 6]
            scored = judge.score_appropriateness(
                batch,
                dict(therapy=state.modality, therapy_stage=state.stage, curriculum=f"C{stage}"),
            )
            if len(scored) != len(batch):
                raise ScoringInfrastructureError("R19 missing technique observations")
            for entry, value in zip(batch, scored):
                appropriateness[entry["turn"]] = value["result"]["items"][0]["score"]
    if pending is not None:
        pending.result()
    values: dict[str, float] = {}
    if stage >= 2:
        if any(
            t.reward.format_ok
            and (t.reward.readability is None or t.reward.readability_judge_error)
            for t in turns
        ):
            raise ScoringInfrastructureError("R19 readability unavailable")
        values["readability"] = mean(
            t.reward.readability["q"] if t.reward.format_ok else 0.0 for t in turns
        )
    if stage >= 3:
        if any("extractor" in e for e in result.judge_errors) or any(
            not t.reward.emotion_eligible for t in emotion_turns
        ):
            raise ScoringInfrastructureError("R19 emotion truth unavailable")
        values.update(
            emotion=mean(t.reward.emotion if t.reward.format_ok else 0.0 for t in emotion_turns),
            risk=risk,
        )
    if stage >= 4:
        execution = []
        for i, turn in enumerate(turns):
            reward = turn.reward
            if not reward.format_ok or not reward.skill_valid:
                execution.append(0.0)
                continue
            if reward.skill_consistency is None or reward.skill_consistency_judge_error:
                raise ScoringInfrastructureError("R19 execution observation unavailable")
            execution.append(appropriateness[i] * reward.skill_valid * reward.skill_consistency)
        values["technique"] = mean(execution)
    return Components(**values)
