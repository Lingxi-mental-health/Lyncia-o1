"""Offline replay of complete R18 C4/C5 rewards using native judge entrypoints.

No service client lives here. A request tape suspends evaluation at missing
judgments; cached raw answers pass through the original native validators.
"""
from __future__ import annotations

import os
from threading import Lock
from types import SimpleNamespace

import jsonschema

from scoring.online_transport import fingerprint, strict_payload


class MissingJudgment(BaseException):
    """Suspend native evaluation without entering its Exception retry loops."""


class Tape:
    def __init__(self, answers: dict):
        self.answers = answers
        self.pending: dict = {}
        self.used: set = set()
        self.lock = Lock()

    def chat(self, messages: list, *, max_tokens: int = 6144,
             response_format: dict, **unused: object) -> str:
        schema = response_format['json_schema']['schema']
        request = dict(messages=messages, schema=schema, max_tokens=max_tokens)
        key = fingerprint(request)
        with self.lock:
            self.used.add(key)
            if key not in self.answers:
                self.pending[key] = request
                raise MissingJudgment()
        raw = self.answers[key]
        jsonschema.validate(strict_payload(raw), schema)
        return raw


def build(packet: dict) -> tuple:
    from harness_rl.agent.episode import EpisodeResult, TurnLog
    from harness_rl.reward import verifier
    from harness_rl.reward.skill_valid import SessionSkillValidator
    from harness_rl.schema.action import parse
    from harness_rl.reward.r16_judge import NEUTRAL

    if packet.get('schema_version') != 'counselor.sft-full-session/v1':
        raise ValueError('unsupported complete-session input contract')
    state = SimpleNamespace(**packet['pre_session_state'])
    for field in ('modality', 'stage', 'session_focus', 'history_list'):
        if not hasattr(state, field):
            raise ValueError('missing pre-session state: ' + field)
    validator = SessionSkillValidator(packet['skill_candidates'], state.modality)
    rows = packet['turns']
    cap = packet['max_turns']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 45:
        raise ValueError('full smoke requires 1..45 original turns')
    if type(cap) is not int or not 1 <= cap <= 45:
        raise ValueError('explicit evaluation turn cap required')
    if packet['ended_by'] not in ('counselor_end', 'turn_cap', 'patient_farewell', 'context_budget'):
        raise ValueError('unmapped termination event')
    result = EpisodeResult(packet['session_key'], session_reward=verifier.SessionReward(0.),
                           ended_by=packet['ended_by'])
    dialogue, latest = [], ''
    for i, row in enumerate(rows):
        if any(not isinstance(row.get(k), str) for k in
               ('counselor_raw', 'counselor_spoken', 'patient_utterance')):
            raise ValueError('missing original raw output or observed speech/event')
        action = parse(row['counselor_raw'])
        if action.spoken != row['counselor_spoken']:
            raise ValueError('native speech differs from observed transcript')
        if action.spoken_isolated and row['patient_utterance']:
            raise ValueError('isolated output cannot cause a patient response')
        if not latest and action.risks != [NEUTRAL]:
            action.violations.append('opening_risk_must_be_neutral')
        reward = verifier.score_turn(action, None, skill_validator=validator)
        turn = TurnLog(row['counselor_raw'], action.spoken, row['patient_utterance'], '',
                       action.emotion, reward, ctx_len=len(dialogue),
                       pred_emotions=action.emotions, spoken_isolated=action.spoken_isolated)
        result.turns.append(turn)
        if not action.spoken_isolated:
            dialogue.append('咨询师: ' + action.spoken)
            if row['patient_utterance']:
                dialogue.append('来访者: ' + row['patient_utterance'])
                latest = row['patient_utterance']
        if i < len(rows) - 1 and action.wants_end and action.format_ok:
            raise ValueError('valid end event before the final recorded turn')
    last = result.turns[-1]
    events = packet.get('source_events') or {}
    observed_trailing_reply = (
        events.get('schema_version') == 'counselor.sft-source-events/v1'
        and events.get('dialogue_alignment') == 'exact'
        and events.get('source_ended_by') == 'counselor_end'
        and events.get('source_stop_reason') == 'counselor_end'
        and events.get('trailing_patient_reply') == last.patient_utterance)
    if result.ended_by == 'counselor_end' and (
            (last.patient_utterance and not observed_trailing_reply)
            or not parse(last.counselor_raw).wants_end):
        raise ValueError('counselor-end event contradicts terminal output')
    return result, state, dialogue


def inspect(packet: dict) -> dict:
    result, _, _ = build(packet)
    return dict(turns=len(result.turns), format_ok=sum(t.reward.format_ok for t in result.turns),
                skill_valid=sum(t.reward.skill_valid == 1 for t in result.turns),
                isolated=sum(t.spoken_isolated for t in result.turns), ended_by=result.ended_by,
                max_turns=packet['max_turns'], full_input_ready=True,
                format_violations=[dict(turn=i, violations=t.reward.violations)
                                   for i, t in enumerate(result.turns) if not t.reward.format_ok])


def _turn_rewards(result: object, state: object, dialogue: list, tape: Tape) -> bool:
    from harness_rl.reward import readability, skill_consistency, verifier
    from harness_rl.env.r18_emotion import extract_batch

    missing = False
    for module in (readability, skill_consistency):
        eligible = [t for t in result.turns if t.reward.format_ok
                    and (module is readability or t.reward.skill_valid)]
        for start in range(0, len(eligible), 6):
            batch = eligible[start:start + 6]
            entries = [dict(dialogue='\n'.join(dialogue[:t.ctx_len]), spoken=t.counselor_spoken)
                       for t in batch]
            if module is skill_consistency:
                for entry, turn in zip(entries, batch):
                    entry.update(skills=turn.reward.skills_atomic, modality=state.modality,
                                 stage=state.stage, goals='\n'.join(state.session_focus))
            _, _, form = module.prepare_batch_request(entries)
            def chat(messages: list, form: dict = form) -> str:
                return tape.chat(messages, response_format=form, max_tokens=6144)
            try:
                values = module.score_turns(entries, chat=chat)
            except MissingJudgment:
                missing = True
                continue
            for turn, value in zip(batch, values):
                if module is readability:
                    turn.reward.readability = value
                else:
                    turn.reward.skill_consistency = value.score
                    turn.reward.skill_consistency_details = value.items
    # Same previous-patient alignment as episode._extract_hidden_state; no
    # future counselor output is included in a patient's extraction context.
    entries, truth_indices, latest = [], [], None
    for i, turn in enumerate(result.turns):
        truth_indices.append(latest)
        if not turn.spoken_isolated and turn.patient_utterance.strip():
            entries.append(dict(_turn=i, context=dialogue[:turn.ctx_len + 1],
                                utterance=turn.patient_utterance))
            latest = i
    truths = {}
    for start in range(0, len(entries), 6):
        batch = entries[start:start + 6]
        try:
            values = extract_batch(batch, chat=tape.chat)
        except MissingJudgment:
            missing = True
            continue
        truths.update({entry['_turn']: value['emotions'] for entry, value in zip(batch, values)})
    if not missing:
        for turn, index in zip(result.turns, truth_indices):
            truth = truths.get(index, [])
            turn.truth_emotions = truth
            turn.truth_emotion = truth[0][0] if truth else ''
            turn.reward.emotion_eligible = bool(truth)
            turn.reward.emotion = verifier.emotion_reward(turn.pred_emotions, turn.pred_emotion, truth or None)
    return not missing


def advance(packet: dict, stages: tuple[str, ...], answers: dict) -> dict:
    """Return original requests still needed, or the actual native total/audit."""
    from harness_rl.reward import r16

    if not stages or any(s not in ('C4', 'C5') for s in stages):
        raise ValueError('full-session adapter supports C4/C5 only; L is excluded')
    os.environ.update(HARNESS_V6_BACKEND='qianfan', HARNESS_R16_JUDGE_WORKERS='1',
                      HARNESS_V6_WORKERS='1', HARNESS_JUDGE_RETRIES='0',
                      HARNESS_REQUEST_RETRIES='0', HARNESS_MAX_TURNS=str(packet['max_turns']))
    tape = Tape(answers)
    result, state, dialogue = build(packet)
    ready = _turn_rewards(result, state, dialogue, tape)
    scores = {}
    if ready:
        for stage in stages:
            os.environ['HARNESS_CURRICULUM'] = stage
            try:
                r16.score_episode(result, state, chat=tape.chat)
            except MissingJudgment:
                continue
            scores[stage] = dict(total=result.ret, factors=result.r16_factors, audit=result.r16_audit)
    return dict(status='complete' if len(scores) == len(stages) else 'needs_judgments',
                scores=scores, pending=tape.pending, used=sorted(tape.used))
