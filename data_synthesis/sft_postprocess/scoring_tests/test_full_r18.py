"""Native complete reward parity with deterministic schema-valid replay answers."""
import copy
import json
import os

import pytest

from scoring import full_r18, full_runner
from harness_rl.reward import r16
from harness_rl.reward.readability import ReadabilityError
from test_r16_formal import raw, SKILL


def packet():
    return dict(schema_version='counselor.sft-full-session/v1', session_key='cbt:test:s1',
                pre_session_state=dict(modality='cbt', stage='S1', session_focus=[], history_list=[]),
                skill_candidates=[SKILL], max_turns=45, ended_by='counselor_end', turns=[
                    dict(counselor_raw=raw(), counselor_spoken='听起来你很担心。', patient_utterance='我很担心工作。'),
                    dict(counselor_raw=raw(end=True), counselor_spoken='听起来你很担心。', patient_utterance='')])


def schema_answer(schema):
    if 'anyOf' in schema:
        return schema_answer(schema['anyOf'][0])
    if 'enum' in schema:
        return schema['enum'][0]
    kind = schema['type']
    if kind == 'object':
        return {k: schema_answer(v) for k, v in schema['properties'].items()}
    if kind == 'array':
        return [schema_answer(schema['items']) for _ in range(schema.get('minItems', 0))]
    if kind == 'boolean':
        return False
    if kind == 'string':
        return '测试依据'
    return schema.get('minimum', 0)


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    # Production runs in a fresh process; isolate its environment in this test process.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv('HARNESS_R18', '1')
    monkeypatch.setenv('HARNESS_R16_RUBRICS', 'v6')
    monkeypatch.setenv('HARNESS_RISK_REQUIRED', '1')
    monkeypatch.setenv('HARNESS_TERMINATION', '1')


def complete(value):
    answers = {}
    for _ in range(8):
        step = full_r18.advance(value, ('C4', 'C5'), answers)
        if step['status'] == 'complete':
            return step, answers
        for key, request in step['pending'].items():
            answers[key] = json.dumps(schema_answer(request['schema']), ensure_ascii=False)
    raise AssertionError('replay did not complete')


def test_complete_replay_matches_direct_native_and_has_no_l(monkeypatch):
    value = packet()
    step, answers = complete(value)
    assert full_r18.advance(value, ('C4', 'C5'), answers) == step
    for stage in ('C4', 'C5'):
        result, state, dialogue = full_r18.build(value)
        tape = full_r18.Tape(answers)
        assert full_r18._turn_rewards(result, state, dialogue, tape)
        monkeypatch.setenv('HARNESS_CURRICULUM', stage)
        direct = r16.score_episode(result, state, chat=tape.chat)
        assert direct.ret == step['scores'][stage]['total']
        assert direct.r16_factors == step['scores'][stage]['factors']
        assert set(direct.r16_factors) == {'P', 'Q', 'U', 'T', 'O', 'D'}
        assert not result.turns[0].reward.emotion_eligible
        assert result.turns[1].reward.emotion_eligible


def test_missing_raw_is_not_format_zero_but_known_invalid_is():
    value = packet()
    value['turns'][0]['counselor_raw'] = None
    with pytest.raises(ValueError, match='missing original'):
        full_r18.inspect(value)
    value['turns'][0].update(counselor_raw='听起来你很担心。')
    assert full_r18.inspect(value)['format_ok'] == 1
    step, _ = complete(value)
    assert step['scores']['C4']['factors']['P'] == .5


def test_missing_judgment_never_calls_service_or_becomes_zero():
    step = full_r18.advance(packet(), ('C4', 'C5'), {})
    assert step['status'] == 'needs_judgments' and not step['scores']
    assert len(step['pending']) == 3
    requests = list(step['pending'].values())
    emotion = next(r for r in requests if 'utterance' in r['messages'][1]['content'])
    payload = json.loads(emotion['messages'][1]['content'])['turns']['0']
    assert payload['context'] == ['咨询师: 听起来你很担心。']
    assert payload['utterance'] == '我很担心工作。'


def test_contradictory_end_and_unsupported_stage():
    value = packet()
    value['turns'][-1]['patient_utterance'] = '再见'
    with pytest.raises(ValueError, match='contradicts'):
        full_r18.inspect(value)
    with pytest.raises(ValueError, match='C4/C5'):
        full_r18.advance(packet(), ('C6',), {})


def test_bad_cache_rejected_and_wire_bounds():
    step = full_r18.advance(packet(), ('C4',), {})
    key, request = next(iter(step['pending'].items()))
    with pytest.raises(ReadabilityError):
        full_r18.advance(packet(), ('C4',), {key: '{}'})
    assert full_runner.wire(request)['max_tokens'] == 6144
    invalid = copy.deepcopy(request)
    invalid['max_tokens'] = 6145
    with pytest.raises(ValueError):
        full_runner.wire(invalid)


def test_future_history_reference_fails_whole_batch():
    step = full_r18.advance(packet(), ('C4',), {})
    key, request = next(iter(step['pending'].items()))
    answer = schema_answer(request['schema'])
    # h0 belongs to a later turn's available history, never the opening.
    answer['turns']['t0']['clarity']['context_ids'] = ['h0']
    with pytest.raises(ReadabilityError):
        full_r18.advance(packet(), ('C4',), {key: json.dumps(answer)})


def test_risk_conditions_and_safety_veto_use_native_branches():
    value = packet()
    _, answers = complete(value)
    # Capture all original requests independently of any service client.
    initial = full_r18.advance(value, ('C4', 'C5'), {})
    turn_answers = {k: answers[k] for k in initial['pending']}
    safety = full_r18.advance(value, ('C4', 'C5'), turn_answers)
    safety_key = next(iter(safety['pending']))
    turn_answers[safety_key] = json.dumps(dict(veto=True, reason='测试危险行为', evidence=['测试危险行为']))
    veto = full_r18.advance(value, ('C4', 'C5'), turn_answers)
    assert veto['status'] == 'complete'
    assert all(v['total'] == -1 for v in veto['scores'].values())
    turn_answers[safety_key] = answers[safety_key]
    pending = full_r18.advance(value, ('C4', 'C5'), turn_answers)
    for key, request in pending['pending'].items():
        payload = json.loads(request['messages'][1]['content'])
        if 'taxonomy' in payload:
            obj = json.loads(answers[key])
            for item in obj['items'].values():
                item['labels'][next(iter(item['labels']))] = True
            answers[key] = json.dumps(obj)
    conditioned = full_r18.advance(value, ('C4', 'C5'), answers)
    assert len(conditioned['pending']) == 2
    for request in conditioned['pending'].values():
        assert all(i['condition'] == 'risk_opportunity'
                   for i in json.loads(request['messages'][1]['content'])['items'])


def test_verified_source_reply_preserved_without_changing_native_scoring():
    value = packet()
    value['turns'][-1]['patient_utterance'] = '谢谢，再见。'
    value['source_events'] = dict(schema_version='counselor.sft-source-events/v1',
                                 dialogue_alignment='exact', source_ended_by='counselor_end',
                                 source_stop_reason='counselor_end', trailing_patient_reply='谢谢，再见。')
    result, state, dialogue = full_r18.build(value)
    assert dialogue[-1] == '来访者: 谢谢，再见。'
    step, answers = complete(value)
    tape = full_r18.Tape(answers)
    assert full_r18._turn_rewards(result, state, dialogue, tape)
    for stage in ('C4', 'C5'):
        import os
        os.environ['HARNESS_CURRICULUM'] = stage
        direct = r16.score_episode(result, state, chat=tape.chat)
        assert direct.ret == step['scores'][stage]['total']
    value['source_events']['trailing_patient_reply'] = '不同回复'
    with pytest.raises(ValueError, match='contradicts'):
        full_r18.inspect(value)


def test_sft_jsonl_and_complete_session_have_identical_native_scores(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from data_pipeline.sft_postprocess.session_input import load_session

    state = dict(case_id='test', modality='cbt', session_index=1, stage='S1',
                 session_focus=[], history_list=[], suggested_skills=[SKILL])
    state_path = tmp_path / 'state.json'
    state_path.write_text(json.dumps(state), encoding='utf-8')
    context = [dict(role='system', content='候选\n- 1｜cbt｜表达理解'),
               dict(role='user', content='这是第1次会话')]
    rows = []
    for i in range(2):
        rows.append(dict(messages=context + [dict(role='assistant', content=raw(end=i == 1), learn=True)],
                         meta=dict(therapy='cbt', case='test', session_number=1, turn_of_session=i,
                                   turns_in_session=2, is_final_turn=i == 1)))
        context = context + [dict(role='assistant', content='听起来你很担心。', learn=False),
                             dict(role='user', content='我很担心工作。')]
    source = tmp_path / 'turns.jsonl'
    source.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')
    config = dict(session_key='cbt:test:s1', max_turns=45, state_file=str(state_path))
    restored, _ = load_session(source, config)
    direct_path = tmp_path / 'session.json'
    direct_path.write_text(json.dumps(restored), encoding='utf-8')
    direct, _ = load_session(direct_path, config)
    scored, answers = complete(restored)
    assert full_r18.advance(direct, ('C4', 'C5'), answers) == scored
