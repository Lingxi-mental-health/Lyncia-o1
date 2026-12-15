"""No network: native validation parity, one-shot receipts and bounded dispatch."""
import json
from types import SimpleNamespace

import httpx
from openai import APIConnectionError
import pytest

from scoring import online_r18
from harness_rl.reward import readability, skill_consistency
from scoring.online_runner import _score, validate_limits
from scoring.online_transport import OneShotTransport, strict_payload, usage_summary, wire_request


def prepared():
    current, history, messages, form = readability.prepare_request('来访者: 有点累', '听起来很辛苦。')
    return dict(messages=messages, schema=form['json_schema']['schema'], max_tokens=1024,
                dimension='readability', validation=dict(current=current, history=history,
                spoken='听起来很辛苦。', dialogue='来访者: 有点累'))


def valid_payload():
    return {'clarity': dict(finding='clear', score=1, evidence_ids=[], context_ids=[]),
            'load_fit': dict(finding='fit', score=1, evidence_ids=[], context_ids=[])}


def receipt(payload, finish='stop'):
    return dict(status='received', response={'choices': [dict(finish_reason=finish,
                message={'content': payload if isinstance(payload, str) else json.dumps(payload)})]})


def test_wire_preserves_native_prompt_and_keeps_schema_local():
    p = prepared()
    wire = wire_request(p)
    assert wire['response_format'] == {'type': 'json_object'}
    assert wire['messages'][0]['content'].startswith(p['messages'][0]['content'])
    assert wire['messages'][1:] == p['messages'][1:]
    assert wire['extra_body'] == {'thinking': {'type': 'disabled'}}
    got = _score(receipt(valid_payload()), {'prepared': p}, online_r18)
    assert got['status'] == 'scored'
    assert got['result'] == readability.validate_selection(valid_payload(), **p['validation'])


@pytest.mark.parametrize('mutation', ['truncated', 'duplicate', 'extra', 'bool', 'missing', 'bad_id', 'inconsistent'])
def test_invalid_response_never_becomes_zero(mutation):
    value, finish = valid_payload(), 'stop'
    if mutation == 'truncated':
        finish = 'length'
    elif mutation == 'duplicate':
        value = '{"clarity":{},"clarity":{}}'
    elif mutation == 'extra':
        value['extra'] = 1
    elif mutation == 'missing':
        del value['clarity']
    elif mutation == 'bool':
        value['clarity']['score'] = True
    elif mutation == 'bad_id':
        value['clarity']['context_ids'] = ['future']
    else:
        value['clarity']['score'] = 0
    out = _score(receipt(value, finish), {'prepared': prepared()}, online_r18)
    assert out['status'] == 'validation_failed' and out['result'] is None


def test_native_skill_and_numeric_validators_reused():
    skills = [dict(skill_id='1', skill_name='澄清', sect='cbt', skill_description='澄清问题')]
    current, refs, _, _ = skill_consistency.prepare_request('', '具体是哪一件事？', skills, modality='cbt')
    payload = {'skills': [dict(skill_ref='S1', required_action='澄清问题', observed_action='询问具体事件',
                              finding='implemented', evidence_ids=['E1'])]}
    p = dict(dimension='skill_consistency', validation=dict(current=current, refs=refs, spoken='具体是哪一件事？'))
    assert online_r18.validate(p, payload)['items'] == skill_consistency.validate_selection(
        payload, current, refs, '具体是哪一件事？')
    p = dict(dimension='session_rubrics', validation={'items': [{'id': 'a'}]}, coverage={'complete': False})
    assert online_r18.validate(p, {'items': {'a': .5}})['items'][0]['score'] == .5
    with pytest.raises(ValueError):
        online_r18.validate(p, {'items': {'unknown': 1}})


@pytest.mark.parametrize('usage,status', [(None, 'missing'), ({}, 'invalid'),
    ({'prompt_tokens': True, 'completion_tokens': 0, 'total_tokens': 1}, 'invalid'),
    ({'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 6}, 'invalid'),
    ({'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 5}, 'reported')])
def test_usage_validation(usage, status):
    assert usage_summary(usage)['status'] == status


def test_r18_profile_quota_and_frozen_legacy_default(tmp_path):
    from scoring.offline_profiles import PROFILES, DEFAULT_PROFILE
    quota = dict(zip(('rpm', 'tpm'), PROFILES[DEFAULT_PROFILE].online_quota))
    assert quota == {'rpm': 4341, 'tpm': 32391000}
    limits = {'max_requests': 1, 'max_reserved_tokens': 100}
    transport = OneShotTransport(None, 'test', tmp_path, limits, quota=quota)
    assert (transport.quota.rpm, transport.quota.tpm) == (4341, 32391000)
    assert transport.limits == limits
    old = OneShotTransport(None, 'test', tmp_path, limits)
    assert (old.quota.rpm, old.quota.tpm) == (12, 500000)


@pytest.mark.parametrize('quota', [{}, {'rpm': True, 'tpm': 10}, {'rpm': 1, 'tpm': 0}])
def test_invalid_smoke_quota(tmp_path, quota):
    with pytest.raises(ValueError):
        OneShotTransport(None, 'test', tmp_path, {}, quota=quota)


def test_budget_and_unknown_outcome_do_not_retry(tmp_path):
    calls = []
    def fail(**kwargs):
        calls.append(kwargs)
        raise APIConnectionError(request=httpx.Request('POST', 'https://example.invalid'))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
    wire = wire_request(prepared())
    transport = OneShotTransport(client, 'test', tmp_path,
        {'max_requests': 1, 'max_reserved_tokens': wire['reserved_tokens']})
    out = transport.send(wire, 'job')
    assert out['status'] == 'transport_failed_or_unknown' and len(calls) == 1
    assert (tmp_path / '001.intent.json').exists() and (tmp_path / '001.receipt.json').exists()
    with pytest.raises(ValueError, match='limit'):
        transport.send(wire, 'job2')
    assert len(calls) == 1


def test_usage_is_saved_before_bad_output_validation(tmp_path):
    raw = {'id': 'response1', 'usage': {'prompt_tokens': 5, 'completion_tokens': 4, 'total_tokens': 9},
           'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]}
    response = SimpleNamespace(model_dump=lambda **kw: raw, _request_id='request1')
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
    transport = OneShotTransport(client, 'test', tmp_path, {'max_requests': 1, 'max_reserved_tokens': 500000})
    out = transport.send(wire_request(prepared()), 'job')
    assert _score(out, {'prepared': prepared()}, online_r18)['status'] == 'validation_failed'
    assert json.loads((tmp_path / '001.receipt.json').read_text())['usage']['total_tokens'] == 9


@pytest.mark.parametrize('limits', [{}, {'max_requests': 17, 'max_reserved_tokens': 500000, 'timeout_s': 60},
    {'max_requests': 1, 'max_reserved_tokens': 500001, 'timeout_s': 60},
    {'max_requests': True, 'max_reserved_tokens': 100, 'timeout_s': 60}])
def test_invalid_limits(limits):
    with pytest.raises(ValueError):
        validate_limits(limits)


def test_duplicate_json_and_session_incomplete_inputs():
    with pytest.raises(ValueError):
        strict_payload('{"items":{},"items":{}}')
    with pytest.raises(ValueError):
        online_r18.prepare({'dimension': 'session_rubrics', 'stage': 'C6', 'record': {}}, ('C4',))


def test_native_session_preparation_and_scope():
    item = dict(pre_session_state={'modality': 'cbt', 'stage': 'S1'},
                messages=[{'role': 'counselor', 'content': '今天想讨论什么？'},
                          {'role': 'client', 'content': '最近很累。'}])
    job = dict(dimension='session_rubrics', stage='C4', record=item,
               rubric_ids=['v6_ctrs_understanding'])
    value = online_r18.prepare(job, ('C4',))
    assert value['coverage']['complete'] is False
    assert set(value['schema']['properties']['items']['properties']) == {'v6_ctrs_understanding'}
    assert 'patient' in value['messages'][1]['content']
    job['rubric_ids'] = ['v6_session_completion_1']
    with pytest.raises(ValueError):
        online_r18.prepare(job, ('C4',))


@pytest.mark.parametrize('failure', ['missing_usage', 'invalid_json', 'connection'])
def test_execution_stops_and_cannot_replay(tmp_path, monkeypatch, failure):
    from scoring import online_runner
    from harness_rl.reward import v6_cloud
    from scoring.online_transport import TRANSPORT_VERSION
    monkeypatch.setenv('HARNESS_V6_ENV_FILE', 'fixture')
    monkeypatch.setenv('DEEPSEEK_4_1_FLASH_MODEL_NAME', 'fixture')
    profile = SimpleNamespace(describe=lambda: {'profile': 'fixture'}, online=lambda: online_r18,
                              spec=SimpleNamespace(online_implementation='fixture'))
    monkeypatch.setattr(online_runner, 'load_profile', lambda config: profile)
    monkeypatch.setattr(v6_cloud, 'settings', lambda: ('fixture-model', 'fake-key'))
    payload = '{' if failure == 'invalid_json' else json.dumps(valid_payload())
    raw = receipt(payload)['response']
    raw['usage'] = None if failure == 'missing_usage' else dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    calls, closed = [], []
    def create(**kwargs):
        calls.append(kwargs)
        if failure == 'connection':
            raise APIConnectionError(request=httpx.Request('POST', 'https://example.invalid'))
        return SimpleNamespace(model_dump=lambda **kw: raw, _request_id='fixture-request')
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                             close=lambda: closed.append(True))
    monkeypatch.setattr(v6_cloud, 'client', lambda: SimpleNamespace(with_options=lambda **kw: client))
    env_file = tmp_path / 'empty.env'
    env_file.touch()
    p = prepared()
    jobs = [dict(job_id=str(i), dataset_id='fixture', dimension='readability',
                 prepared=p, wire=wire_request(p)) for i in range(2)]
    plan = dict(scoring={}, scoring_identity=profile.describe(), implementation='fixture',
                transport=TRANSPORT_VERSION, expected_model='fixture-model', jobs=jobs,
                limits=dict(max_requests=2, max_reserved_tokens=500000, timeout_s=30))
    out = online_runner.execute(plan, tmp_path / 'execution', env_file)
    assert len(calls) == 1 and closed == [True] and out['requests'] == 1
    assert out['status'] == 'stopped_for_review' and out['results'][1]['status'] == 'not_sent'
    assert out['billing_cost'] is None and out['full_episode_reward'] is None
    with pytest.raises(FileExistsError):
        online_runner.execute(plan, tmp_path / 'execution', env_file)
    assert len(calls) == 1
