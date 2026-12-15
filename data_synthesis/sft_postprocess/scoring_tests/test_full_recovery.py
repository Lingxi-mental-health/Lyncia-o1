import copy
import json
from types import SimpleNamespace

import pytest

from scoring.full_recovery import correction_request, prepare_seed


def fixture(tmp_path):
    plan = dict(packet={}, scoring={}, limits={}, expected_model='test', scoring_identity={},
                native_identity=dict(files={'harness_rl/reward/r16.py': 'same'}))
    result = dict(status='stopped_for_review', usage_complete=True, requests=2)
    (tmp_path/'results.json').write_text(json.dumps(result))
    for i in (1, 2):
        key = str(i)
        (tmp_path/f'{i:03d}.intent.json').write_text(json.dumps(dict(job_id=key, reserved_tokens=50)))
        receipt = dict(job_id=key, status='received', usage=dict(status='reported', total_tokens=10),
                       response=dict(choices=[dict(finish_reason='stop', message=dict(content='{"ok": true}'))]))
        (tmp_path/f'{i:03d}.receipt.json').write_text(json.dumps(receipt))
    def advance(packet, stages, answers):
        if '2' in answers:
            raise ValueError('invalid evidence type')
        return dict(pending={'2': {'schema': {'type': 'object'}}}, status='needs_judgments')
    return plan, SimpleNamespace(advance=advance)


def test_recovery_preserves_cost_and_valid_answers(tmp_path):
    plan, implementation = fixture(tmp_path)
    seed = prepare_seed(plan, tmp_path, plan, implementation, ('C4', 'C5'))
    assert seed['calls'] == 2 and seed['reserved_tokens'] == 100
    assert list(seed['answers']) == ['1']
    assert list(seed['feedback']) == ['2']
    assert len(seed['receipts']) == 2
    request = dict(messages=[dict(role='system', content='rubric')], schema={'type': 'object'}, max_tokens=10)
    corrected = correction_request(request, seed['feedback']['2'])
    assert corrected['messages'][0] == request['messages'][0]
    assert corrected['schema'] == request['schema']
    assert len(request['messages']) == 1


@pytest.mark.parametrize('change', ['unknown', 'intent', 'budget', 'judge', 'adapter', 'usage', 'chain'])
def test_recovery_rejects_unknown_calls_and_identity_drift(tmp_path, change):
    plan, implementation = fixture(tmp_path)
    current = copy.deepcopy(plan)
    if change in ('unknown', 'usage'):
        p = tmp_path/'002.receipt.json'
        r = json.loads(p.read_text())
        if change == 'unknown':
            r['status'] = 'transport_failed_or_unknown'
        else:
            r['usage']['status'] = 'missing'
        p.write_text(json.dumps(r))
    elif change == 'intent':
        (tmp_path/'003.intent.json').write_text('{}')
    elif change == 'budget':
        current['limits'] = {'max_requests': 65}
    elif change == 'chain':
        plan['recovery'] = {}
    elif change == 'adapter':
        current['native_identity']['files']['workspace/scoring/full_r18.py'] = 'changed'
    else:
        current['native_identity']['files']['harness_rl/reward/r16.py'] = 'changed'
    with pytest.raises(ValueError):
        prepare_seed(plan, tmp_path, current, implementation, ('C4', 'C5'))


@pytest.mark.parametrize('mode,expected_calls,status', [('fixed', 2, 'complete'),
                                                      ('invalid', 3, 'stopped_for_review'),
                                                      ('unknown', 1, 'stopped_for_review')])
def test_executor_bounds_corrections_and_preserves_native_validation(tmp_path, monkeypatch, mode,
                                                                   expected_calls, status):
    from scoring import full_runner
    from harness_rl.reward import v6_cloud
    request = dict(messages=[dict(role='system', content='original rubric')],
                   schema={'type': 'object'}, max_tokens=10)
    def advance(packet, stages, answers):
        if 'key' not in answers:
            return dict(status='needs_judgments', pending={'key': request}, scores={})
        if answers['key'] != '{"valid": true}':
            raise ValueError('original validator rejects evidence')
        return dict(status='complete', pending={}, scores={'C4': {'total': .2}})
    implementation = SimpleNamespace(advance=advance)
    profile = SimpleNamespace(describe=lambda: {}, full=lambda: implementation, stages=('C4',),
                              spec=SimpleNamespace(full_implementation='fixture'))
    client = SimpleNamespace(with_options=lambda **kwargs: client, close=lambda: None)
    monkeypatch.setattr(v6_cloud, 'settings', lambda: ('test', None))
    monkeypatch.setattr(v6_cloud, 'client', lambda: client)
    outbound = []
    class Transport:
        def __init__(self, *args, **kwargs):
            self.calls = self.reserved = 0
        def send(self, wire, key):
            self.calls += 1
            self.reserved += wire['reserved_tokens']
            outbound.append(wire)
            if mode == 'unknown':
                return dict(status='transport_failed_or_unknown', usage={'status': 'missing'})
            content = '{"valid": true}' if mode == 'fixed' and self.calls == 2 else '{"valid": false}'
            return dict(status='received', usage=dict(status='reported', prompt_tokens=5,
                        completion_tokens=5, total_tokens=10), response=dict(choices=[
                        dict(finish_reason='stop', message=dict(content=content))]))
    monkeypatch.setattr(full_runner, 'OneShotTransport', Transport)
    env = tmp_path/'test.env'
    env.write_text('')
    plan = dict(limits=dict(max_requests=4, max_reserved_tokens=100000, timeout_s=10),
                transport=full_runner.TRANSPORT, scoring_identity={}, implementation='fixture',
                packet={}, initial_request_hashes=['key'], expected_model='test', max_validation_corrections=2)
    result = full_runner.execute(plan, profile, tmp_path/'output', env)
    assert result['status'] == status and result['requests'] == expected_calls
    if mode == 'fixed':
        assert result['replay_equal'] is True
        assert result['usage']['total_tokens'] == 20
        assert 'original validator rejects evidence' in outbound[-1]['messages'][-1]['content']
    else:
        assert result['scores'] == {}


def test_schema_feedback_names_missing_fields_instead_of_truncated_branch():
    from scoring.full_recovery import validate_answer
    request = dict(schema=dict(type='object', properties=dict(evidence=dict(anyOf=[
        dict(type='object', required=['E1', 'E2'], properties=dict(E1={'type': 'boolean'}, E2={'type': 'boolean'}))]))))
    with pytest.raises(ValueError, match="E2.*required"):
        validate_answer(request, '{"evidence":{"E1":true}}')


def test_extra_recovery_keeps_prior_correction_counts_and_all_receipts(tmp_path):
    plan, implementation = fixture(tmp_path)
    seed = prepare_seed(plan, tmp_path, plan, implementation, ('C4', 'C5'))
    previous = {**plan, 'recovery': seed}
    next_dir = tmp_path/'next'
    next_dir.mkdir()
    for suffix in ('intent', 'receipt'):
        (next_dir/f'003.{suffix}.json').write_text((tmp_path/f'002.{suffix}.json').read_text())
    (next_dir/'results.json').write_text(json.dumps(dict(status='stopped_for_review', usage_complete=True,
                                                       requests=3, validation_corrections={'2': 2})))
    recovered = prepare_seed(previous, next_dir, plan, implementation, ('C4', 'C5'), reviewed_extra=True)
    assert recovered['calls'] == 3 and recovered['reserved_tokens'] == 150
    assert recovered['corrections'] == {'2': 2}
    assert recovered['reviewed_extra_key'] == '2'


def test_budget_continuation_requires_valid_prefix_and_explicit_review(tmp_path):
    from scoring.full_runner import validate_limits
    old, _ = fixture(tmp_path)
    old['limits'] = dict(max_requests=64, max_reserved_tokens=3000000, timeout_s=120)
    new = copy.deepcopy(old)
    new['limits'].update(max_requests=80, max_reserved_tokens=5000000)
    result = dict(status='stopped_for_review', usage_complete=True, requests=2,
                  failure=dict(message='smoke request/token limit exceeded before dispatch'),
                  validation_corrections={'2': 1})
    (tmp_path/'results.json').write_text(json.dumps(result))
    implementation = SimpleNamespace(advance=lambda packet, stages, answers:
                                     dict(status='needs_judgments', pending={'3': {}}, scores={}))
    with pytest.raises(ValueError, match='budget'):
        prepare_seed(old, tmp_path, new, implementation, ('C4',))
    seed = prepare_seed(old, tmp_path, new, implementation, ('C4',), reviewed_budget=True)
    assert set(seed['answers']) == {'1', '2'} and seed['feedback'] == {}
    assert seed['calls'] == 2 and seed['corrections'] == {'2': 1}
    with pytest.raises(ValueError):
        validate_limits(new['limits'])
    validate_limits(new['limits'], reviewed_extension=True)
    old['reviewed_budget_extension'] = True
    with pytest.raises(ValueError, match='repeated'):
        prepare_seed(old, tmp_path, new, implementation, ('C4',), reviewed_budget=True)
