"""Single-session, bounded R18 smoke; resumptions never resend service calls."""
from __future__ import annotations

import os
from pathlib import Path

import jsonschema

from scoring.online_transport import (
    OneShotTransport, fingerprint, strict_payload, write,
)
from harness_rl.util.v6_quota import reservation_tokens
from scoring.full_recovery import correction_request, prepare_seed, validate_answer

TRANSPORT = 'r18-full-json-object/v1'


def wire(request: dict) -> dict:
    """Generic native judges allow 6144; numeric v6 retains its own 4096 cap."""
    import json
    maximum = request['max_tokens']
    if type(maximum) is not int or not 1 <= maximum <= 6144:
        raise ValueError('unsupported native generic judge output budget')
    messages = [dict(m) for m in request['messages']]
    messages[0]['content'] += ('\n仅输出 JSON。输出必须符合以下 JSON Schema；不增加其他字段：\n'
                               + json.dumps(request['schema'], ensure_ascii=False))
    form = {'type': 'json_object'}
    reserved = reservation_tokens(messages, maximum, form)
    if reserved >= 262144:
        raise ValueError('generic judge context exceeds application cap')
    return dict(messages=messages, response_format=form, temperature=0, max_tokens=maximum,
                extra_body={'thinking': {'type': 'disabled'}}, reserved_tokens=reserved)


def validate_limits(limits: dict, *, reviewed_extension: bool = False) -> None:
    bounds = {'max_requests': 80 if reviewed_extension else 64,
              'max_reserved_tokens': 5000000 if reviewed_extension else 3000000, 'timeout_s': 120}
    if (not isinstance(limits, dict) or set(limits) != set(bounds)
            or any(type(limits[k]) is not int or not 1 <= limits[k] <= cap
                   for k, cap in bounds.items())):
        raise ValueError('explicit bounded full-session smoke limits required')


def prepare(request: dict, profile: object) -> dict:
    reviewed_extension = request.get('reviewed_budget_extension') is True
    if reviewed_extension and 'recovery' not in request:
        raise ValueError('budget extension requires an existing stopped run')
    validate_limits(request['limits'], reviewed_extension=reviewed_extension)
    implementation = profile.full()
    inspection = implementation.inspect(request['packet'])
    initial = implementation.advance(request['packet'], profile.stages, {})
    reserved = sum(wire(value)['reserved_tokens'] for value in initial['pending'].values())
    if (len(initial['pending']) > request['limits']['max_requests']
            or reserved > request['limits']['max_reserved_tokens']):
        raise ValueError('even initial requests exceed smoke limits')
    plan = dict(schema_version='counselor.sft-full-plan/v1', packet=request['packet'],
                scoring=request['scoring'], scoring_identity=profile.describe(),
                implementation=profile.spec.full_implementation, transport=TRANSPORT,
                native_identity=request['native_identity'], limits=request['limits'],
                expected_model=request['expected_model'], inspection=inspection,
                quota=dict(zip(('rpm', 'tpm'), profile.spec.online_quota)),
                initial_requests=len(initial['pending']), initial_reserved_tokens=reserved,
                initial_request_hashes=sorted(initial['pending']))
    if 'recovery' in request:
        prior = request['recovery']
        plan['recovery'] = prepare_seed(prior['plan'], Path(prior['execution']), plan,
                                        implementation, profile.stages,
                                        reviewed_extra=prior.get('reviewed_extra', False),
                                        reviewed_budget=reviewed_extension)
        plan['max_validation_corrections'] = 2
        if plan['recovery']['reviewed_extra_key']:
            plan['reviewed_extra_key'] = plan['recovery']['reviewed_extra_key']
        if reviewed_extension:
            plan['reviewed_budget_extension'] = True
    return plan


def _raw(receipt: dict) -> str:
    if receipt['status'] != 'received' or receipt['usage']['status'] != 'reported':
        raise ValueError('service failure or missing usage; stop without retry')
    choices = receipt['response']['choices']
    if len(choices) != 1 or choices[0]['finish_reason'] != 'stop':
        raise ValueError('incomplete judge output; stop without retry')
    raw = choices[0]['message']['content']
    strict_payload(raw)
    return raw


def execute(plan: dict, profile: object, output: Path, env_file: Path) -> dict:
    validate_limits(plan['limits'], reviewed_extension=plan.get('reviewed_budget_extension') is True)
    if (plan['transport'] != TRANSPORT or plan['scoring_identity'] != profile.describe()
            or plan['implementation'] != profile.spec.full_implementation):
        raise ValueError('frozen full-session profile differs')
    implementation = profile.full()
    initial = implementation.advance(plan['packet'], profile.stages, {})
    if sorted(initial['pending']) != plan['initial_request_hashes']:
        raise ValueError('prepared native requests changed')
    output.mkdir(mode=0o700)
    correction_cap = plan.get('max_validation_corrections', 0)
    if type(correction_cap) is not int or not 0 <= correction_cap <= 2:
        raise ValueError('validation correction cap must be between zero and two')
    seed = plan.get('recovery', {})
    if seed:
        import json
        for path, expected in seed['evidence_fingerprints'].items():
            if fingerprint(json.loads(Path(path).read_text())) != expected:
                raise ValueError('recovery receipt changed after preparation')
    write(output / 'execution.json', dict(plan_sha256=fingerprint(plan), transport_retries=0,
          max_validation_corrections=correction_cap, inherited_calls=seed.get('calls', 0)))
    os.environ['HARNESS_V6_ENV_FILE'] = str(env_file.resolve(strict=True))
    os.environ['DEEPSEEK_4_1_FLASH_MODEL_NAME'] = plan['expected_model']
    from harness_rl.reward import v6_cloud
    model, _ = v6_cloud.settings()
    client = v6_cloud.client().with_options(timeout=plan['limits']['timeout_s'], max_retries=0)
    transport = OneShotTransport(client, model, output, plan['limits'], quota=plan.get('quota'))
    answers, receipts = dict(seed.get('answers', {})), list(seed.get('receipts', []))
    transport.calls, transport.reserved = seed.get('calls', 0), seed.get('reserved_tokens', 0)
    feedback, corrections = dict(seed.get('feedback', {})), dict(seed.get('corrections', {}))
    state = implementation.advance(plan['packet'], profile.stages, answers) if seed else initial
    failure = None
    try:
        while state['status'] != 'complete':
            # Re-enter native validators after every receipt, before another
            # service call. A failed judgment never becomes a zero or a retry.
            key, request = next(iter(state['pending'].items()))
            write(output / f'prepared-{transport.calls + 1:03d}.json', dict(key=key, request=request))
            outbound = request
            if key in feedback:
                allowed = correction_cap + (1 if plan.get('reviewed_extra_key') == key else 0)
                if corrections.get(key, 0) >= allowed:
                    raise ValueError('native validation correction limit reached')
                corrections[key] = corrections.get(key, 0) + 1
                outbound = correction_request(request, feedback[key])
            receipt = transport.send(wire(outbound), key)
            receipts.append(receipt)
            answers[key] = _raw(receipt)
            try:
                validate_answer(request, answers[key])
                state = implementation.advance(plan['packet'], profile.stages, answers)
            except (ValueError, RuntimeError, jsonschema.ValidationError) as exc:
                if not correction_cap:
                    raise
                feedback[key] = dict(answer=answers.pop(key), error=str(exc)[:6000])
                write(output / f'validation-{transport.calls:03d}.json',
                      dict(key=key, error=feedback[key]['error'], correction_count=corrections.get(key, 0)))
    except (ValueError, RuntimeError, KeyError, TypeError, jsonschema.ValidationError) as exc:
        # Full diagnostic/raw evidence stays in the restricted artifact folder.
        failure = dict(type=type(exc).__name__, message=str(exc)[:400])
    finally:
        client.close()
    write(output / 'answers.json', answers)
    reported = [r['usage'] for r in receipts if r['usage']['status'] == 'reported']
    summary = dict(status='stopped_for_review' if failure else state['status'], failure=failure,
                   validation_corrections=corrections, inherited_requests=seed.get('calls', 0),
                   requests=transport.calls, reserved_tokens=transport.reserved,
                   usage_complete=len(reported) == transport.calls,
                   usage={k: sum(v[k] for v in reported)
                          for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                   billing_cost=None, scores=state['scores'] if not failure else {},
                   replay_equal=None)
    if not failure:
        replay = implementation.advance(plan['packet'], profile.stages, answers)
        summary['replay_equal'] = replay == state
        if not summary['replay_equal']:
            summary['status'] = 'replay_mismatch'
    write(output / 'results.json', summary)
    return summary
