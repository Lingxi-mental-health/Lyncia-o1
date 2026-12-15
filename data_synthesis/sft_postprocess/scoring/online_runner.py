"""Explicit prepare/execute boundary for a frozen, non-resumable small smoke."""
from __future__ import annotations

import os
from pathlib import Path

import jsonschema

from scoring.offline_profiles import load_profile
from scoring.online_transport import (
    OneShotTransport, TRANSPORT_VERSION, fingerprint, strict_payload, wire_request, write,
)


def validate_limits(limits: dict) -> None:
    bounds = {'max_requests': 16, 'max_reserved_tokens': 500000, 'timeout_s': 120}
    if not isinstance(limits, dict) or set(limits) != set(bounds):
        raise ValueError('explicit smoke request/token/timeout limits required')
    if any(type(limits[k]) is not int or not 1 <= limits[k] <= cap for k, cap in bounds.items()):
        raise ValueError('invalid smoke limit')


def prepare(request: dict) -> dict:
    validate_limits(request['limits'])
    profile = load_profile(request['scoring'])
    if profile.describe() != request['scoring_identity']:
        raise ValueError('audit and online scoring profiles differ')
    implementation = profile.online()
    jobs = request['jobs']
    if not 1 <= len(jobs) <= request['limits']['max_requests']:
        raise ValueError('job count exceeds smoke limit')
    if len({j['job_id'] for j in jobs}) != len(jobs):
        raise ValueError('duplicate job IDs')
    prepared = []
    for job in jobs:
        value = implementation.prepare(job, profile.stages)
        wire = wire_request(value)
        prepared.append(dict(job_id=job['job_id'], dataset_id=job['dataset_id'],
                             dimension=job['dimension'], prepared=value, wire=wire))
    reserved = sum(j['wire']['reserved_tokens'] for j in prepared)
    if reserved > request['limits']['max_reserved_tokens']:
        raise ValueError('planned reservation exceeds total smoke limit')
    return dict(schema_version='counselor.sft-online-plan/v1', jobs=prepared,
                scoring=request['scoring'], scoring_identity=profile.describe(),
                limits=request['limits'], expected_model=request['expected_model'],
                transport=TRANSPORT_VERSION, reserved_tokens=reserved,
                quota=dict(zip(('rpm', 'tpm'), profile.spec.online_quota)),
                implementation=profile.spec.online_implementation, native_identity=request['native_identity'],
                sources=request['sources'])


def _score(receipt: dict, job: dict, implementation: object) -> dict:
    if receipt['status'] != 'received':
        return {'status': receipt['status'], 'result': None}
    try:
        choices = receipt['response']['choices']
        if len(choices) != 1 or choices[0]['finish_reason'] != 'stop':
            raise ValueError('incomplete or ambiguous judge output')
        payload = strict_payload(choices[0]['message']['content'])
        jsonschema.validate(payload, job['prepared']['schema'])
        result = implementation.validate(job['prepared'], payload)
    except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as exc:
        return {'status': 'validation_failed', 'error_type': type(exc).__name__, 'result': None}
    return {'status': 'scored', 'result': result}


def execute(plan: dict, output: Path, env_file: Path) -> dict:
    validate_limits(plan['limits'])
    profile = load_profile(plan['scoring'])
    if (profile.describe() != plan['scoring_identity'] or plan['transport'] != TRANSPORT_VERSION
            or profile.spec.online_implementation != plan['implementation']):
        raise ValueError('frozen profile or transport changed')
    if not 1 <= len(plan['jobs']) <= plan['limits']['max_requests']:
        raise ValueError('frozen job count exceeds smoke limit')
    for job in plan['jobs']:
        if wire_request(job['prepared']) != job['wire']:
            raise ValueError('wire request differs from native prepared request')
    if sum(j['wire']['reserved_tokens'] for j in plan['jobs']) > plan['limits']['max_reserved_tokens']:
        raise ValueError('frozen token budget exceeded')
    os.environ['HARNESS_V6_ENV_FILE'] = str(env_file.resolve(strict=True))
    # Endpoint ID is explicit in the reviewed plan; never inherit an unrelated model override.
    os.environ['DEEPSEEK_4_1_FLASH_MODEL_NAME'] = plan['expected_model']
    from harness_rl.reward import v6_cloud
    model, _ = v6_cloud.settings()
    output.mkdir(mode=0o700)  # Existing/partial executions cannot be replayed.
    write(output / 'execution.json', {'plan_sha256': fingerprint(plan), 'model': model,
                                    'transport': TRANSPORT_VERSION, 'retries': 0})
    client = v6_cloud.client().with_options(timeout=plan['limits']['timeout_s'], max_retries=0)
    results = []
    transport = OneShotTransport(client, model, output, plan['limits'], quota=plan.get('quota'))
    implementation = profile.online()
    stopped = False
    try:
        for job in plan['jobs']:
            result = dict(job_id=job['job_id'], dataset_id=job['dataset_id'], dimension=job['dimension'])
            if stopped:
                result.update(status='not_sent', result=None, usage={'status': 'not_sent'})
            else:
                receipt = transport.send(job['wire'], job['job_id'])
                result.update(_score(receipt, job, implementation), usage=receipt['usage'],
                              response_id=receipt.get('response_id'), request_id=receipt.get('request_id'))
                stopped = result['status'] != 'scored' or result['usage']['status'] != 'reported'
            results.append(result)
            write(output / f'result-{len(results):03d}.json', result)
    finally:
        client.close()
    reported = [r['usage'] for r in results if r['usage']['status'] == 'reported']
    summary = dict(results=results, requests=transport.calls,
                   usage_complete=len(reported) == transport.calls,
                   usage={k: sum(u[k] for u in reported)
                          for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                   full_episode_reward=None, billing_cost=None,
                   status='stopped_for_review' if stopped else 'smoke_complete')
    write(output / 'results.json', summary)
    return summary
