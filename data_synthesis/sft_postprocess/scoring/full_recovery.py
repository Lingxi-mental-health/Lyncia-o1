"""Explicit recovery of fully receipted validation failures; never retry unknown calls."""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from scoring.online_transport import fingerprint, strict_payload


def prepare_seed(previous: dict, folder: Path, current: dict, implementation: object,
                 stages: tuple[str, ...], *, reviewed_extra: bool = False,
                 reviewed_budget: bool = False) -> dict:
    """Reconcile immutable receipts and retain only answers accepted by native replay."""
    for key in ('packet', 'scoring', 'expected_model', 'scoring_identity'):
        if previous[key] != current[key]:
            raise ValueError('recovery cannot change source, scoring, model or total budget')
    if previous['limits'] != current['limits'] and not reviewed_budget:
        raise ValueError('recovery cannot change total budget without explicit approval')
    if reviewed_budget and (previous.get('reviewed_budget_extension')
                           or previous['limits']['timeout_s'] != current['limits']['timeout_s']
                           or any(current['limits'][k] < previous['limits'][k]
                                  for k in ('max_requests', 'max_reserved_tokens'))):
        raise ValueError('invalid or repeated budget extension')
    old_files = previous['native_identity']['files']
    new_files = current['native_identity']['files']
    allowed = {'workspace/scoring/full_runner.py', 'workspace/scoring/full_recovery.py'}
    if any(old_files.get(k) != new_files.get(k) for k in set(old_files) | set(new_files) if k not in allowed):
        raise ValueError('recovery cannot change native judges or scoring implementation')
    result = json.loads((folder / 'results.json').read_text())
    if result['status'] != 'stopped_for_review' or not result['usage_complete']:
        raise ValueError('recovery requires a stopped run with complete known usage')
    inherited = previous.get('recovery', {})
    if 'recovery' in previous and not reviewed_budget and (
            not reviewed_extra or previous.get('reviewed_extra_key')):
        raise ValueError('chained recovery requires one explicit extra correction approval')
    answers, receipts, reserved, sources = {}, [], 0, {}
    count = result['requests']
    inherited_calls = inherited.get('calls', 0)
    if not count or len(list(folder.glob('*.intent.json'))) != count - inherited_calls:
        raise ValueError('unreconciled dispatch intent')
    intent_paths = [Path(p) for p in inherited.get('evidence_fingerprints', {}) if p.endswith('.intent.json')]
    intent_paths += [folder / f'{i:03d}.intent.json' for i in range(inherited_calls + 1, count + 1)]
    for old_path, expected in inherited.get('evidence_fingerprints', {}).items():
        if fingerprint(json.loads(Path(old_path).read_text())) != expected:
            raise ValueError('inherited recovery evidence changed')
    for intent_path in intent_paths:
        def read(suffix: str, intent_path: Path = intent_path) -> dict:
            path = Path(str(intent_path).replace('.intent.json', f'.{suffix}.json'))
            value = json.loads(path.read_text())
            sources[str(path)] = fingerprint(value)
            return value
        intent, receipt = read('intent'), read('receipt')
        if (receipt['status'] != 'received' or receipt['usage']['status'] != 'reported'
                or receipt['job_id'] != intent['job_id']
                or receipt['usage']['total_tokens'] > intent['reserved_tokens']):
            raise ValueError('unknown or incomplete prior call cannot be retried')
        choices = receipt['response']['choices']
        if len(choices) != 1 or choices[0]['finish_reason'] != 'stop':
            raise ValueError('incomplete prior response cannot be recovered')
        answer = choices[0]['message']['content']
        strict_payload(answer)
        answers[receipt['job_id']] = answer
        receipts.append(receipt)
        reserved += intent['reserved_tokens']
    failed_key = receipts[-1]['job_id']
    if reviewed_budget:
        if (result.get('failure') or {}).get('message') != 'smoke request/token limit exceeded before dispatch':
            raise ValueError('budget continuation requires a pre-dispatch budget stop')
        state = implementation.advance(current['packet'], stages, answers)
        if state['status'] != 'needs_judgments':
            raise ValueError('budget continuation must have valid answers and remaining work')
        return dict(answers=answers, receipts=receipts, reserved_tokens=reserved,
                    calls=count, feedback={}, evidence_fingerprints=sources,
                    corrections=result.get('validation_corrections', {}),
                    reviewed_extra_key=previous.get('reviewed_extra_key'))
    if reviewed_extra and result.get('validation_corrections', {}).get(failed_key) != 2:
        raise ValueError('extra correction requires exactly two prior corrections of this request')
    failed_answer = answers.pop(failed_key)
    state = implementation.advance(current['packet'], stages, answers)
    if failed_key not in state['pending']:
        raise ValueError('failed request is not the next missing native judgment')
    try:
        validate_answer(state['pending'][failed_key], failed_answer)
        implementation.advance(current['packet'], stages, {**answers, failed_key: failed_answer})
    except (ValueError, RuntimeError) as exc:
        feedback = dict(answer=failed_answer, error=str(exc)[:6000])
    else:
        raise ValueError('prior failure did not reproduce; review before recovery')
    return dict(answers=answers, receipts=receipts, reserved_tokens=reserved,
                calls=count, feedback={failed_key: feedback}, evidence_fingerprints=sources,
                corrections=result.get('validation_corrections', {}),
                reviewed_extra_key=failed_key if reviewed_extra else None)


def validate_answer(request: dict, raw: str) -> None:
    """Expose compact field-level schema errors before native wrappers truncate them."""
    try:
        jsonschema.validate(strict_payload(raw), request['schema'])
    except jsonschema.ValidationError as exc:
        leaves = []
        def collect(error: jsonschema.ValidationError) -> None:
            if error.context:
                for child in error.context:
                    collect(child)
            else:
                leaves.append(error)
        collect(exc)
        selected = [e for e in leaves if e.validator != 'enum'] or leaves
        details = sorted({f"{list(e.absolute_path)}: {e.message}" for e in selected})
        raise ValueError('native JSON Schema: ' + '\n'.join(details)[:5500]) from exc


def correction_request(request: dict, feedback: dict) -> dict:
    """Keep original rubric/schema and append the rejected answer and validator error."""
    messages = list(request['messages']) + [
        dict(role='assistant', content=feedback['answer']),
        dict(role='user', content='上次响应未通过原生校验，请重新输出完整 JSON；不要更改量表或编造证据。'
             '严格遵守原 JSON Schema 的字段类型、合法取值及各目标自己的历史范围。校验错误：\n'
             + feedback['error'])]
    return {**request, 'messages': messages}
