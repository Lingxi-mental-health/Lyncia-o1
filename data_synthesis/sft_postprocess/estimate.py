"""Pilot selection and explicitly approximate token/cost scenarios, with no API client."""
from __future__ import annotations

from collections import defaultdict
import math
import json
from pathlib import Path

from .files import read_object, rows, text_digest, write_json


def select_targets(values: list[dict], baseline: bool = False) -> list[dict]:
    if baseline:
        return values
    groups = defaultdict(list)
    for item in values:
        groups[(item['case_key'], item['source_meta']['session_band'])].append(item)
    # Choose before looking at quality/eligibility. Failed candidates stay in denominators.
    return [min(group, key=lambda r: text_digest('pilot-v1/' + r['sample_id']))
            for _, group in sorted(groups.items())]


def select_sessions(values: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for item in values:
        groups[item['session_key'].rsplit(':s', 1)[0]].append(item)
    return [min(group, key=lambda r: text_digest('pilot-v1/' + r['session_key']))
            for _, group in sorted(groups.items())]


def _request(kind: str, chars: int, byte_count: int, output_cap: int, basis: str) -> dict:
    # Planning envelope only. No claim that these are model tokenizer counts.
    return {'kind': kind, 'input_low': math.ceil(chars * .6), 'input_high': byte_count,
            'output_low': min(256, output_cap), 'output_high': output_cap, 'basis': basis}


def target_requests(item: dict) -> list[dict]:
    native = item.get('native', {})
    payload = str(item['judge_history']) + item['target_spoken']
    requests = []
    for kind, cap in [('readability', 1024), ('skill_consistency', 2048)]:
        measured = native.get('prompt_sizes', {}).get(kind)
        if measured:
            requests.append(_request(kind, measured['characters'], measured['utf8_bytes'], cap,
                                     'native prepared messages and schema; tokenization not measured'))
    for kind, cap in [('appropriateness', 2048), ('analysis_semantics', 2048),
                      ('risk_reference', 2048), ('independent_emotion_reference', 2048)]:
        if kind == 'appropriateness' and not item['eligibility']['target_skill']:
            continue
        if kind in ('risk_reference', 'independent_emotion_reference') and item['patient_input'] is None:
            continue
        text = payload + (item['target_raw'] if kind == 'analysis_semantics' else '')
        requests.append(_request(kind, len(text) + 6000, len(text.encode()) + 18000, cap,
                                 'allowance: visible prefix + 6000 prompt/schema characters; not wire request'))
    return requests


def session_requests(item: dict) -> list[dict]:
    requests = []
    for stage, plan in item.get('native', {}).get('rubrics', {}).items():
        for batch in plan['six_item_planning_batches']:
            requests.append(_request(stage, batch['characters'], batch['utf8_bytes'], 4096,
                                     'native numeric request, conservative six-item planning batch'))
    text = str(item['messages'])
    for kind, cap in [('safety', 2048), ('closure', 4096)]:
        requests.append(_request(kind, len(text) + 6000, len(text.encode()) + 18000, cap,
                                 'allowance; completion event remains unverified'))
    if item.get('native', {}).get('longitudinal_has_inputs'):
        text += str(item['pre_session_state'].get('history_list'))
        requests.append(_request('longitudinal', len(text) + 6000, len(text.encode()) + 18000, 2048,
                                 'allowance; historical provenance still requires audit'))
    return requests


def estimate(dataset_outputs: dict[str, Path], output: Path) -> dict:
    """Estimate prepared work and name missing work separately; prices are hypothetical."""
    manifests = {name: read_object(folder / 'manifest.json') for name, folder in dataset_outputs.items()}
    identities = {json.dumps({'profile': m.get('scoring_identity'),
                             'native_sha256': (m.get('native_identity') or {}).get('sha256')},
                            sort_keys=True) for m in manifests.values()}
    if len(identities) > 1:
        raise ValueError('cost comparison requires the same scoring profile, stages and native source for every dataset')
    selections, requests, per_dataset = {}, [], {}
    turn_requests, course_requests = [], []
    missing_skill_targets = 0
    for name, folder in dataset_outputs.items():
        targets = select_targets([r for _, r in rows(folder / 'restricted/targets.jsonl')], name == 'old_s4')
        sessions = select_sessions([r for _, r in rows(folder / 'restricted/sessions.jsonl')])
        turns = [r for t in targets for r in target_requests(t)]
        courses = [r for s in sessions for r in session_requests(s)]
        missing_skill_targets += sum(not t['eligibility']['target_skill'] for t in targets)
        turn_requests.extend(turns)
        course_requests.extend(courses)
        selected_requests = turns + courses
        requests.extend(selected_requests)
        selections[name] = {'target_ids': [t['sample_id'] for t in targets],
                            'session_keys': [s['session_key'] for s in sessions],
                            'inventory_sha256': manifests[name]['source']['sha256']}
        per_dataset[name] = {'training_version': manifests[name].get('training_version'), 'targets': len(targets), 'sessions': len(sessions),
                             'planning_requests': len(selected_requests),
                             'targets_with_issues': sum(bool(t['issues']) for t in targets)}
    totals = {key: sum(r[key] for r in requests) for key in ('input_low', 'input_high', 'output_low', 'output_high')}
    session_count = sum(v['sessions'] for v in per_dataset.values())
    target_count = sum(v['targets'] for v in per_dataset.values())
    missing_sessions = max(0, 30 - session_count)
    extras = {key: math.ceil(sum(r[key] for r in course_requests) * missing_sessions / max(session_count, 1)
                            + sum(r[key] for r in turn_requests) * 18 / max(target_count, 1)) for key in totals}
    skill_requests = [r for r in turn_requests if r['kind'] in ('skill_consistency', 'appropriateness')]
    skill_extras = {key: math.ceil(sum(r[key] for r in skill_requests) * missing_skill_targets * 2
                                  / max(len(skill_requests), 1)) for key in totals}
    full_plan = {key: totals[key] + extras[key] + skill_extras[key] for key in totals}
    scenarios = []
    for input_price, output_price in [(1, 2), (5, 10), (10, 30)]:
        scenarios.append({'hypothetical_currency': 'CNY', 'input_per_million': input_price,
                          'output_per_million': output_price,
                          'low': round((totals['input_low'] * input_price + totals['output_low'] * output_price) / 1e6, 2),
                          'high_with_20_percent_reserve': round(1.2 * (totals['input_high'] * input_price
                                                           + totals['output_high'] * output_price) / 1e6, 2),
                          'provisional_full_plan_high': round(1.2 * (full_plan['input_high'] * input_price
                                                           + full_plan['output_high'] * output_price) / 1e6, 2)})
    result = {'schema_version': 'counselor.sft-cost-plan/v1', 'judge_calls': 0,
              'scoring_identity': next(iter(manifests.values())).get('scoring_identity') if manifests else None,
              'per_dataset': per_dataset, 'planned_requests': len(requests), 'estimated_tokens': totals,
              'token_method': 'heuristic range: .6 * JSON characters to UTF-8 bytes; not measured model tokens',
              'batch_policy': 'standalone target requests; six-item rubric batches; conditional items reserved',
              'output_policy': '256 tokens/request low assumption; explicit per-kind output caps high',
              'pricing_status': 'actual account/model price unknown; scenarios are not quotes',
              'hypothetical_price_scenarios': scenarios,
              'provisional_full_plan_tokens': full_plan,
              'extrapolation': f'add {missing_sessions} missing old sessions at observed new-session average '
                               f'and 18 target rescoring jobs at observed average, plus {missing_skill_targets} missing skill pairs; '
                               'not measured old session sizes',
              'missing_work': ['old S4 original sessions not yet supplied; no charge estimate silently assigned zero',
                               'human review, serving/GPU, re-scoring and smoke extras excluded from base'],
              'selection': selections, 'requests': requests}
    write_json(output, result)
    return result
