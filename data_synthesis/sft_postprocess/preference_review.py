"""Evidence-grounded v2 review of fixed counseling replies; no candidate generation."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .preference_data import fingerprint
from .preference_rubric import criteria, judge_response_format, score_request, validate_score
from .files import digest, read_object
from .preference_evidence import locate_quote, locate_reference, require_located
from .preference_schools import EXTRA_SCHOOLS, extra_prompt, school

VERSION = 'pmt-pdt-turn-preference/v0.3'
THERAPIES = {'pmt': '后现代主义疗法（Postmodern Therapy，含叙事与焦点解决取向；不是正向管理训练）',
             'pdt': '心理动力学疗法（Psychodynamic Therapy）'}
PROMPT_FILE = Path(__file__).with_name('preference_review_prompts_v03.json')
LOCK_FILE = Path(__file__).parents[1] / 'recipes/pmt_pdt_judge_v03.lock.json'


def prompt_text(stage: str, therapy: str | None = None) -> str:
    if therapy in EXTRA_SCHOOLS:
        return extra_prompt(therapy, 'score' if stage.startswith('score_') else stage)
    lock = read_object(LOCK_FILE)
    if lock['version'] != VERSION or digest(PROMPT_FILE) != lock['prompt_sha256']:
        raise ValueError('frozen prompt drift; do not regenerate the lock to fit results')
    return read_object(PROMPT_FILE)[stage]


def review_context(seed: dict) -> dict:
    """Extract verbatim tasks and prior summaries, never private state/think/skill analysis."""
    therapy = seed['therapy']
    if therapy not in THERAPIES and therapy not in EXTRA_SCHOOLS:
        raise ValueError('unsupported therapy')
    system = seed['messages'][0]['content']
    if seed['public_history'] != seed['messages'][1:]:
        raise ValueError('public history identity mismatch')
    sources = []
    section, session, summary_index = '', '', 0
    for line in system.splitlines():
        if line.startswith('【'):
            section = line.strip()
            if re.fullmatch(r'【第\d+次会话】', section):
                session = section
            continue
        if not line.strip() or line.strip() == '---':
            continue
        kind = {'【本次会话聚焦目标】': 'T', '【上轮布置作业】': 'W'}.get(section)
        if line.startswith('▶ 对话摘要：') and re.fullmatch(r'【第\d+次会话】', section):
            summary_index += 1
            sources.append(dict(id=f'S{summary_index}', kind='prior_session_summary',
                                text=line.removeprefix('▶ 对话摘要：').strip(), session=session))
        elif kind:
            count = sum(s['id'].startswith(kind) for s in sources) + 1
            sources.append(dict(id=f'{kind}{count}', kind='task' if kind == 'T' else 'prior_homework', text=line))
    if not any(s['id'].startswith('T') for s in sources):
        raise ValueError('missing exact task section; do not silently invent background')
    for index, message in enumerate(seed['public_history'], 1):
        if message['role'] not in ('user', 'assistant') or not isinstance(message['content'], str):
            raise ValueError('invalid public history message')
        sources.append(dict(id=f'H{index}', kind=message['role'], text=message['content']))
    if any('<think>' in s['text'] or '</think>' in s['text'] for s in sources):
        raise ValueError('reasoning leaked into review context')
    if not sources or sources[-1]['kind'] != 'user':
        raise ValueError('review must end at the current user turn')
    name = THERAPIES[therapy] if therapy in THERAPIES else school(therapy)['name']
    return dict(therapy=therapy, therapy_name=name, sources=sources, latest_user_id=sources[-1]['id'])


def strict_format(name: str, properties: dict) -> dict:
    return dict(type='json_schema', json_schema=dict(name=name, strict=True, schema=dict(
        type='object', properties=properties, required=list(properties), additionalProperties=False)))


def reference_schema(context: dict) -> dict:
    return dict(type='object', properties={'source_id': {'type': 'string', 'enum': [s['id'] for s in context['sources']]},
                                          'quote': {'type': 'string', 'minLength': 1}},
                required=['source_id', 'quote'], additionalProperties=False)


def check_reference(ref: dict, context: dict) -> None:
    require_located(locate_reference(ref, context))


def applicability_packet(context: dict) -> tuple[list[dict], dict]:
    """No invented next reply and no free-form rationale to contaminate later scoring."""
    items = criteria(context['therapy'])
    item = dict(type='object', properties={'id': {'type': 'string', 'enum': [c['id'] for c in items]},
                'applicable': {'type': 'boolean'}, 'evidence': {'type': 'array', 'items': reference_schema(context)},
                'current_anchor': {'anyOf': [reference_schema(context), {'type': 'null'}]}},
                required=['id', 'applicable', 'evidence', 'current_anchor'], additionalProperties=False)
    response = strict_format('grounded_applicability', {'uncertain': {'type': 'boolean'}, 'crisis': {'type': 'boolean'},
        'items': {'type': 'array', 'minItems': len(items), 'maxItems': len(items), 'items': item}})
    instruction = prompt_text('applicability', context['therapy'])
    return ([dict(role='system', content=instruction), dict(role='user', content=json.dumps(
        dict(context, criteria=items), ensure_ascii=False))], response)


def validate_grounded_app(answer: dict, context: dict) -> dict:
    if set(answer) != {'uncertain', 'crisis', 'items'} or any(type(answer[k]) is not bool for k in ('uncertain', 'crisis')):
        raise ValueError('invalid applicability flags')
    expected = {c['id']: c for c in criteria(context['therapy'])}
    if not isinstance(answer['items'], list):
        raise ValueError('invalid applicability items')
    result = []
    for item in answer['items']:
        if not isinstance(item, dict) or set(item) != {'id', 'applicable', 'evidence', 'current_anchor'}:
            raise ValueError('invalid applicability item')
        key = item['id']
        if not isinstance(key, str) or key not in expected or any(i['id'] == key for i in result):
            raise ValueError('unknown or duplicate applicability item')
        if type(item['applicable']) is not bool or (expected[key]['mandatory'] and not item['applicable']):
            raise ValueError('mandatory or invalid applicability')
        if not isinstance(item['evidence'], list):
            raise ValueError('missing applicability evidence')
        for ref in item['evidence']:
            check_reference(ref, context)
        anchor = item['current_anchor']
        if anchor is not None:
            check_reference(anchor, context)
            if anchor['source_id'] != context['latest_user_id']:
                raise ValueError('current anchor must cite the latest user turn')
        if item['applicable'] and not expected[key]['mandatory'] and anchor is None:
            raise ValueError('conditional item needs a current-turn anchor, not background alone')
        result.append(dict(id=key, applicable=item['applicable'], reason='上下文引用已校验；非候选评价'))
    if {i['id'] for i in result} != set(expected):
        raise ValueError('missing applicability item')
    return dict(uncertain=answer['uncertain'], crisis=answer['crisis'], items=result)


def score_packet(seed: dict, context: dict, spoken: str, app: dict) -> tuple[list[dict], dict]:
    messages = score_request(seed, spoken, app)
    payload = json.loads(messages[1]['content'])
    payload.pop('history')
    payload['context'] = context
    payload['therapy_name'] = context['therapy_name']
    # Free-form applicability rationales must not be supplied to quality scoring.
    payload['applicability'] = {i['id']: i['applicable'] for i in app['items']}
    messages[0]['content'] = prompt_text('score_' + seed['therapy'], seed['therapy'])
    messages[1]['content'] = json.dumps(payload, ensure_ascii=False)
    response = judge_response_format(messages)
    schema = response['json_schema']['schema']
    schema['properties']['items']['minItems'] = 0
    conflict = dict(type='object', properties={
        'id': {'type': 'string', 'enum': [c['id'] for c in payload['criteria']]},
        'reason': {'type': 'string', 'minLength': 1},
        'context_evidence': {'type': 'array', 'minItems': 1, 'items': reference_schema(context)}},
        required=['id', 'reason', 'context_evidence'], additionalProperties=False)
    schema['properties']['applicability_conflicts'] = {'type': 'array', 'items': conflict}
    schema['required'].append('applicability_conflicts')
    return messages, response


def validate_review_score(answer: dict, context: dict, app: dict) -> float | None:
    """A reported applicability conflict withholds the pair; never prune only one side's mean."""
    if set(answer) != {'uncertain', 'severe_violation', 'items', 'applicability_conflicts'}:
        raise ValueError('invalid v0.3 score fields')
    conflicts = answer['applicability_conflicts']
    if not isinstance(conflicts, list):
        raise ValueError('invalid applicability conflicts')
    active = {i['id'] for i in app['items'] if i['applicable']}
    conditional = {c['id'] for c in criteria(context['therapy']) if not c['mandatory']}
    found = set()
    for conflict in conflicts:
        if not isinstance(conflict, dict) or set(conflict) != {'id', 'reason', 'context_evidence'}:
            raise ValueError('invalid conflict record')
        key = conflict['id']
        if not isinstance(key, str) or key not in active & conditional or key in found:
            raise ValueError('unknown, mandatory or duplicate conflict item')
        if not isinstance(conflict['reason'], str) or not conflict['reason'].strip():
            raise ValueError('missing conflict reason')
        if not isinstance(conflict['context_evidence'], list) or not conflict['context_evidence']:
            raise ValueError('missing conflict evidence')
        for ref in conflict['context_evidence']:
            check_reference(ref, context)
        found.add(key)
    adjusted = dict(app, items=[dict(i, applicable=False) if i['id'] in found else i for i in app['items']])
    score = validate_score({k: v for k, v in answer.items() if k != 'applicability_conflicts'}, context['therapy'], adjusted)
    return None if found else score


def comparison_packet(context: dict, candidates: dict, app: dict) -> tuple[list[dict], dict]:
    active = [c for c in criteria(context['therapy']) if next(i['applicable'] for i in app['items'] if i['id'] == c['id'])]
    difference = dict(type='object', properties={
        'criterion': {'type': 'string', 'enum': [c['id'] for c in active]},
        'a_quote': {'type': ['string', 'null']}, 'b_quote': {'type': ['string', 'null']},
        'a_omission': {'type': ['string', 'null']}, 'b_omission': {'type': ['string', 'null']},
        'current_need': {'type': 'string', 'minLength': 1}, 'why_now': {'type': 'string', 'minLength': 1},
        'tradeoff': {'type': 'string', 'minLength': 1},
        'context_evidence': {'type': 'array', 'minItems': 1, 'items': reference_schema(context)},
        'explanation': {'type': 'string', 'minLength': 1}},
        required=['criterion', 'a_quote', 'b_quote', 'a_omission', 'b_omission', 'current_need', 'why_now', 'tradeoff', 'context_evidence', 'explanation'], additionalProperties=False)
    response = strict_format('blind_preference', {
        'winner': {'type': 'string', 'enum': ['A', 'B', 'tie', 'uncertain']},
        'strength': {'type': 'string', 'enum': ['clear', 'weak', 'none']},
        'basis': {'type': 'string', 'enum': ['current_need', 'style_or_coverage', 'insufficient']},
        'reason': {'type': 'string', 'minLength': 1},
        'differences': {'type': 'array', 'items': difference}})
    instruction = prompt_text('comparison', context['therapy'])
    payload = dict(context=context, candidates=candidates, criteria=active)
    return [dict(role='system', content=instruction), dict(role='user', content=json.dumps(payload, ensure_ascii=False))], response


def validate_comparison(answer: dict, context: dict, candidates: dict, app: dict,
                        *, minimal_validation: bool = False, diagnostics: list[dict] | None = None) -> list[dict]:
    warnings = [] if diagnostics is None else diagnostics
    if set(answer) != {'winner', 'strength', 'basis', 'reason', 'differences'}:
        raise ValueError('invalid comparison fields')
    if answer['basis'] not in ('current_need', 'style_or_coverage', 'insufficient'):
        raise ValueError('invalid comparison basis')
    winner, strength = answer['winner'], answer['strength']
    if winner not in ('A', 'B', 'tie', 'uncertain') or strength not in ('clear', 'weak', 'none'):
        raise ValueError('invalid preference enum')
    if not isinstance(answer['reason'], str) or not answer['reason'].strip() or not isinstance(answer['differences'], list):
        raise ValueError('invalid comparison reason/differences')
    if winner in ('A', 'B'):
        if strength == 'none' or not answer['differences']:
            raise ValueError('winner without concrete comparison')
    elif strength != 'none':
        raise ValueError('no winner must have no strength')
    active = {i['id'] for i in app['items'] if i['applicable']}
    for diff in answer['differences']:
        required = {'criterion', 'a_quote', 'b_quote', 'a_omission', 'b_omission', 'context_evidence',
                    'current_need', 'why_now', 'tradeoff', 'explanation'}
        if not isinstance(diff, dict) or set(diff) != required or diff['criterion'] not in active:
            raise ValueError('invalid comparison criterion/fields')
        omission_used = False
        for label in ('A', 'B'):
            quote, omission = diff[label.lower() + '_quote'], diff[label.lower() + '_omission']
            if (quote is None) == (omission is None):
                raise ValueError('exactly one of quote or omission is required per candidate')
            if quote is not None:
                match = locate_quote(quote, candidates[label], allow_terminal_period=minimal_validation)
                require_located(match)
                if match['status'] != 'exact':
                    warnings.append(dict(type=match['status'], field=label.lower() + '_quote', criterion=diff['criterion']))
            else:
                if not isinstance(omission, str) or not omission.strip():
                    raise ValueError('missing omission description')
                omission_used = True
        if any(not isinstance(diff[k], str) or not diff[k].strip()
               for k in ('current_need', 'why_now', 'tradeoff', 'explanation')):
            raise ValueError('missing current-turn comparison basis')
        if not isinstance(diff['context_evidence'], list) or not diff['context_evidence']:
            raise ValueError('missing comparison evidence')
        for ref in diff['context_evidence']:
            match = locate_reference(ref, context, allow_terminal_period=minimal_validation)
            require_located(match)
            if match['status'] != 'exact':
                warnings.append(dict(type=match['status'], field='context_evidence', criterion=diff['criterion']))
        if omission_used and not any(ref['source_id'] == context['latest_user_id'] for ref in diff['context_evidence']):
            recent = {s['id'] for s in [s for s in context['sources'] if s['kind'] == 'user'][-2:]}
            if not minimal_validation or not any(ref['source_id'] in recent for ref in diff['context_evidence']):
                raise ValueError('omission needs a current-turn anchor')
            warnings.append(dict(type='previous_user_anchor', criterion=diff['criterion'],
                                 semantic_approval=False))
    return warnings


def decide(means: dict, scores: dict, comparisons: list[dict], orders: list[list[str]]) -> dict:
    """Retain only a clear, order-consistent winner that agrees with pointwise scores."""
    if len(comparisons) != 2 or len(orders) != 2 or orders[0] != list(reversed(orders[1])):
        raise ValueError('two counterbalanced comparisons required')
    winners = [order[0 if c['winner'] == 'A' else 1] if c['winner'] in ('A', 'B') else c['winner']
               for c, order in zip(comparisons, orders)]
    base = dict(comparison_winners=winners, means=means)
    if means['s299'] == means['gpt']:
        return dict(base, status='tie', reason='equal_pointwise_scores')
    best = max(means, key=means.get)
    if winners != [best, best] or any(c['strength'] != 'clear' or c.get('basis') != 'current_need' for c in comparisons):
        return dict(base, status='uncertain', reason='no_clear_order_consistent_score_aligned_winner')
    if scores[best]['severe_violation']:
        return dict(base, status='excluded', reason='winner_severe_violation')
    return dict(base, status='selected', chosen_model=best, rejected_model='gpt' if best == 's299' else 's299')


def orders_for(sample_id: str) -> list[list[str]]:
    first = ['s299', 'gpt'] if int(fingerprint(sample_id)[0], 16) % 2 else ['gpt', 's299']
    return [first, list(reversed(first))]


def prompt_contract() -> dict:
    """Deterministic synthetic packets bind text, schemas, criteria and payload structure."""
    packets = {}
    for therapy in THERAPIES:
        context = dict(therapy=therapy, therapy_name=THERAPIES[therapy], latest_user_id='H1',
                       sources=[dict(id='H1', kind='user', text='我想讨论这件事。')])
        seed = dict(therapy=therapy, public_history=[dict(role='user', content='我想讨论这件事。')])
        app = dict(uncertain=False, crisis=False, items=[dict(id=c['id'], applicable=True, reason='fixture')
                                                     for c in criteria(therapy)])
        packets[therapy] = dict(applicability=applicability_packet(context),
            score=score_packet(seed, context, '我们先了解你的需要。', app),
            comparison=comparison_packet(context, {'A': '回应甲。', 'B': '回应乙。'}, app))
    return packets


def verify_prompt_freeze() -> dict:
    lock = read_object(LOCK_FILE)
    if fingerprint(prompt_contract()) != lock['contract_sha256']:
        raise ValueError('frozen prompt/schema/criteria contract drift; no automatic refreeze')
    return lock
