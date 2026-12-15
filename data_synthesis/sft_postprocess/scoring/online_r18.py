"""One-shot SFT judgments using native R18 builders and semantic validators.

This is partial observational scoring, not a reconstructed training episode.
No cloud client, retries, reward formula or rubric text is owned here.
"""
from __future__ import annotations

from types import SimpleNamespace

from scoring import offline_r18
from harness_rl.reward import r18, r16_v6, readability, skill_consistency
from harness_rl.reward.v6_budget import CloudBudget


def prepare(job: dict, stages: tuple[str, ...]) -> dict:
    """Rebuild a request from normalized records, never from cached native results."""
    item, dimension = job['record'], job['dimension']
    if dimension == 'session_rubrics':
        return _session(item, job, stages)
    if dimension not in ('readability', 'skill_consistency'):
        raise ValueError('unsupported online dimension')
    inspection = offline_r18.inspect_target(item)
    if not inspection['format_ok'] or not inspection['spoken'].strip():
        raise ValueError('target has no valid spoken reply')
    spoken = inspection['spoken']
    history = '\n'.join(('咨询师: ' if m['role'] == 'assistant' else '来访者: ') + m['content']
                        for m in item['judge_history'])
    if dimension == 'readability':
        current, previous, messages, form = readability.prepare_request(history, spoken)
        validation = dict(current=current, history=previous, spoken=spoken, dialogue=history)
        output = 1024
    else:
        valid = inspection['skill_validation']
        if not valid or valid['valid'] != 1:
            raise ValueError('skill consistency requires validated skill candidates')
        state = item['pre_session_state']
        current, refs, messages, form = skill_consistency.prepare_request(
            history, spoken, valid['resolved'], modality=state['modality'],
            stage=state['stage'], goals='\n'.join(state.get('session_focus', [])))
        validation = dict(current=current, refs=refs, spoken=spoken)
        output = 2048
    return dict(messages=messages, schema=form['json_schema']['schema'],
                max_tokens=output, validation=validation, dimension=dimension)


def _session(item: dict, job: dict, stages: tuple[str, ...]) -> dict:
    stage = job.get('stage')
    if stage not in stages:
        raise ValueError('session stage is outside the selected profile')
    state = item['pre_session_state']
    if not state or not item['messages']:
        raise ValueError('session requires state and transcript')
    available = {i['id']: i for i in r18.selected(SimpleNamespace(**state), int(stage[1:]))['items']}
    ids = job.get('rubric_ids')
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 6
            or any(not isinstance(i, str) or i not in available for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('smoke requires 1 to 6 unique selected rubric IDs')
    items = [available[i] for i in ids]
    # Unmapped ending cannot establish episode completion or a conditional risk opportunity.
    if any(i['condition'] == 'risk_opportunity' or i['id'] == 'v6_session_completion_1' for i in items):
        raise ValueError('conditional/completion rubrics require additional input adaptation')
    if any(m['role'] not in ('counselor', 'client') for m in item['messages']):
        raise ValueError('invalid normalized session role')
    segments = {f'm{i}': {'role': 'counselor' if m['role'] == 'counselor' else 'patient', 'text': m['content']}
                for i, m in enumerate(item['messages'])}
    context = dict(therapy=state['modality'], therapy_stage=state['stage'], curriculum=stage,
                   unit='fragment', ended_by='unmapped', max_turns=item.get('source_turn_budget'))
    _, schema, messages = r16_v6.numeric_request(items, segments, context)
    return dict(messages=messages, schema=schema, max_tokens=CloudBudget().output_tokens(ids),
                validation={'items': items}, dimension='session_rubrics',
                coverage={'selected': len(ids), 'available': len(available), 'complete': False})


def validate(prepared: dict, payload: dict) -> dict:
    """Native evidence/ID/score checks after transport JSON Schema validation."""
    data = prepared['validation']
    if prepared['dimension'] == 'readability':
        return readability.validate_selection(payload, data['current'], data['history'],
                                               data['spoken'], data['dialogue'])
    if prepared['dimension'] == 'skill_consistency':
        items = skill_consistency.validate_selection(payload, data['current'], data['refs'], data['spoken'])
        return {'score': sum(i['skill_consistency'] for i in items) / len(items),
                'items': items, 'judge_version': skill_consistency.VERSION}
    return {**r16_v6.normalize_rewards(payload, data['items']), 'version': r16_v6.VERSION,
            'coverage': prepared['coverage'], 'evidence_validation': 'not_requested'}
