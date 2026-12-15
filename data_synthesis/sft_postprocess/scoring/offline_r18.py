"""R18 offline input preparation; no clients and no scoring calls.

The workspace supplies normalized input-v1 records. Native versions own their
parser, label vocabulary, rubric selection and request builders here.
"""
from __future__ import annotations

import json
from types import SimpleNamespace


def versions() -> tuple[str, str]:
    from harness_rl.reward import r18
    from harness_rl.reward.rubrics import v6
    return r18.VERSION, v6.VERSION


def prompt_size(messages: list[dict], schema: dict) -> dict:
    payload = json.dumps({'messages': messages, 'schema': schema}, ensure_ascii=False)
    return {'characters': len(payload), 'utf8_bytes': len(payload.encode('utf-8'))}


def inspect_target(item: dict) -> dict:
    from harness_rl.schema.action import parse
    from harness_rl.reward.skill_valid import SessionSkillValidator
    from harness_rl.reward import readability, skill_consistency

    action = parse(item['target_raw'])
    out = {'format_ok': action.format_ok, 'violations': action.violations,
           'wants_end': action.wants_end, 'spoken_isolated': action.spoken_isolated,
           'spoken': action.spoken, 'emotions': action.emotions, 'risks': action.risks,
           'skill_validation': None, 'prompt_sizes': {}}
    state = item.get('pre_session_state')
    if state:
        try:
            validated = SessionSkillValidator(item['skill_candidates'], state['modality']).validate(action.skill_refs)
            out['skill_validation'] = {'valid': validated.valid, 'errors': validated.errors,
                                       'resolved': validated.resolved}
        except (KeyError, ValueError, TypeError) as exc:
            out['skill_validation'] = {'valid': None, 'error_type': type(exc).__name__}
    history = '\n'.join(('咨询师: ' if m['role'] == 'assistant' else '来访者: ') + m['content']
                        for m in item['judge_history'])
    if action.format_ok and action.spoken.strip():
        _, _, messages, schema = readability.prepare_request(history, action.spoken)
        out['prompt_sizes']['readability'] = prompt_size(messages, schema)
        valid = out['skill_validation']
        if valid and valid['valid'] == 1:
            _, _, messages, schema = skill_consistency.prepare_request(
                history, action.spoken, valid['resolved'], modality=state['modality'],
                stage=state['stage'], goals='\n'.join(state.get('session_focus', [])))
            out['prompt_sizes']['skill_consistency'] = prompt_size(messages, schema)
    return out


def inspect_session(item: dict, stages: tuple[str, ...]) -> dict:
    from harness_rl.reward import r18, r16_v6

    state = item['pre_session_state']
    if not state:
        return {'status': 'missing_state'}
    native_state = SimpleNamespace(**state)
    segments = {f'm{i}': {'role': 'counselor' if m['role'] == 'counselor' else 'patient',
                          'text': m['content']} for i, m in enumerate(item['messages'])}
    plans = {}
    for stage_name in stages:
        stage = int(stage_name[1:])
        selection = r18.selected(native_state, stage)
        items = selection['items']
        context = {'therapy': state['modality'], 'therapy_stage': state['stage'],
                   'curriculum': f'C{stage}', 'unit': 'fragment',
                   'ended_by': 'unmapped', 'max_turns': item.get('source_turn_budget')}
        # Six-item planning batches are explicit estimates, not native token-budget admission.
        batches = []
        for start in range(0, len(items), 6):
            batch = items[start:start + 6]
            _, schema, messages = r16_v6.numeric_request(batch, segments, context)
            batches.append({'item_ids': [v['id'] for v in batch], **prompt_size(messages, schema)})
        plans[f'C{stage}'] = {'items': len(items), 'conditional_risk_items': sum(
            v['condition'] == 'risk_opportunity' for v in items), 'six_item_planning_batches': batches}
    return {'status': 'prepared_not_scored', 'rubrics': plans,
            'longitudinal_has_inputs': bool(state.get('history_list') and state.get('session_index', 0) >= 2)}
