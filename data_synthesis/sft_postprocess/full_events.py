"""Validate observed source events before mapping them to native R18 inputs."""
from __future__ import annotations

from typing import Optional

from .normalize import raw_alignment, session_input


def source_ending(raw: dict, targets: list[dict], public: list[dict],
                  source_turn_budget: Optional[int]) -> tuple[str, str, dict]:
    """Require exact source dialogue, identity, and a non-conflicting stop reason."""
    first = targets[0]
    meta = first['source_meta']
    if (raw.get('session') != first['session_number']
            or raw.get('state_ref') != meta.get('state_ref')
            or not meta.get('state_ref')
            or len(raw.get('teacher_calls', [])) != len(targets)):
        raise ValueError('raw session identity or turn coverage mismatch')
    if source_turn_budget is not None and (
            type(source_turn_budget) is not int or source_turn_budget < len(targets)):
        raise ValueError('source turn budget contradicts observed targets')
    for target in targets:
        if raw_alignment(target, raw):
            raise ValueError('raw teacher history or speech differs from target')
        if target['source_meta'].get('stop_reason') != raw.get('stop_reason'):
            raise ValueError('target stop reason differs from raw source')
    observed = session_input(raw, {}, first['session_key'])
    messages = [dict(role='assistant' if m['role'] == 'counselor' else 'user',
                     content=m['content']) for m in observed['messages']]
    if messages[:len(public)] != public:
        raise ValueError('raw visible dialogue differs from reconstructed targets')
    tail = messages[len(public):]
    if len(tail) > 1 or (tail and tail[0]['role'] != 'user'):
        raise ValueError('unsupported trailing source events')
    # Only a final empty patient event can be represented as an empty response.
    if any(e['index'] != len(raw['visible_history']) - 1 or e['role'] not in ('patient', 'client')
           for e in observed['empty_events']):
        raise ValueError('unsupported empty source event')
    reason = raw.get('ended_by')
    mapping = dict(counselor_end='counselor_end', visitor_end='patient_farewell',
                   turn_budget='turn_cap', context_budget='context_budget')
    if reason not in mapping or raw.get('stop_reason') != reason:
        raise ValueError('unknown or conflicting source ending')
    if reason == 'turn_budget' and source_turn_budget != len(targets):
        raise ValueError('turn-budget ending requires exact original generation cap')
    if reason == 'counselor_end' and not targets[-1]['target_raw'].rstrip().endswith('</end>'):
        raise ValueError('counselor ending lacks original end marker')
    trailing = tail[0]['content'] if tail else ''
    evidence = dict(schema_version='counselor.sft-source-events/v1',
                    source_ended_by=reason, source_stop_reason=raw['stop_reason'],
                    dialogue_alignment='exact', trailing_patient_reply=trailing)
    return mapping[reason], trailing, evidence
