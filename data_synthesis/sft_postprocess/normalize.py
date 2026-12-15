"""Normalize observed SFT exports without inventing labels or completion events."""
from __future__ import annotations

import re
from typing import Any

INTERNAL = re.compile(r'</?(?:think|assessment|client_state|emotion|intensity|risk|skill|strategy)\b', re.I)


def skill_candidates(prompt: str, state: dict) -> tuple[list[dict], str]:
    """Join missing legacy IDs only through an exact, unique prompt name match."""
    declared = set(re.findall(r'^-\s*(\d+)｜([^｜\n]+)｜([^\n]+)', prompt, re.M))
    candidates = state.get('suggested_skills', [])
    if not declared:
        return candidates, 'unverified'
    actual = {(str(s.get('skill_id', '')), s.get('sect', ''), s.get('skill_name', '')) for s in candidates}
    if actual == declared:
        return candidates, 'matched'
    by_name = {}
    for identifier, sect, name in declared:
        if name in by_name:
            raise ValueError('ambiguous prompt skill name')
        by_name[name] = (identifier, sect)
    effective, joined = [], False
    for item in candidates:
        value = dict(item)
        if not value.get('skill_id') or not value.get('sect'):
            identity = by_name.get(value.get('skill_name'))
            if identity is None:
                raise ValueError('legacy skill missing exact prompt identity')
            identifier, sect = identity
            if value.get('skill_id') not in (None, '', identifier) or value.get('sect') not in (None, '', sect):
                raise ValueError('legacy skill identity conflicts with prompt')
            value.update(skill_id=identifier, sect=sect)
            joined = True
        effective.append(value)
    actual = {(str(s.get('skill_id', '')), s.get('sect', ''), s.get('skill_name', '')) for s in effective}
    if actual != declared:
        raise ValueError('prompt and state skill candidates differ')
    return effective, 'exact_name_join_from_prompt' if joined else 'matched'


def speech(content: str) -> str:
    """Project only unambiguous speech; native parser remains authoritative for format."""
    if '<think>' in content or '</think>' in content:
        match = re.fullmatch(r'\s*<think>.*?</think>\s*(.*)', content, re.S)
        if not match:
            raise ValueError('ambiguous reasoning boundary')
        content = match.group(1)
    if INTERNAL.search(content):
        raise ValueError('internal tags in public speech')
    return content.strip().removesuffix('</end>').rstrip()


def message_list(value: Any) -> list[dict]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError('messages must contain context and target')
    for item in value:
        if (not isinstance(item, dict) or item.get('role') not in ('system', 'user', 'assistant')
                or not isinstance(item.get('content'), str) or not item['content'].strip()):
            raise ValueError('invalid message role/content')
        if 'learn' in item and type(item['learn']) is not bool:
            raise ValueError('learn must be boolean')
    return value


def target_input(row: dict, line: int) -> dict:
    messages = message_list(row.get('messages'))
    meta = row.get('meta')
    if not isinstance(meta, dict):
        raise ValueError('meta must be an object')
    if messages[0]['role'] != 'system' or any(m['role'] == 'system' for m in messages[1:]):
        raise ValueError('exactly one leading system message required')
    if messages[-1]['role'] != 'assistant':
        raise ValueError('target must be final assistant message')
    learned = [i for i, m in enumerate(messages) if m.get('learn') is True]
    if learned != [len(messages) - 1]:
        raise ValueError('exactly final assistant must have learn=true')
    if any(m.get('learn') is not False for m in messages[:-1] if m['role'] == 'assistant'):
        raise ValueError('history assistant requires explicit learn=false')
    roles = [m['role'] for m in messages[1:]]
    if any(a == b for a, b in zip(roles, roles[1:])):
        raise ValueError('consecutive dialogue roles')
    therapy, case = meta.get('therapy'), str(meta.get('case', ''))
    session = meta.get('session_number')
    if not isinstance(therapy, str) or not therapy or not case or type(session) is not int or session < 1:
        raise ValueError('missing therapy/case/one-based session_number')
    if 'session' in meta and (type(meta['session']) is not int or meta['session'] != session - 1):
        raise ValueError('session numbering disagreement')
    history = [{'role': m['role'], 'content': speech(m['content']) if m['role'] == 'assistant'
                else m['content']} for m in messages[1:-1]]
    if any(INTERNAL.search(m['content']) for m in history):
        raise ValueError('internal tags in history')
    return {'schema_version': 'counselor.sft-target-input/v1', 'line': line,
            'sample_id': str(meta.get('sample_id') or f'{therapy}_{case}/s{session}/line{line}'),
            'case_key': f'{therapy}:{case}', 'session_key': f'{therapy}:{case}:s{session}',
            'therapy': therapy, 'case': case, 'session_number': session,
            'turn_of_session': meta.get('turn_of_session'), 'history': history,
            'target_raw': messages[-1]['content'], 'target_spoken': speech(messages[-1]['content']),
            'source_meta': meta, 'system_prompt': messages[0]['content']}


def raw_alignment(target: dict, raw: dict) -> list[str]:
    """Compare exact generated prefix and output; do not use future summaries."""
    issues = []
    index = target['turn_of_session']
    calls = raw.get('teacher_calls', [])
    if type(index) is not int or index < 0 or index >= len(calls):
        return ['raw_target_index_invalid']
    call = calls[index]
    if not isinstance(call, dict):
        return ['raw_call_invalid']
    history = [{'role': m['role'], 'content': m['content']} for m in call.get('messages', [])
               if m.get('role') in ('user', 'assistant')]
    if history != target['history']:
        issues.append('history_differs_from_teacher_request')
    if speech(call.get('text', '')) != target['target_spoken']:
        issues.append('target_differs_from_teacher_output')
    return issues


def session_input(raw: dict, state: dict, key: str) -> dict:
    visible = raw.get('visible_history')
    if not isinstance(visible, list) or not visible:
        raise ValueError('raw visible_history missing')
    messages, empty_events = [], []
    for index, pair in enumerate(visible):
        if not isinstance(pair, list) or len(pair) != 2 or pair[0] not in ('counselor', 'client', 'patient'):
            raise ValueError('invalid raw dialogue pair')
        if not isinstance(pair[1], str) or INTERNAL.search(pair[1]):
            raise ValueError('invalid or private raw speech')
        if not pair[1].strip():
            empty_events.append({'index': index, 'role': pair[0]})
            continue
        messages.append({'role': 'counselor' if pair[0] == 'counselor' else 'client',
                         'content': speech(pair[1])})
    ended, stopped = raw.get('ended_by'), raw.get('stop_reason')
    # Record ambiguity instead of guessing which native termination event happened.
    conflict = ended == 'counselor_end' and stopped == 'turn_budget'
    return {'schema_version': 'counselor.sft-session-input/v1', 'session_key': key,
            'messages': messages, 'pre_session_state': state,
            'empty_events': empty_events,
            'source_ended_by': ended, 'source_stop_reason': stopped,
            'termination_mapping': 'needs_event_review', 'termination_conflict': conflict,
            'recorded_turns': raw.get('n_turns'), 'native_completion_ready': False,
            'excluded_fields': ['summary', 'review', 'patient_after_session', 'patient_init']}
