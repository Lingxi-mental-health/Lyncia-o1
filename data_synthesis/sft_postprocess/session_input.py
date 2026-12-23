"""Route complete R18 sessions and original SFT targets to one scoring packet."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .files import read_object, rows as read_rows
from .full_input import stitch
from .normalize import target_input


SCHEMA = 'counselor.sft-full-session/v1'


def validate_packet(packet: dict, session_key: str, max_turns: int) -> dict:
    """Validate transport shape; the native parser validates labels and endings."""
    if packet.get('schema_version') != SCHEMA:
        raise ValueError('unsupported complete-session schema')
    if packet.get('session_key') != session_key or packet.get('max_turns') != max_turns:
        raise ValueError('complete-session identity or evaluation budget mismatch')
    if type(packet.get('max_turns')) is not int or not 1 <= max_turns <= 45:
        raise ValueError('invalid evaluation turn budget')
    state = packet.get('pre_session_state')
    if not isinstance(state, dict) or not isinstance(packet.get('skill_candidates'), list):
        raise ValueError('complete session requires pre-session state and skill candidates')
    parts = session_key.split(':')
    if len(parts) != 3 or parts[0] != state.get('modality'):
        raise ValueError('complete-session modality differs from identity')
    if ('session_index' in state and parts[2] != f"s{state['session_index']}") or (
            'case_id' in state and state['case_id'] not in (parts[1], f'{parts[0]}_{parts[1]}')):
        raise ValueError('complete-session state identity mismatch')
    if any(not isinstance(skill, dict) for skill in packet['skill_candidates']):
        raise ValueError('invalid complete-session skill candidates')
    turns = packet.get('turns')
    if not isinstance(turns, list) or not 1 <= len(turns) <= 45:
        raise ValueError('complete session requires all original turns')
    for turn in turns:
        if not isinstance(turn, dict) or any(not isinstance(turn.get(k), str) for k in
                ('counselor_raw', 'counselor_spoken', 'patient_utterance')):
            raise ValueError('complete session requires original per-turn outputs')
    if packet.get('ended_by') not in ('counselor_end', 'turn_cap', 'patient_farewell', 'context_budget'):
        raise ValueError('complete session requires an observed ending')
    return packet


def raw_targets(raw: dict, state: dict, session_key: str) -> list[dict]:
    """Project existing teacher calls, without generating missing target labels."""
    parts = session_key.split(':')
    if (len(parts) != 3 or parts[0] != state.get('modality')
            or parts[2] != f"s{state.get('session_index')}"
            or state.get('case_id') not in (parts[1], f'{parts[0]}_{parts[1]}')):
        raise ValueError('raw session and pre-session identity mismatch')
    calls = raw.get('teacher_calls')
    if not isinstance(calls, list) or not calls:
        raise ValueError('raw session requires original teacher calls')
    result = []
    for i, call in enumerate(calls):
        if (not isinstance(call, dict) or not isinstance(call.get('messages'), list)
                or not isinstance(call.get('text'), str)):
            raise ValueError('invalid original teacher call')
        messages = []
        for message in call['messages']:
            if not isinstance(message, dict):
                raise ValueError('invalid teacher context message')
            value = dict(message)
            if value.get('role') == 'assistant':
                value['learn'] = False
            messages.append(value)
        messages.append(dict(role='assistant', content=call['text'], learn=True))
        result.append(dict(messages=messages, meta=dict(
            therapy=parts[0], case=parts[1], session_number=raw.get('session'),
            turn_of_session=i, turns_in_session=len(calls),
            is_final_turn=call['text'].rstrip().endswith('</end>'),
            state_ref=raw.get('state_ref'), stop_reason=raw.get('stop_reason'))))
    return result


def load_session(source: Path, config: dict) -> tuple[dict, list[Path]]:
    """Auto-detect supported inputs; select one explicit session, never a fragment."""
    key, cap = config['session_key'], config['max_turns']
    state_path = Path(config['state_file']).resolve(strict=True) if config.get('state_file') else None
    raw_path = Path(config['raw_file']).resolve(strict=True) if config.get('raw_file') else None
    state = read_object(state_path) if state_path else None
    raw = read_object(raw_path) if raw_path else None
    sources = [source] + [p for p in (state_path, raw_path) if p is not None]
    if source.suffix.lower() == '.jsonl':
        value = [row for line, row in read_rows(source) if target_input(row, line)['session_key'] == key]
    else:
        value = read_object(source)
        if 'schema_version' not in value and 'teacher_calls' not in value:
            value = value.get(key)
    if isinstance(value, dict) and 'schema_version' in value:
        packet = validate_packet(value, key, cap)
        if raw is not None or config.get('source_turn_budget') is not None:
            raise ValueError('complete packet cannot override original source evidence')
        if state is not None and state != packet['pre_session_state']:
            raise ValueError('external state differs from complete session')
        return packet, sources
    if state is None:
        raise ValueError('SFT targets and raw sessions require state_file')
    if isinstance(value, dict) and 'teacher_calls' in value:
        if raw is not None:
            raise ValueError('raw session input cannot also specify raw_file')
        raw = value
        value = raw_targets(raw, state, key)
    return _stitch_selected(value, state, raw, config), sources


def _stitch_selected(value: object, state: dict, raw: Optional[dict], config: dict) -> dict:
    if not isinstance(value, list) or not value or any(not isinstance(row, dict) for row in value):
        raise ValueError('selected session has no original SFT target rows')
    packet = stitch(value, state, config['max_turns'], raw, config.get('source_turn_budget'))
    if packet['session_key'] != config['session_key']:
        raise ValueError('selected session identity differs from target rows')
    return packet
