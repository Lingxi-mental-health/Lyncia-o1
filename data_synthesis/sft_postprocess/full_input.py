"""Recover one complete SFT session from exact per-turn target exports."""
from __future__ import annotations

from typing import Optional

from .full_events import source_ending
from .normalize import skill_candidates, target_input


def stitch(rows: list[dict], state: dict, max_turns: int,
           raw: Optional[dict] = None, source_turn_budget: Optional[int] = None) -> dict:
    """Require original labels for every turn; never synthesize hidden predictions.

    max_turns is the explicitly selected evaluation budget, not an inferred
    historical generation setting. With raw source evidence, preserve the
    observed stopping reason and trailing patient response.
    """
    if type(max_turns) is not int or not 1 <= max_turns <= 45 or not rows:
        raise ValueError('explicit evaluation turn budget and source rows required')
    indexed = {}
    for line, row in enumerate(rows, 1):
        item = target_input(row, line)
        index = item['turn_of_session']
        if type(index) is not int or index < 0:
            raise ValueError('missing original turn index')
        if index in indexed:
            previous = indexed[index]
            if (previous['target_raw'] != item['target_raw']
                    or previous['history'] != item['history']
                    or previous['system_prompt'] != item['system_prompt']
                    or {k: v for k, v in previous['source_meta'].items()
                        if k not in ('oversample', 'skill_repair_source_line')}
                    != {k: v for k, v in item['source_meta'].items()
                        if k not in ('oversample', 'skill_repair_source_line')}):
                raise ValueError('conflicting duplicate target')
        indexed[index] = item
    count = len(indexed)
    if sorted(indexed) != list(range(count)):
        raise ValueError('missing original target turns')
    ordered = [indexed[i] for i in range(count)]
    first = ordered[0]
    if (state.get('modality') != first['therapy']
            or state.get('case_id') not in (first['case'], f"{first['therapy']}_{first['case']}")
            or state.get('session_index') != first['session_number']):
        raise ValueError('pre-session state identity mismatch')
    opener = {'role': 'user', 'content': f"这是第{first['session_number']}次会话"}
    if first['history'] != [opener]:
        raise ValueError('unsupported or missing counselor-first opening event')
    candidates, match = skill_candidates(first['system_prompt'], state)
    if match == 'unverified':
        raise ValueError('session candidates not verified against original prompt')
    public, turns = [], []
    for i, item in enumerate(ordered):
        meta = item['source_meta']
        if (item['session_key'] != first['session_key']
                or item['system_prompt'] != first['system_prompt']
                or meta.get('turns_in_session') != count
                or (raw is None and meta.get('is_final_turn') is not (i == count - 1))):
            raise ValueError('inconsistent session identity, count, prompt or final event')
        history = item['history']
        if history and history[0] == opener:
            history = history[1:]
        if i:
            if not history or history[-1]['role'] != 'user':
                raise ValueError('missing patient response between targets')
            public.append(history[-1])
            turns[-1]['patient_utterance'] = history[-1]['content']
        expected = public[-len(history):] if history else public
        if history != expected:
            raise ValueError('source history is not the reconstructed causal suffix')
        ending = item['target_raw'].rstrip().endswith('</end>')
        if raw is not None and meta.get('is_final_turn') is not ending:
            raise ValueError('source final-turn flag differs from emitted end marker')
        if raw is not None and 'is_last_observed_assistant' in meta:
            if meta['is_last_observed_assistant'] is not (i == count - 1):
                raise ValueError('source last-observed flag differs from target coverage')
        if (raw is None and ending != (i == count - 1)) or (ending and i < count - 1):
            raise ValueError('missing or premature counselor end marker')
        turns.append(dict(counselor_raw=item['target_raw'],
                          counselor_spoken=item['target_spoken'], patient_utterance=''))
        public.append({'role': 'assistant', 'content': item['target_spoken']})
    ended_by, event_evidence = 'counselor_end', None
    if raw is not None:
        ended_by, trailing, event_evidence = source_ending(raw, ordered, public, source_turn_budget)
        turns[-1]['patient_utterance'] = trailing
    elif source_turn_budget is not None:
        raise ValueError('source budget requires original session evidence')
    return dict(schema_version='counselor.sft-full-session/v1', session_key=first['session_key'],
                pre_session_state=state, skill_candidates=candidates, turns=turns,
                ended_by=ended_by, max_turns=max_turns,
                source_events=event_evidence,
                provenance=dict(adapter='sft-target-stitch/v1', source_rows=len(rows),
                                duplicate_rows=len(rows) - count, history_alignment='exact_suffix',
                                candidate_alignment=match, source_turn_budget=source_turn_budget,
                                evaluation_budget=max_turns))
