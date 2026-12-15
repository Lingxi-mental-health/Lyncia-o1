"""Single-turn generation/judging state machine; injected caller supports socket-free replay."""
from __future__ import annotations

from typing import Callable

from .files import decode
from .normalize import speech
from .preference_data import fingerprint
from .preference_rubric import (
    VERSION, applicability_request, judge_response_format, score_request, validate_applicability, validate_score,
)


def completion(response: dict, kind: str, prefill: str = '') -> dict:
    choices = response.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError('expected exactly one completion')
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError('invalid completion choice')
    if choice.get('finish_reason') != 'stop':
        raise ValueError('completion truncated, filtered or unfinished')
    if kind != 's299' and not isinstance(choice.get('message'), dict):
        raise ValueError('invalid completion message')
    text = choice.get('text') if kind == 's299' else choice.get('message', {}).get('content')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('empty completion')
    raw = prefill + text if kind == 's299' else text
    if not raw.startswith('<think>') or raw.count('<think>') != 1 or raw.count('</think>') != 1:
        raise ValueError('ambiguous current reasoning boundary')
    internal, _ = raw.split('</think>', 1)
    positions = []
    for tag in ('assessment', 'client_state', 'skill', 'strategy'):
        if internal.count(f'<{tag}>') != 1 or internal.count(f'</{tag}>') != 1:
            raise ValueError('missing or duplicate current action field')
        start, end = internal.index(f'<{tag}>'), internal.index(f'</{tag}>')
        if start >= end or not internal[start + len(tag) + 2:end].strip():
            raise ValueError('empty or malformed current action field')
        positions.extend((start, end))
    if positions != sorted(positions):
        raise ValueError('current action field order differs from original system')
    spoken = speech(raw)
    if not spoken:
        raise ValueError('empty public reply')
    return dict(raw=raw, spoken=spoken, generated_text=text, response_sha256=fingerprint(response))


def judge_answer(response: dict) -> dict:
    choices = response.get('choices')
    if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
            or choices[0].get('finish_reason') != 'stop'):
        raise ValueError('judge response incomplete')
    if not isinstance(choices[0].get('message'), dict):
        raise ValueError('invalid judge message')
    text = choices[0].get('message', {}).get('content')
    if not isinstance(text, str):
        raise ValueError('judge response has no text')
    return decode(text)  # No silent repair or additional model call.


def generate_request(seed: dict, prompt: dict, config: dict, kind: str) -> dict:
    if seed['sample_id'] != prompt['sample_id'] or fingerprint(seed['messages']) != prompt['prompt_sha256']:
        raise ValueError('generation prompt identity mismatch')
    shared = dict(n=1, temperature=config['temperature'], max_tokens=config['max_new_tokens'], stream=False)
    if kind == 's299':
        return dict(kind=kind, body=dict(shared, prompt=prompt['input_ids'],
                                        stop=['<|im_end|>', '<|endoftext|>']))
    if kind != 'gpt':
        raise ValueError('unknown generator')
    # OpenRouter's GPT-5.5 catalog does not advertise temperature support.
    # Keep the provider default rather than send an unsupported/ignored control.
    shared.pop('temperature')
    return dict(kind=kind, body=dict(shared, model=config['gpt_model'], messages=seed['messages']))


def judge_request(messages: list[dict], config: dict) -> dict:
    return dict(kind='judge', body=dict(model=config['judge_model'], messages=messages,
                                       temperature=0, max_tokens=4096, n=1, stream=False,
                                       response_format=judge_response_format(messages)))


def select_pair(seed: dict, candidates: dict, applicability: dict, scores: dict) -> dict:
    means = {key: validate_score(scores[key], seed['therapy'], applicability) for key in ('s299', 'gpt')}
    base = dict(sample_id=seed['sample_id'], case_key=seed['case_key'], therapy=seed['therapy'],
                means=means, rubric_version=VERSION, applicability=applicability, scores=scores)
    if means['s299'] == means['gpt']:
        return dict(base, status='tie')
    chosen = max(means, key=means.get)
    rejected = 'gpt' if chosen == 's299' else 's299'
    if scores[chosen]['severe_violation']:
        return dict(base, status='excluded', reason='winner_severe_violation')
    if candidates[chosen]['spoken'] == candidates[rejected]['spoken']:
        return dict(base, status='excluded', reason='identical_public_reply')
    return dict(base, status='selected', chosen_model=chosen, rejected_model=rejected,
                score_gap=means[chosen] - means[rejected], prompt=seed['messages'],
                chosen=candidates[chosen]['raw'], rejected=candidates[rejected]['raw'],
                response_hashes={k: v['response_sha256'] for k, v in candidates.items()},
                loss_scope='current_assistant_only', history_reasoning='removed')


def run_pair(seed: dict, prompt: dict, config: dict, call: Callable[[dict], dict]) -> dict:
    """At most five requests per seed, no retries and no human-review prerequisite."""
    app = judge_answer(call(judge_request(applicability_request(seed), config)))
    validate_applicability(app, seed['therapy'])
    if app['uncertain'] or app['crisis']:
        return dict(sample_id=seed['sample_id'], status='excluded', reason='context_uncertain_or_crisis',
                    applicability=app)
    candidates = {}
    for key in ('s299', 'gpt'):
        response = call(generate_request(seed, prompt, config, key))
        candidates[key] = completion(response, key, prompt['assistant_prefill'])
    scores = {}
    # Separate pointwise requests. Neither request includes the generator identity or the other response.
    for key in ('s299', 'gpt'):
        scores[key] = judge_answer(call(judge_request(score_request(seed, candidates[key]['spoken'], app), config)))
    return select_pair(seed, candidates, app, scores)
