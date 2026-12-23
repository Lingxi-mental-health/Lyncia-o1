"""Pinned single-turn criteria for the three additional schools; no native imports."""
from __future__ import annotations

from pathlib import Path

from .files import digest, read_object

EXTRA_SCHOOLS = ('bt', 'cbt', 'het')
SCHOOLS = ('bt', 'cbt', 'het', 'pdt', 'pmt')
ROOT = Path(__file__).parent
CATALOG = ROOT / 'preference_schools.json'
PROMPTS = ROOT / 'preference_school_prompts_v1.json'
LOCK = ROOT.parent / 'recipes/three_school_judge_v1.lock.json'
VERSION = 'bt-cbt-het-turn-preference/v1'


def school(therapy: str) -> dict:
    if therapy not in EXTRA_SCHOOLS:
        raise ValueError('unsupported additional school')
    return read_object(CATALOG)[therapy]


def score_bounds(therapy: str) -> tuple[int, int]:
    if therapy in ('pdt', 'pmt'):
        return (0, 6) if therapy == 'pdt' else (1, 5)
    return tuple(school(therapy)['scale'])


def extra_prompt(therapy: str, stage: str) -> str:
    lock = read_object(LOCK)
    if (lock['version'] != VERSION or digest(PROMPTS) != lock['prompt_sha256']
            or digest(CATALOG) != lock['criteria_sha256']):
        raise ValueError('frozen three-school prompt/criteria drift; do not regenerate lock')
    return read_object(PROMPTS)['schools'][therapy][stage]


def extra_contract() -> dict:
    from .preference_review import applicability_packet, comparison_packet, score_packet
    packets = {}
    for therapy in EXTRA_SCHOOLS:
        context = dict(therapy=therapy, therapy_name=school(therapy)['name'], latest_user_id='H1',
                       sources=[dict(id='H1', kind='user', text='我想讨论这件事。')])
        seed = dict(therapy=therapy, public_history=[dict(role='user', content='我想讨论这件事。')])
        app = dict(uncertain=False, crisis=False, items=[dict(id=c['id'], applicable=True, reason='fixture')
                                                     for c in school(therapy)['items']])
        packets[therapy] = dict(applicability=applicability_packet(context),
            score=score_packet(seed, context, '我们先了解你的需要。', app),
            comparison=comparison_packet(context, {'A': '回应甲。', 'B': '回应乙。'}, app))
    return packets


def verify_extra_freeze() -> dict:
    from .preference_data import fingerprint
    lock = read_object(LOCK)
    if fingerprint(extra_contract()) != lock['contract_sha256']:
        raise ValueError('frozen three-school request contract drift; no automatic refreeze')
    return lock
