"""Offline S4 preference seeds: exact prefixes, case isolation and deterministic sampling."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from .files import digest, rows, text_digest, write_json, write_rows
from .normalize import message_list, speech, target_input
from .preference_schools import SCHOOLS


def fingerprint(value: object) -> str:
    return text_digest(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))


def case_key(row: dict) -> str:
    meta = row.get('meta', {})
    therapy, case = meta.get('therapy'), meta.get('case')
    if not isinstance(therapy, str) or not therapy or not isinstance(case, (str, int)) or not str(case):
        raise ValueError('missing therapy/case identity')
    return f'{therapy.lower()}:{case}'


def prefix(row: dict) -> list[dict]:
    messages = message_list(row.get('messages'))
    if messages[0]['role'] != 'system' or messages[-1]['role'] != 'assistant':
        raise ValueError('expected original system and final assistant target')
    if messages[-2]['role'] != 'user':
        raise ValueError('prefix must end with a user message')
    # User decision: preserve system, but neither generator may see historical assistant reasoning.
    return [{'role': m['role'], 'content': speech(m['content']) if m['role'] == 'assistant'
             else m['content']} for m in messages[:-1]]


def source_inventory(train: Path, evaluation: Path, expected_cases: int) -> tuple[list[dict], dict]:
    protected, eval_prompts = set(), set()
    for _, row in rows(evaluation):
        protected.add(case_key(row))
        eval_prompts.add(fingerprint(prefix(row)))
    if len(protected) != expected_cases:
        raise ValueError(f'validation case count {len(protected)} != {expected_cases}')
    cases, seen, eligible = set(), set(), []
    excluded = Counter()
    for line, row in rows(train):
        key = case_key(row)
        cases.add(key)
        if key in protected:
            raise ValueError(f'train/eval case overlap: {key}')
        messages = prefix(row)
        identity = fingerprint(messages)
        if identity in eval_prompts:
            raise ValueError(f'train/eval prompt overlap at line {line}')
        meta = row['meta']
        therapy = meta['therapy'].lower()
        if therapy not in SCHOOLS:
            continue
        if meta.get('has_preceding_client_utterance') is False:
            excluded['opening_without_client'] += 1
            continue
        if identity in seen:
            excluded['duplicate_prompt'] += 1
            continue
        session, turn = meta.get('session_number'), meta.get('turn_of_session')
        if type(session) is not int or session < 1 or type(turn) is not int or turn < 0:
            raise ValueError(f'invalid session/turn at line {line}')
        seen.add(identity)
        eligible.append(dict(line=line, therapy=therapy, case_key=key, session=session,
                             turn=turn, prompt_sha256=identity))
    return eligible, dict(train_cases=sorted(cases), protected_cases=sorted(protected),
                          case_overlap=[], prompt_overlap=0, excluded=dict(excluded))


def sample_contexts(candidates: list[dict], counts: dict, seed: int) -> list[dict]:
    """Round robin over cases; one turn per session, avoiding adjacent-turn duplication."""
    selected = []
    for therapy, count in sorted(counts.items()):
        if therapy not in SCHOOLS or type(count) is not int or count < 1:
            raise ValueError('positive supported-school sample counts required')
        groups = defaultdict(list)
        for item in candidates:
            if item['therapy'] == therapy:
                groups[item['case_key']].append(item)
        def rank(value: object) -> str:
            return fingerprint([seed, value])
        keys = sorted(groups, key=rank)
        for key in keys:
            groups[key].sort(key=lambda item: rank(item['prompt_sha256']))
        chosen, sessions, case_counts = [], set(), Counter()
        while len(chosen) < count:
            progressed = False
            for key in keys:
                if case_counts[key] >= 10:
                    continue
                queue = groups[key]
                while queue and (key, queue[0]['session']) in sessions:
                    queue.pop(0)
                if queue:
                    item = queue.pop(0)
                    sessions.add((key, item['session']))
                    chosen.append(item)
                    case_counts[key] += 1
                    progressed = True
                if len(chosen) == count:
                    break
            if not progressed:
                raise ValueError(f'insufficient distinct sessions for {therapy}: {len(chosen)}/{count}')
        selected.extend(chosen)
    return sorted(selected, key=lambda item: (item['therapy'], item['case_key'], item['session']))


def prepare_seeds(config: dict, output: Path) -> dict:
    required = {'schema_version', 'train', 'eval', 'train_sha256', 'eval_sha256',
                'expected_eval_cases', 'counts', 'seed'}
    if set(config) != required or config['schema_version'] != 'counselor.preference-seeds/v1':
        raise ValueError('invalid seed configuration')
    if type(config['seed']) is not int or type(config['expected_eval_cases']) is not int:
        raise ValueError('seed and expected_eval_cases must be integers')
    if not isinstance(config['counts'], dict) or set(config['counts']) not in ({'pmt', 'pdt'}, set(SCHOOLS)):
        raise ValueError('pilot requires pmt/pdt or all five schools')
    train, evaluation = (Path(config[k]).resolve(strict=True) for k in ('train', 'eval'))
    sources = {str(p): digest(p) for p in (train, evaluation)}
    if sources[str(train)] != config['train_sha256'] or sources[str(evaluation)] != config['eval_sha256']:
        raise ValueError('source SHA256 mismatch; refusing a different S4 split')
    candidates, isolation = source_inventory(train, evaluation, config['expected_eval_cases'])
    chosen = sample_contexts(candidates, config['counts'], config['seed'])
    by_line = {item['line']: item for item in chosen}
    seeds = []
    for line, row in rows(train):
        if line not in by_line:
            continue
        validated = target_input(row, line)
        item = by_line[line]
        messages = prefix(row)
        if fingerprint(messages) != item['prompt_sha256']:
            raise ValueError('source changed during sampling')
        # Never persist original target, future metadata or private patient state in seed records.
        seeds.append({**item, 'sample_id': item['prompt_sha256'], 'messages': messages,
                      'public_history': validated['history'],
                      'system_sha256': text_digest(messages[0]['content'])})
    if any(digest(Path(path)) != sha for path, sha in sources.items()):
        raise ValueError('source changed during preparation')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_rows(output / 'seeds.jsonl', seeds)
    manifest = dict(schema_version='counselor.preference-manifest/v1', sources=sources,
                    counts=dict(Counter(s['therapy'] for s in seeds)),
                    selected_cases=dict(Counter(t for t, _ in {
                        (s['therapy'], s['case_key']) for s in seeds})),
                    eligible=dict(Counter(s['therapy'] for s in candidates)),
                    isolation=isolation, config=config, seeds_sha256=digest(output / 'seeds.jsonl'),
                    model_calls=0, training_started=False)
    write_json(output / 'manifest.json', manifest)
    return manifest
