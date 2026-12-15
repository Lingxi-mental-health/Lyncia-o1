"""Streaming old SFT inventory and deterministic CBT pilot selection."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from .files import text_digest, write_json, write_rows
from .normalize import target_input


def prepare_baseline(source: Path, output: Path, seed: str = 'sft-quality-20261023') -> dict:
    """Scan the entire baseline once; never alter the source or its train/eval split."""
    output.mkdir(parents=True, exist_ok=False)
    checksum = hashlib.sha256()
    cases, sessions, therapies, errors = set(), set(), Counter(), Counter()
    choices = defaultdict(dict)
    count = 0
    with source.open('rb') as handle:
        for line, raw in enumerate(handle, 1):
            checksum.update(raw)
            row = json.loads(raw)
            meta = row['meta']
            key = (meta['therapy'], str(meta['case']))
            cases.add(key)
            sessions.add((*key, meta['session_number']))
            therapies[meta['therapy']] += 1
            count += 1
            try:
                target_input(row, line)
            except (ValueError, KeyError, TypeError) as exc:
                errors[type(exc).__name__] += 1
                continue
            if meta['therapy'] != 'cbt' or not meta.get('has_preceding_client_utterance'):
                continue
            match = re.search(r'【当前治疗阶段】\s*([^\n]+)', row['messages'][0]['content'])
            if not match:
                continue
            stage = match.group(1).strip()
            rank = text_digest(f'{seed}/{line}')
            if stage not in choices[key] or rank < choices[key][stage]['rank']:
                choices[key][stage] = {'rank': rank, 'line': line, 'row': row}
    complete = [case for case, stages in choices.items() if len(stages) == 3]
    selected_cases = sorted(complete, key=lambda k: text_digest(seed + '/'.join(k)))[:10]
    selected = [v for key in selected_cases for _, v in sorted(choices[key].items())]
    manifest = {'source': str(source.resolve()), 'sha256': checksum.hexdigest(), 'rows': count,
                'cases': len(cases), 'sessions': len(sessions), 'therapy_rows': dict(therapies),
                'structural_errors': dict(errors), 'seed': seed,
                'selection': '10 CBT cases with all three observed therapeutic stages; one target per stage',
                'selected_cases': [list(key) for key in selected_cases],
                'selected_lines': [v['line'] for v in selected], 'selected_rows': len(selected),
                'bias': 'requires three observed stages and preceding patient input; not population random sample',
                'independent_source_sessions': 'not_reconstructed_from_prefixes'}
    write_rows(output / 'selected.jsonl', [v['row'] for v in selected])
    write_json(output / 'inventory.json', manifest)
    return manifest
