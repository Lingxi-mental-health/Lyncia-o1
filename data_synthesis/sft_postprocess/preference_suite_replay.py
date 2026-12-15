"""Replay v0.3 receipts under a separate admission policy; never rescore or resend."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .files import digest, read_object, rows, write_json, write_rows
from .preference_data import fingerprint
from .preference_rejudge import review_entry
from .preference_replay import snapshot
from .preference_review import VERSION, verify_prompt_freeze
from .preference_tiers import POLICY, policy_identity


def archived_inputs(source: Path) -> tuple[dict, list[dict], dict, dict]:
    manifest = read_object(source / 'plan/manifest.json')
    if manifest['rubric_version'] != VERSION or manifest['prompt_freeze'] != verify_prompt_freeze():
        raise ValueError('only the frozen v0.3 archive can be replayed as v0.3')
    if digest(source / 'plan/entries.jsonl') != manifest['entries_sha256']:
        raise ValueError('archive entries changed')
    for name, sha in manifest['sources'].items():
        if digest(Path(name)) != sha:
            raise ValueError('archived candidate provenance changed')
    entries = [e for _, e in rows(source / 'plan/entries.jsonl')]
    results = [r for _, r in rows(source / 'execution/outcomes.jsonl')]
    previous = {r['sample_id']: r for r in results}
    if (len(previous) != len(results) or len(entries) != len(results)
            or {e['seed']['sample_id'] for e in entries} != set(previous)):
        raise ValueError('archive result coverage mismatch')
    receipts = {}
    for folder in sorted((source / 'execution/calls').iterdir()):
        request = read_object(folder / 'request.json')
        response = read_object(folder / 'response.json')
        key = request['sample_id'], request['stage']
        if (folder.name != fingerprint(request) or key in receipts
                or read_object(folder / 'received.json')['sha256'] != fingerprint(response)):
            raise ValueError('archive receipt identity mismatch')
        receipts[key] = request, response
    return manifest, entries, previous, receipts


def replay(source: Path, output: Path) -> dict:
    source, output = source.resolve(strict=True), output.resolve()
    manifest, entries, previous, receipts = archived_inputs(source)
    roots = [source, Path(manifest['source_run']).resolve(strict=True)]
    if any(output == root or root in output.parents or output in root.parents for root in roots):
        raise ValueError('replay output must not overlap any source run')
    before = snapshot(roots)
    used = set()

    def cached(sid: str, stage: str, packet: tuple[list[dict], dict]) -> dict:
        key = sid, stage
        if key not in receipts:
            raise ValueError('missing archived response; no generation or inference is permitted')
        request, response = receipts[key]
        expected = dict(kind='judge', sample_id=sid, stage=stage, rubric_version=VERSION,
            body=dict(model=manifest['judge_model'], messages=packet[0], response_format=packet[1],
                      temperature=0, max_tokens=4096, n=1, stream=False))
        if request != expected:
            raise ValueError('frozen request does not match archived receipt')
        used.add(key)
        return response

    outcomes, changes = [], []
    for entry in entries:
        sid = entry['seed']['sample_id']
        original = previous[sid]
        if review_entry(entry, cached) != original:
            raise ValueError('strict v0.3 replay differs from original result')
        result = review_entry(entry, cached, admission_policy=POLICY)
        result['original_result_sha256'] = fingerprint(original)
        result['original_decision'] = {k: original[k] for k in ('status', 'chosen_model', 'means') if k in original}
        outcomes.append(result)
        changes.append(dict(case_key=result['case_key'], original_status=original['status'],
            status=result['status'], tier=result.get('tier'), chosen_model=result.get('chosen_model'),
            warnings=result.get('validation_warnings', []), errors=result.get('validation_errors', [])))
    if used != set(receipts):
        raise ValueError('archive contains unconsumed requests')
    if snapshot(roots) != before:
        raise ValueError('source files changed during replay')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_rows(output / 'outcomes.jsonl', outcomes)
    for tier, name in [('A', 'pairs_A.jsonl'), ('B', 'candidates_B.jsonl')]:
        write_rows(output / name, [r for r in outcomes if r['status'] == 'selected' and r['tier'] == tier])
    write_json(output / 'source-hashes.json', before)
    summary = dict(admission_policy=POLICY, admission_identity=policy_identity(),
        prompt_freeze=verify_prompt_freeze(), contexts=len(entries),
        archived_receipts=len(receipts), strict_replay_exact=True, model_calls=0, candidate_generations=0,
        training_started=False, api_cost_usd='0', source_files_unchanged=True, protected_files=len(before),
        statuses=dict(Counter(r['status'] for r in outcomes)), tiers=dict(Counter(r['tier'] for r in outcomes if r.get('tier'))),
        coverage=dict(real_receipts=['pmt', 'pdt'], new_schools='offline synthetic checks only'), changes=changes)
    write_json(output / 'summary.json', summary)
    return summary
