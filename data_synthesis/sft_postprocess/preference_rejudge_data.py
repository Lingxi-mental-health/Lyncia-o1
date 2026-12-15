"""Freeze previously received candidates and v2 review context without model calls."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .files import digest, read_object, rows, write_json, write_rows
from .preference_data import fingerprint
from .preference_pairs import completion
from .preference_review import VERSION, review_context, verify_prompt_freeze
from .preference_rubric import rubric_identity


def implementation() -> dict:
    names = ('preference_rejudge.py', 'preference_rejudge_data.py', 'preference_review.py',
             'preference_native.py', 'preference_pairs.py', 'preference_rubric.py',
             'preference_data.py', 'normalize.py', 'files.py', 'preference_evidence.py',
             'preference_review_prompts_v03.json')
    return {name: digest(Path(__file__).with_name(name)) for name in names}


def archive_inputs(root: Path) -> tuple[dict, list[dict], dict, dict]:
    """Check archived hashes, not current v1 code identity: we are deliberately rejudging."""
    plan = read_object(root / 'plan-repair/manifest.json')
    files = {root / 'plan-repair/manifest.json': digest(root / 'plan-repair/manifest.json')}
    for name, sha in plan['files'].items():
        path = root / 'plan-repair' / name
        if Path(name).name != name or digest(path) != sha:
            raise ValueError('archived plan artifact changed')
        files[path] = sha
    seeds = [r for _, r in rows(root / 'plan-repair/seeds.jsonl')]
    prompts = {r['sample_id']: r for _, r in rows(root / 'plan-repair/prompts.jsonl')}
    if len({s['sample_id'] for s in seeds}) != len(seeds):
        raise ValueError('duplicate seed')
    isolation = read_object(root / 'plan-repair/isolation.json')['isolation']
    if isolation['case_overlap'] or isolation['prompt_overlap']:
        raise ValueError('source isolation failed')
    protected = set(isolation['protected_cases'])
    for seed in seeds:
        if seed['case_key'] in protected or fingerprint(seed['messages']) != seed['prompt_sha256']:
            raise ValueError('invalid seed identity/isolation')
    final = read_object(root / 'final/manifest.json')
    files[root / 'final/manifest.json'] = digest(root / 'final/manifest.json')
    for name, sha in final['files'].items():
        path = root / 'final' / name
        if Path(name).name != name or digest(path) != sha:
            raise ValueError('final archive changed')
        files[path] = sha
    old = {r['sample_id']: r for _, r in rows(root / 'final/outcomes.jsonl')}
    if set(old) != {s['sample_id'] for s in seeds}:
        raise ValueError('original result coverage mismatch')
    return plan, seeds, prompts, dict(files={str(p): sha for p, sha in files.items()}, old=old,
                                     protected_eval_cases=len(protected))


def collect_candidates(root: Path, seeds: list[dict], prompts: dict, provenance: dict) -> dict:
    byid = {s['sample_id']: s for s in seeds}
    candidates = {sid: {} for sid in byid}
    for phase in ('execution', 'repair'):
        for folder in sorted((root / phase / 'calls').iterdir()):
            request = read_object(folder / 'request.json')
            if request['kind'] not in ('gpt', 's299'):
                continue
            sid, kind = request['sample_id'], request['kind']
            if sid not in byid or kind in candidates[sid] or folder.name != fingerprint(request):
                raise ValueError('duplicate or invalid candidate request')
            response = read_object(folder / 'response.json')
            if read_object(folder / 'received.json')['sha256'] != fingerprint(response):
                raise ValueError('response receipt mismatch')
            if kind == 'gpt' and request['body']['messages'] != byid[sid]['messages']:
                raise ValueError('GPT input mismatch')
            if kind == 's299' and request['body']['prompt'] != prompts[sid]['input_ids']:
                raise ValueError('s299 input mismatch')
            for name in ('request.json', 'response.json', 'received.json'):
                path = folder / name
                provenance['files'][str(path)] = digest(path)
            try:
                candidate = completion(response, kind, prompts[sid]['assistant_prefill'])
                candidates[sid][kind] = dict(candidate, request_path=str(folder / 'request.json'))
            except ValueError as exc:
                candidates[sid][kind] = dict(invalid=str(exc), response_sha256=fingerprint(response))
    if any(set(c) != {'s299', 'gpt'} for c in candidates.values()):
        raise ValueError('missing candidate; regeneration is forbidden')
    return candidates


def prepare(source: Path, output: Path) -> dict:
    prompt_freeze = verify_prompt_freeze()
    source = source.resolve(strict=True)
    plan, seeds, prompts, provenance = archive_inputs(source)
    candidates = collect_candidates(source, seeds, prompts, provenance)
    entries = []
    for seed in seeds:
        old = provenance['old'][seed['sample_id']]
        entries.append(dict(seed=seed, context=review_context(seed), candidates=candidates[seed['sample_id']],
                            previous={k: old[k] for k in ('status', 'chosen_model', 'means') if k in old}))
    eligible = sum(all('invalid' not in c for c in e['candidates'].values()) for e in entries)
    config = plan['config']
    native = Path(config['psycheval_root'])
    if digest(native / 'src/eval/core/chat_client.py') != plan['native_client_sha256']:
        raise ValueError('native client identity changed')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_rows(output / 'entries.jsonl', entries)
    manifest = dict(schema_version='counselor.preference-rejudge/v1', rubric_version=VERSION, prompt_freeze=prompt_freeze,
        sources=provenance['files'], source_run=str(source), protected_eval_cases=provenance['protected_eval_cases'],
        counts=dict(Counter(s['therapy'] for s in seeds)), eligible=eligible, max_requests=eligible * 5,
        judge_model=config['judge_model'], native_root=str(native), native_client_sha256=plan['native_client_sha256'],
        rubric_sources=rubric_identity(native / 'prompts/eval')['sources'], implementation=implementation(),
        entries_sha256=digest(output / 'entries.jsonl'), candidate_generations=0, training_started=False,
        selection_rule='pointwise higher AND clear same winner under both blind orders; otherwise abstain')
    write_json(output / 'manifest.json', manifest)
    return manifest


def load(folder: Path) -> tuple[dict, list[dict]]:
    manifest = read_object(folder / 'manifest.json')
    if manifest.get('prompt_freeze') != verify_prompt_freeze():
        raise ValueError('prompt freeze differs from plan')
    if manifest['schema_version'] != 'counselor.preference-rejudge/v1' or manifest['rubric_version'] != VERSION:
        raise ValueError('unknown rejudge version')
    if manifest['implementation'] != implementation() or digest(folder / 'entries.jsonl') != manifest['entries_sha256']:
        raise ValueError('frozen implementation/entries changed')
    for path, sha in manifest['sources'].items():
        if digest(Path(path)) != sha:
            raise ValueError('source archive changed')
    native = Path(manifest['native_root'])
    if digest(native / 'src/eval/core/chat_client.py') != manifest['native_client_sha256']:
        raise ValueError('native client drift')
    if rubric_identity(native / 'prompts/eval')['sources'] != manifest['rubric_sources']:
        raise ValueError('source scales changed')
    entries = [r for _, r in rows(folder / 'entries.jsonl')]
    if len(entries) != sum(manifest['counts'].values()):
        raise ValueError('entry count mismatch')
    return manifest, entries
