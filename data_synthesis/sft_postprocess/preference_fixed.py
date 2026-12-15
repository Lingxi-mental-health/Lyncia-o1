"""Generate complete DPO pairs with an explicit school-level model preference."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
from typing import Callable

from .files import digest, read_object, reference, rows, write_json, write_rows
from .preference_pairs import completion, generate_request
from .preference_plan import implementation_identity, load_tokenizer, render
from .preference_run import OnlineCalls
from .preference_schools import SCHOOLS
from .preference_suite_live import ReceiptCalls, persist

CHOSEN = {'pmt': 'gpt', 'het': 'gpt', 'cbt': 'gpt', 'bt': 's299', 'pdt': 's299'}
POLICY = 'user-school-model-preference/v1'


def fixed_pair(seed: dict, prompt: dict, config: dict, caller: Callable) -> dict:
    """Keep full current completions; never infer a judge score from model identity."""
    base = dict(sample_id=seed['sample_id'], therapy=seed['therapy'], case_key=seed['case_key'],
                session=seed['session'], source_line=seed['line'], label_policy=POLICY)
    candidates, errors, attempts = {}, {}, {}
    for kind in ('s299', 'gpt'):
        attempts[kind] = []
        for attempt in range(2):
            request = dict(generate_request(seed, prompt, config, kind), sample_id=seed['sample_id'])
            if attempt:
                request['format_retry'] = attempt
            response = caller(request)
            try:
                candidates[kind] = completion(response, kind, prompt['assistant_prefill'])
            except ValueError as exc:
                attempts[kind].append(dict(attempt=attempt, status='invalid', error=str(exc)))
                errors[kind] = str(exc)
            else:
                attempts[kind].append(dict(attempt=attempt, status='valid'))
                errors.pop(kind, None)
                break
    base['generation_attempts'] = attempts
    if errors:
        return dict(base, status='invalid', errors=errors)
    if candidates['s299']['spoken'] == candidates['gpt']['spoken']:
        return dict(base, status='invalid', errors={'pair': 'identical_public_reply'})
    chosen = CHOSEN[seed['therapy']]
    rejected = 'gpt' if chosen == 's299' else 's299'
    return dict(base, status='selected', chosen_model=chosen, rejected_model=rejected,
                prompt=seed['messages'], chosen=candidates[chosen]['raw'], rejected=candidates[rejected]['raw'],
                response_hashes={k: v['response_sha256'] for k, v in candidates.items()},
                loss_scope='current_assistant_only', history_reasoning='removed', judge_scored=False)


def load_generation(folder: Path) -> tuple[dict, list[dict], dict]:
    manifest = read_object(folder / 'manifest.json')
    if manifest['schema_version'] != 'counselor.five-school-generation-plan/v1':
        raise ValueError('five-school generation plan required')
    if manifest['implementation'] != implementation_identity():
        raise ValueError('generation implementation drift')
    for name, sha in manifest['files'].items():
        if digest(reference(folder, name)) != sha:
            raise ValueError('generation artifact drift')
    seeds = [r for _, r in rows(folder / 'seeds.jsonl')]
    prompts = {r['sample_id']: r for _, r in rows(folder / 'prompts.jsonl')}
    isolation = read_object(folder / 'isolation.json')['isolation']
    if len(isolation['protected_cases']) != 34 or isolation['case_overlap'] or isolation['prompt_overlap']:
        raise ValueError('validation isolation failed')
    if (Counter(s['therapy'] for s in seeds) != manifest['counts'] or len(prompts) != len(seeds)
            or set(prompts) != {s['sample_id'] for s in seeds}):
        raise ValueError('seed coverage mismatch')
    tokenizer = load_tokenizer(manifest['config'])
    for seed in seeds:
        if seed['case_key'] in isolation['protected_cases']:
            raise ValueError('protected case in plan')
        if render(seed, tokenizer, manifest['config']) != prompts[seed['sample_id']]:
            raise ValueError('token input drift')
    return manifest, seeds, prompts


def generate_one(seed: dict, prompt: dict, generation: dict, output: Path, runtime: dict | None) -> dict:
    folder = output / 'samples' / seed['sample_id']
    online = None

    def send(request: dict) -> dict:
        nonlocal online
        if online is None:
            connections = folder / 'connections'
            connection = connections / str(len(list(connections.glob('*'))))
            connection.mkdir(parents=True, mode=0o700, exist_ok=False)
            online = OnlineCalls(dict(generation, max_requests=4), runtime, connection,
                                 allow_model_calls=True, rubric_schools=SCHOOLS)
            online.output = folder
        return online(request)

    caller = ReceiptCalls(folder, send if runtime is not None else None, budget=4)
    result = fixed_pair(seed, prompt, generation['config'], caller)
    persist(folder / 'result.json', result)
    print(json.dumps({k: result[k] for k in ('sample_id', 'therapy', 'status')}, ensure_ascii=False), flush=True)
    return result


def export_results(results: list[dict], output: Path, target: int) -> dict:
    pairs = [r for r in results if r['status'] == 'selected']
    counts = dict(Counter(r['therapy'] for r in pairs))
    costs, requests = [], Counter()
    for path in output.glob('samples/*/calls/*/request.json'):
        kind = read_object(path)['kind']
        requests[kind] += 1
        response = path.with_name('response.json')
        if kind == 'gpt' and response.exists():
            cost = read_object(response).get('usage', {}).get('cost')
            if cost is not None:
                costs.append(Decimal(str(cost)))
    summary = dict(schema_version='counselor.fixed-model-dpo/v1', label_policy=POLICY,
                   chosen_models=CHOSEN, counts=counts, target_per_school=target,
                   complete=counts == {s: target for s in SCHOOLS}, attempted=len(results),
                   invalid=len(results) - len(pairs), requests=dict(requests),
                   usage_cost_usd=str(sum(costs, Decimal(0))), billing_reconciled=False,
                   judge_scored=False, training_started=False)
    if not summary['complete']:
        persist(output / 'incomplete.json', summary)
        raise RuntimeError('candidate pool exhausted before target; see incomplete.json')
    if not (output / 'summary.json').exists():
        write_rows(output / 'outcomes.jsonl', results)
        write_rows(output / 'pairs.jsonl', pairs)
        write_rows(output / 'dpo.jsonl', [{k: r[k] for k in ('prompt', 'chosen', 'rejected')} for r in pairs])
        for school in SCHOOLS:
            write_rows(output / f'{school}.jsonl', [r for r in pairs if r['therapy'] == school])
        summary['files'] = {p.name: digest(p) for p in output.glob('*.jsonl')}
        write_json(output / 'summary.json', summary)
    else:
        saved = read_object(output / 'summary.json')
        if {k: v for k, v in saved.items() if k != 'files'} != summary:
            raise ValueError('replay summary differs')
        for name, sha in saved['files'].items():
            if digest(reference(output, name)) != sha:
                raise ValueError('export drift')
    return read_object(output / 'summary.json')


def execute(primary: Path, reserve: Path, output: Path, runtime: dict | None, *,
            target: int = 200, workers: int = 4) -> dict:
    if type(target) is not int or not 1 <= target <= 200 or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError('target must be 1..200 and workers 1..4')
    primary, reserve, output = primary.resolve(strict=True), reserve.resolve(strict=True), output.resolve()
    for source in (primary, reserve):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('output overlaps input')
    generation, seeds, prompts = load_generation(primary)
    backup, extras, extra_prompts = load_generation(reserve)
    if generation['config'] != backup['config'] or generation['counts'] != {s: target for s in SCHOOLS}:
        raise ValueError('primary counts or reserve configuration mismatch')
    if any(backup['counts'].get(s, 0) > 300 for s in SCHOOLS):
        raise ValueError('reserve exceeds 300 contexts per school')
    existing = {s['sample_id'] for s in seeds}
    seeds += [s for s in extras if s['sample_id'] not in existing]
    prompts.update(extra_prompts)
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    identity = dict(primary_sha256=digest(primary / 'manifest.json'), reserve_sha256=digest(reserve / 'manifest.json'),
                    implementation_sha256=digest(Path(__file__)), policy=POLICY, chosen=CHOSEN,
                    target=target, max_requests=len(seeds) * 4, runtime=runtime)
    if runtime is None:
        identity['runtime'] = read_object(output / 'identity.json')['runtime']
    if not (output / 'identity.json').exists() and any(output.iterdir()):
        raise ValueError('nonempty output without identity')
    persist(output / 'identity.json', identity)
    results = []
    # Batch size never exceeds remaining quota: no extra valid pair is silently discarded.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for school in SCHOOLS:
            queue = [s for s in seeds if s['therapy'] == school]
            count, offset = 0, 0
            while count < target and offset < len(queue):
                batch = queue[offset:offset + min(workers, target - count)]
                futures = [pool.submit(generate_one, s, prompts[s['sample_id']], generation, output, runtime)
                           for s in batch]
                completed = [future.result() for future in futures]
                results.extend(completed)
                count += sum(r['status'] == 'selected' for r in completed)
                offset += len(batch)
    return export_results(results, output, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('primary', 'reserve', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--allow-model-calls', action='store_true')
    args = parser.parse_args()
    if bool(args.runtime) != args.allow_model_calls:
        parser.error('runtime and explicit model-call opt-in required together')
    result = execute(args.primary, args.reserve, args.output,
                     read_object(args.runtime) if args.runtime else None)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
