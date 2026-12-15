"""Explicit, bounded online execution of a frozen 50-context pilot and exact receipt replay."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
from typing import Callable

from .files import digest, read_object, reference, rows, write_json, write_rows
from .preference_data import fingerprint
from .preference_pairs import completion, generate_request
from .preference_plan import implementation_identity, load_tokenizer, render
from .preference_rejudge import review_entry
from .preference_review import review_context, verify_prompt_freeze
from .preference_run import OnlineCalls
from .preference_schools import SCHOOLS, verify_extra_freeze
from .preference_suite import load_scoring
from .preference_tiers import POLICY, policy_identity


def live_identity() -> dict:
    names = ('preference_suite_live.py', 'preference_suite.py', 'preference_schools.py')
    return dict(generation=implementation_identity(), admission=policy_identity(),
                orchestration={n: digest(Path(__file__).with_name(n)) for n in names})


def load_pilot(pilot: Path) -> tuple[dict, list[dict], dict]:
    manifest = read_object(pilot / 'manifest.json')
    expected = {t: 10 for t in SCHOOLS}
    if manifest['schema_version'] != 'counselor.five-school-pilot/v1' or manifest['counts'] != expected:
        raise ValueError('only five schools with exactly ten contexts each are authorized')
    if manifest['prompt_freezes'] != [verify_prompt_freeze(), verify_extra_freeze()]:
        raise ValueError('prompt freeze drift')
    if manifest['admission_identity'] != policy_identity() or manifest['scoring'] != load_scoring(
            Path(__file__).parents[1] / 'recipes/five_school_scoring_v1.json'):
        raise ValueError('scoring or admission drift')
    for name, sha in manifest['files'].items():
        if digest(reference(pilot, name)) != sha:
            raise ValueError('pilot artifact drift')
    generation = read_object(pilot / 'generation/manifest.json')
    if generation['implementation'] != implementation_identity():
        raise ValueError('generation implementation changed; prepare a fresh plan with identical inputs')
    seeds = [r for _, r in rows(pilot / 'generation/seeds.jsonl')]
    prompts = {r['sample_id']: r for _, r in rows(pilot / 'generation/prompts.jsonl')}
    if (Counter(s['therapy'] for s in seeds) != expected or len(seeds) != len(prompts)
            or {s['sample_id'] for s in seeds} != set(prompts)):
        raise ValueError('seed coverage mismatch')
    inventory = read_object(pilot / 'generation/isolation.json')
    isolation = inventory['isolation']
    if (len(isolation['protected_cases']) != 34 or isolation['case_overlap'] or isolation['prompt_overlap']):
        raise ValueError('34-case isolation failed')
    tokenizer = load_tokenizer(generation['config'])
    for seed in seeds:
        if seed['case_key'] in isolation['protected_cases'] or render(seed, tokenizer, generation['config']) != prompts[seed['sample_id']]:
            raise ValueError('prompt identity/isolation failed')
        if any('<think>' in m['content'] or '</think>' in m['content'] for m in seed['messages'][1:]):
            raise ValueError('historical reasoning present')
    return generation, seeds, prompts


def persist(path: Path, value: dict) -> None:
    if path.exists():
        if read_object(path) != value:
            raise ValueError('existing result differs from exact replay')
    else:
        write_json(path, value)


class ReceiptCalls:
    """Reuse exact received responses; an unknown attempt blocks resending."""

    def __init__(self, output: Path, transport: Callable | None, budget: int = 7):
        self.output, self.transport, self.budget = output, transport, budget
        self.seen: set[str] = set()

    def __call__(self, request: dict) -> dict:
        key = fingerprint(request)
        folder = self.output / 'calls' / key
        if key not in self.seen and len(self.seen) >= self.budget:
            raise ValueError('per-context request budget exceeded')
        self.seen.add(key)
        if folder.exists():
            if read_object(folder / 'request.json') != request or not (folder / 'received.json').exists():
                raise RuntimeError('unknown previous attempt; reconcile without resending')
            response = read_object(folder / 'response.json')
            if read_object(folder / 'received.json')['sha256'] != fingerprint(response):
                raise ValueError('receipt response drift')
            return response
        if self.transport is None:
            raise RuntimeError('missing receipt in offline replay')
        if len(list((self.output / 'calls').glob('*'))) >= self.budget:
            raise ValueError('persisted request budget exceeded')
        return self.transport(request)


def process_seed(seed: dict, prompt: dict, config: dict, caller: Callable) -> tuple[dict, dict]:
    sid = seed['sample_id']
    candidates = {}
    for kind in ('s299', 'gpt'):
        request = dict(generate_request(seed, prompt, config, kind), sample_id=sid)
        response = caller(request)
        try:
            candidates[kind] = completion(response, kind, prompt['assistant_prefill'])
        except ValueError as exc:
            candidates[kind] = dict(invalid=str(exc), response_sha256=fingerprint(response))
    entry = dict(seed=seed, context=review_context(seed), candidates=candidates, previous={})
    version = load_scoring(Path(__file__).parents[1] / 'recipes/five_school_scoring_v1.json')['schools'][seed['therapy']]['rubric_version']

    def judge(sample_id: str, stage: str, packet: tuple[list[dict], dict]) -> dict:
        body = dict(model=config['judge_model'], messages=packet[0], response_format=packet[1],
                    temperature=0, max_tokens=4096, n=1, stream=False)
        return caller(dict(kind='judge', sample_id=sample_id, stage=stage, rubric_version=version, body=body))

    return entry, review_entry(entry, judge, admission_policy=POLICY)


def summarize(results: list[dict], output: Path) -> dict:
    by_school = {}
    for school in SCHOOLS:
        group = [r for r in results if r['therapy'] == school]
        tiers = {t: sum(r.get('tier') == t for r in group) for t in ('A', 'B')}
        by_school[school] = dict(contexts=len(group), tiers=tiers,
            statuses=dict(Counter(r['status'] for r in group)),
            chosen=dict(Counter(r['chosen_model'] for r in group if r['status'] == 'selected')),
            retention=sum(tiers.values()) / len(group))
    requests, costs = Counter(), []
    for path in output.glob('samples/*/calls/*/request.json'):
        request = read_object(path)
        requests[request['kind']] += 1
        response_path = path.with_name('response.json')
        if request['kind'] != 's299' and response_path.exists():
            cost = read_object(response_path).get('usage', {}).get('cost')
            if cost is not None:
                costs.append(Decimal(str(cost)))
    return dict(contexts=len(results), by_school=by_school, requests=dict(requests),
        usage_cost_usd=str(sum(costs, Decimal(0))), usage_cost_receipts=len(costs),
        billing_reconciled=False, training_started=False)


def execute(pilot: Path, output: Path, runtime: dict | None, *, allow_model_calls: bool = False,
            workers: int = 4) -> dict:
    if not 1 <= workers <= 4:
        raise ValueError('workers must be 1..4')
    if (runtime is not None) != allow_model_calls:
        raise ValueError('explicit online opt-in and runtime required together')
    pilot, output = pilot.resolve(strict=True), output.resolve()
    if output == pilot or pilot in output.parents or output in pilot.parents:
        raise ValueError('output must not overlap frozen pilot')
    generation, seeds, prompts = load_pilot(pilot)
    identity = dict(pilot=str(pilot), pilot_sha256=digest(pilot / 'manifest.json'),
                    implementation=live_identity(), runtime=runtime, max_contexts=50, max_requests=350)
    if not allow_model_calls:
        saved = read_object(output / 'identity.json')
        identity['runtime'] = saved['runtime']
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not (output / 'identity.json').exists() and any(output.iterdir()):
        raise ValueError('nonempty output lacks run identity')
    persist(output / 'identity.json', identity)

    def one(seed: dict) -> dict:
        folder = output / 'samples' / seed['sample_id']
        transport = None
        online = None
        if allow_model_calls:
            def send(request: dict) -> dict:
                nonlocal online
                if online is None:
                    # Each connection records a fresh server identity; existing receipts remain immutable.
                    connection = folder / 'connections' / str(len(list((folder / 'connections').glob('*'))))
                    connection.mkdir(parents=True, mode=0o700, exist_ok=False)
                    online = OnlineCalls(dict(generation, max_requests=7), runtime, connection,
                                         allow_model_calls=True, rubric_schools=SCHOOLS)
                    online.output = folder
                return online(request)
            transport = send
        caller = ReceiptCalls(folder, transport)
        entry, result = process_seed(seed, prompts[seed['sample_id']], generation['config'], caller)
        persist(folder / 'entry.json', entry)
        persist(folder / 'result.json', result)
        print(json.dumps({k: result.get(k) for k in ('case_key', 'therapy', 'status', 'tier', 'chosen_model', 'reason')}, ensure_ascii=False), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, seeds))
    # Results are emitted only after every context finishes. Per-context files support exact resume.
    for name, values in (('outcomes.jsonl', results), ('pairs_A.jsonl', [r for r in results if r.get('tier') == 'A']),
                         ('candidates_B.jsonl', [r for r in results if r.get('tier') == 'B'])):
        path = output / name
        if path.exists():
            if [r for _, r in rows(path)] != values:
                raise ValueError('aggregate differs from exact replay')
        else:
            write_rows(path, values)
    summary = summarize(results, output)
    persist(output / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--allow-model-calls', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    runtime = read_object(args.runtime) if args.runtime else None
    result = execute(args.pilot, args.output, runtime, allow_model_calls=args.allow_model_calls, workers=args.workers)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
