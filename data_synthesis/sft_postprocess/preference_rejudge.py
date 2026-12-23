"""Judge-only bounded review of archived replies. No server startup or generation path."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys

from .files import digest, read_object, write_json, write_rows
from .native_probe import deny_services
from .preference_data import fingerprint
from .preference_pairs import judge_answer
from .preference_rejudge_data import load, prepare
from .preference_review import (
    VERSION, applicability_packet, comparison_packet, decide, orders_for, score_packet,
    validate_comparison, validate_grounded_app, validate_review_score,
)
from .preference_schools import EXTRA_SCHOOLS, VERSION as EXTRA_VERSION
from .preference_tiers import POLICY, decide_tier


class JudgeOnlyCalls:
    """One native attempt per immutable request; known receipts can be replayed on resume."""

    def __init__(self, manifest: dict, output: Path, native_python: Path, *, allow_model_calls: bool = False):
        if not allow_model_calls:
            raise ValueError('model calls disabled')
        if not os.environ.get('OPENROUTER_API_KEY'):
            raise ValueError('missing OPENROUTER_API_KEY')
        if manifest['judge_model'] != 'google/gemini-3-flash-preview':
            raise ValueError('unexpected judge')
        self.manifest, self.output = manifest, output
        # Preserve the venv executable path: resolving its symlink drops the venv.
        self.native_python = native_python.absolute()
        if not self.native_python.is_file() or not os.access(self.native_python, os.X_OK):
            raise ValueError('native interpreter is not executable')
        output.mkdir(parents=True, mode=0o700, exist_ok=True)
        identity = dict(manifest_sha256=fingerprint(manifest), native_python=str(self.native_python))
        if (output / 'identity.json').exists():
            if read_object(output / 'identity.json') != identity:
                raise ValueError('output belongs to a different run')
        else:
            if any(output.iterdir()):
                raise ValueError('nonempty output has no run identity')
            write_json(output / 'identity.json', identity)

    def __call__(self, sample_id: str, stage: str, packet: tuple[list[dict], dict]) -> dict:
        messages, response_format = packet
        body = dict(model=self.manifest['judge_model'], messages=messages, temperature=0,
                    max_tokens=4096, n=1, stream=False, response_format=response_format)
        request = dict(kind='judge', sample_id=sample_id, stage=stage, rubric_version=VERSION, body=body)
        folder = self.output / 'calls' / fingerprint(request)
        if folder.exists():
            if read_object(folder / 'request.json') != request or not (folder / 'received.json').exists():
                raise RuntimeError('unknown previous attempt; reconcile before any resend')
            response = read_object(folder / 'response.json')
            if read_object(folder / 'received.json')['sha256'] != fingerprint(response):
                raise ValueError('cached response drift')
            return response
        if len(list((self.output / 'calls').glob('*'))) >= self.manifest['max_requests']:
            raise ValueError('request budget exceeded')
        folder.mkdir(parents=True, mode=0o700, exist_ok=False)
        write_json(folder / 'request.json', request)
        write_json(folder / 'started.json', dict(status='started_or_unknown', automatic_retry=False))
        native_request = dict(native_root=self.manifest['native_root'],
            native_client_sha256=self.manifest['native_client_sha256'], key_env='OPENROUTER_API_KEY',
            base_url='https://openrouter.ai/api/v1', body=body)
        write_json(folder / 'native-request.json', native_request)
        command = [str(self.native_python), '-I', str(Path(__file__).with_name('preference_native.py')),
                   '--request', str(folder / 'native-request.json'), '--response', str(folder / 'response.json'),
                   '--allow-model-calls']
        result = subprocess.run(command, cwd=self.manifest['native_root'], timeout=150, capture_output=True, check=False)
        if result.returncode:
            (folder / 'stderr.txt').write_bytes(result.stderr)
            raise RuntimeError('native judge failed/unknown; inspect restricted receipt')
        response = read_object(folder / 'response.json')
        write_json(folder / 'received.json', dict(status='received', sha256=fingerprint(response)))
        return response


def review_entry(entry: dict, caller: JudgeOnlyCalls, *, admission_policy: str = 'strict-v03') -> dict:
    if admission_policy not in ('strict-v03', POLICY):
        raise ValueError('unsupported admission policy')
    tiered = admission_policy == POLICY
    seed, context, candidates = entry['seed'], entry['context'], entry['candidates']
    result = dict(sample_id=seed['sample_id'], case_key=seed['case_key'], therapy=seed['therapy'],
                  rubric_version=EXTRA_VERSION if seed['therapy'] in EXTRA_SCHOOLS else VERSION,
                  previous=entry['previous'], candidate_generations=0)
    if tiered:
        result.update(admission_policy=POLICY, tier=None, validation_warnings=[], training_approved=False)
    if any('invalid' in c for c in candidates.values()):
        return dict(result, status='invalid', reason='original_candidate_protocol_invalid')
    sid = seed['sample_id']
    try:
        grounded = judge_answer(caller(sid, 'applicability', applicability_packet(context)))
        app = validate_grounded_app(grounded, context)
        result['applicability'] = grounded
        if app['uncertain'] or app['crisis']:
            return dict(result, status='excluded', reason='context_uncertain_or_crisis')
        scores, means, errors = {}, {}, []
        result.update(scores=scores, means=means, validation_errors=errors)
        for kind in ('s299', 'gpt'):
            try:
                answer = judge_answer(caller(sid, 'score_' + kind, score_packet(seed, context, candidates[kind]['spoken'], app)))
                scores[kind] = answer
                value = validate_review_score(answer, context, app)
                if value is not None:
                    means[kind] = value
            except ValueError as exc:
                errors.append(dict(stage='score_' + kind, error=str(exc)))
        if any(s.get('applicability_conflicts') for s in scores.values()):
            return dict(result, status='semantic_conflict', reason='applicability_conflict_requires_review',
                        diagnostic_means=means, means={})
        comparisons, orders = [], orders_for(sid)
        result.update(comparisons=comparisons, orders=orders)
        for index, order in enumerate(orders):
            anonymous = {label: candidates[kind]['spoken'] for label, kind in zip(('A', 'B'), order)}
            try:
                answer = judge_answer(caller(sid, f'compare_{index}', comparison_packet(context, anonymous, app)))
                comparisons.append(answer)
                warnings = []
                try:
                    validate_comparison(answer, context, anonymous, app,
                                        minimal_validation=tiered, diagnostics=warnings)
                finally:
                    if tiered:
                        result['validation_warnings'].extend(dict(w, stage=f'compare_{index}') for w in warnings)
            except ValueError as exc:
                errors.append(dict(stage=f'compare_{index}', error=str(exc)))
        if errors:
            return dict(result, status='invalid', reason='judge_evidence_validation_failed')
        decision = decide_tier if tiered else decide
        result.update(decision(means, scores, comparisons, orders))
        if candidates['s299']['spoken'] == candidates['gpt']['spoken']:
            result.update(status='tie', reason='identical_public_reply')
            if tiered:
                result['tier'] = None
                result.pop('chosen_model', None)
                result.pop('rejected_model', None)
        if result['status'] == 'selected':
            result.update(prompt=seed['messages'], chosen=candidates[result['chosen_model']]['raw'],
                rejected=candidates[result['rejected_model']]['raw'],
                response_hashes={k: c['response_sha256'] for k, c in candidates.items()},
                loss_scope='current_assistant_only', history_reasoning='removed')
    except ValueError as exc:
        result.update(status='invalid', reason=str(exc))
    return result


def execute(plan: Path, output: Path, native_python: Path, *, allow_model_calls: bool = False) -> dict:
    manifest, entries = load(plan)
    caller = JudgeOnlyCalls(manifest, output, native_python, allow_model_calls=allow_model_calls)
    results = []
    for entry in entries:
        result = review_entry(entry, caller)
        write_json(output / 'results' / (result['sample_id'] + '.json'), result)
        results.append(result)
        print(json.dumps({k: result[k] for k in ('case_key', 'status', 'previous')}, ensure_ascii=False), flush=True)
    write_rows(output / 'pairs.jsonl', [r for r in results if r['status'] == 'selected'])
    write_rows(output / 'outcomes.jsonl', results)
    costs = []
    for folder in (output / 'calls').glob('*'):
        response = read_object(folder / 'response.json')
        cost = (response.get('usage') or {}).get('cost')
        if cost is not None:
            costs.append(Decimal(str(cost)))
    summary = dict(statuses=dict(Counter(r['status'] for r in results)), contexts=len(entries),
        requests=len(list((output / 'calls').glob('*'))), usage_cost_usd=str(sum(costs, Decimal(0))),
        usage_cost_receipts=len(costs), billing_reconciled=False, candidate_generations=0, training_started=False,
        plan_sha256=digest(plan / 'manifest.json'))
    write_json(output / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--source-run', type=Path, required=True)
    prepare_parser.add_argument('--output', type=Path, required=True)
    run_parser = sub.add_parser('execute')
    run_parser.add_argument('--plan', type=Path, required=True)
    run_parser.add_argument('--output', type=Path, required=True)
    run_parser.add_argument('--native-python', type=Path, required=True)
    run_parser.add_argument('--allow-model-calls', action='store_true')
    args = parser.parse_args()
    if args.mode == 'prepare':
        sys.addaudithook(deny_services)
        m = prepare(args.source_run, args.output)
        result = {k: m[k] for k in ('counts', 'eligible', 'max_requests', 'candidate_generations')}
    else:
        if not args.allow_model_calls:
            parser.error('model calls disabled; --allow-model-calls required')
        result = execute(args.plan, args.output, args.native_python, allow_model_calls=True)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f'review stopped ({type(exc).__name__}); inspect restricted receipts', file=sys.stderr)
        raise SystemExit(1) from None
