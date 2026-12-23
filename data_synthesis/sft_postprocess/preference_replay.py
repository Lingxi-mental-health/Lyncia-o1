"""Network-denied diagnostic replay of v0.2 receipts; never changes scores or labels."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

from .files import digest, read_object, rows, write_json, write_rows
from .native_probe import deny_services
from .preference_data import fingerprint
from .preference_evidence import locate_quote, locate_reference
from .preference_pairs import judge_answer
from .preference_review import verify_prompt_freeze


def read_archive(root: Path) -> tuple[dict, dict, list[dict], dict]:
    plan = read_object(root / 'plan-final/manifest.json')
    if digest(root / 'plan-final/entries.jsonl') != plan['entries_sha256']:
        raise ValueError('archived entries changed')
    audit = read_object(root / 'audit.json')
    for name, sha in audit['source_hashes'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(root / name) != sha:
            raise ValueError('archive audit hash mismatch')
    entries = {e['seed']['sample_id']: e for _, e in rows(root / 'plan-final/entries.jsonl')}
    results = [r for _, r in rows(root / 'execution-final/outcomes.jsonl')]
    if len(results) != len(entries) or {r['sample_id'] for r in results} != set(entries):
        raise ValueError('archive coverage mismatch')
    receipts = {}
    for phase in ('execution-v2', 'execution-final'):
        for folder in sorted((root / phase / 'calls').iterdir()):
            request = read_object(folder / 'request.json')
            response = read_object(folder / 'response.json')
            if folder.name != fingerprint(request) or request['kind'] != 'judge':
                raise ValueError('invalid archived request')
            if read_object(folder / 'received.json')['sha256'] != fingerprint(response):
                raise ValueError('invalid archived receipt')
            key = request['sample_id'], request['stage']
            if key in receipts:
                raise ValueError('duplicate archived stage')
            receipts[key] = dict(request=request, answer=judge_answer(response))
    return plan, entries, results, receipts


def verify_result(result: dict, entry: dict, receipts: dict) -> None:
    sid = result['sample_id']
    if any('invalid' in c for c in entry['candidates'].values()):
        if result['status'] != 'invalid':
            raise ValueError('original invalid candidate unexpectedly selected')
        return
    app = receipts[sid, 'applicability']
    if app['answer'] != result['applicability']:
        raise ValueError('applicability/result mismatch')
    if json.loads(app['request']['body']['messages'][1]['content'])['sources'] != entry['context']['sources']:
        raise ValueError('applicability context mismatch')
    for kind, score in result['scores'].items():
        receipt = receipts[sid, 'score_' + kind]
        payload = json.loads(receipt['request']['body']['messages'][1]['content'])
        if score != receipt['answer'] or payload['current_reply'] != entry['candidates'][kind]['spoken']:
            raise ValueError('score/candidate mismatch')
    for index, (comparison, order) in enumerate(zip(result['comparisons'], result['orders'])):
        receipt = receipts[sid, f'compare_{index}']
        payload = json.loads(receipt['request']['body']['messages'][1]['content'])
        expected = {label: entry['candidates'][kind]['spoken'] for label, kind in zip(('A', 'B'), order)}
        if comparison != receipt['answer'] or payload['candidates'] != expected or payload['context'] != entry['context']:
            raise ValueError('comparison/candidate/context mismatch')
    if result['status'] == 'selected':
        if result['prompt'] != entry['seed']['messages']:
            raise ValueError('selected prompt changed')
        for role in ('chosen', 'rejected'):
            if result[role] != entry['candidates'][result[role + '_model']]['raw']:
                raise ValueError('selected candidate changed')


def quote_checks(result: dict, entry: dict) -> list[dict]:
    checks = []
    for index, (comparison, order) in enumerate(zip(result.get('comparisons', []), result.get('orders', []))):
        for number, difference in enumerate(comparison['differences']):
            base = dict(case_key=result['case_key'], stage=f'compare_{index}', difference=number,
                        criterion=difference['criterion'])
            for label, kind in zip(('a', 'b'), order):
                match = locate_quote(difference[label + '_quote'], entry['candidates'][kind]['spoken'])
                checks.append(dict(base, field=label + '_quote', **match))
            for ref in difference['context_evidence']:
                checks.append(dict(base, field='context_evidence', **locate_reference(ref, entry['context'])))
    return checks


def semantic_checks(result: dict, entry: dict) -> list[dict]:
    """Surface review signals, not machine assertions of clinical truth or new labels."""
    checks = []
    conditional = {'P4', 'P5'} if result['therapy'] == 'pmt' else {'D5', 'D6', 'D7'}
    latest = entry['context']['sources'][-1]['id']
    for item in result.get('applicability', {}).get('items', []):
        if item['id'] in conditional and item['applicable'] and not any(r['source_id'] == latest for r in item['evidence']):
            checks.append(dict(type='conditional_without_latest_turn_citation', criterion=item['id'],
                evidence=item['evidence'], note='review signal only: preceding active context may still justify applicability'))
    for kind, score in result.get('scores', {}).items():
        for item in score['items']:
            if not item['evidence_pos'] and not item['evidence_neg']:
                checks.append(dict(type='empty_score_evidence', candidate=kind, criterion=item['id'],
                                   score=item['score'], reason=item['reason']))
            if item['id'] in conditional and re.search('该项不适用|尚未涉及|未涉及明显|未发现明显', item['reason']):
                checks.append(dict(type='possible_applicability_score_conflict', candidate=kind,
                                   criterion=item['id'], reason=item['reason']))
    for index, comparison in enumerate(result.get('comparisons', [])):
        if re.search(r'更完整|未能完成|更为完整|more comprehensively|overly brief|缺乏具体的指导性', comparison['reason'], re.I):
            checks.append(dict(type='possible_task_coverage_preference', stage=f'compare_{index}',
                               reason=comparison['reason'], note='textual flag, not proof of causal length bias'))
    return checks


def snapshot(roots: list[Path]) -> dict:
    return {str(p): digest(p) for root in roots for p in sorted(root.rglob('*')) if p.is_file()}


def replay(source: Path, output: Path) -> dict:
    source, output = source.resolve(strict=True), output.resolve()
    plan, entries, results, receipts = read_archive(source)
    original = Path(plan['source_run']).resolve(strict=True)
    if any(output == root or root in output.parents or output in root.parents for root in (source, original)):
        raise ValueError('diagnostic output must be separate from both original runs')
    before = snapshot([source, original])
    freeze = verify_prompt_freeze()
    all_quotes, reports = [], []
    for result in results:
        entry = entries[result['sample_id']]
        verify_result(result, entry, receipts)
        quotes = quote_checks(result, entry)
        all_quotes.extend(quotes)
        reports.append(dict(case_key=result['case_key'], sample_id=result['sample_id'],
            original_decision={k: result[k] for k in ('status', 'chosen_model', 'rejected_model', 'means') if k in result},
            original_record_sha256=fingerprint(result), quote_checks=quotes,
            semantic_review_signals=semantic_checks(result, entry),
            semantic_status='not_reassessed', new_decision=None))
    summary = dict(mode='offline_receipt_diagnostics', source_rubric=plan['rubric_version'],
        frozen_future_rubric=freeze['version'], frozen_prompt_tested_online=False, prompt_freeze=freeze,
        contexts=len(entries), archived_receipts=len(receipts), model_calls=0, training_started=False,
        new_api_cost_usd='0', labels_recomputed=False, quote_counts=dict(Counter(q['status'] for q in all_quotes)),
        nonexact_fields=[{k: q[k] for k in ('case_key', 'stage', 'difference', 'field', 'status', 'format_recoverable', 'review_flags')}
                         for q in all_quotes if q['status'] != 'exact'],
        semantic_signal_counts=dict(Counter(s['type'] for r in reports for s in r['semantic_review_signals'])),
        source_files_unchanged=all(digest(Path(p)) == sha for p, sha in before.items()),
        protected_source_files=len(before))
    if not summary['source_files_unchanged']:
        raise ValueError('source archive changed during diagnostics')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_json(output / 'source-hashes.json', before)
    write_json(output / 'summary.json', summary)
    write_rows(output / 'diagnostics.jsonl', reports)
    write_rows(output / 'recoverable-quotes.jsonl', [q for q in all_quotes
               if q['status'] != 'exact' and q['format_recoverable']])
    write_rows(output / 'citation-issues.jsonl', [q for q in all_quotes if not q['format_recoverable']])
    write_rows(output / 'semantic-review.jsonl', [dict(case_key=r['case_key'],
               signals=r['semantic_review_signals'], semantic_status=r['semantic_status']) for r in reports
               if r['semantic_review_signals']])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(deny_services)
    result = replay(args.source_run, args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in ('nonexact_fields', 'prompt_freeze')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
