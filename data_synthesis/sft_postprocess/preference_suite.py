"""Offline preparation and receipt replay for five schools. No execute subcommand."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from .files import digest, read_object, rows, write_json, write_rows
from .native_probe import deny_services
from .preference_data import prepare_seeds
from .preference_plan import prepare_plan
from .preference_review import applicability_packet, review_context, verify_prompt_freeze, VERSION
from .preference_rubric import criteria
from .preference_schools import SCHOOLS, EXTRA_SCHOOLS, score_bounds, verify_extra_freeze, VERSION as EXTRA_VERSION
from .preference_tiers import POLICY, policy_identity

SCORING = Path(__file__).parents[1] / 'recipes/five_school_scoring_v1.json'


def expected_scoring() -> dict:
    legacy, extra = verify_prompt_freeze(), verify_extra_freeze()
    return dict(schema_version='counselor.five-school-scoring/v1', admission_policy=POLICY,
        judge_model='google/gemini-3-flash-preview', schools={t: dict(
            rubric_version=EXTRA_VERSION if t in EXTRA_SCHOOLS else VERSION, scale=list(score_bounds(t)),
            criteria=[c['id'] for c in criteria(t)],
            prompt_sha256=(extra if t in EXTRA_SCHOOLS else legacy)['prompt_sha256']) for t in SCHOOLS})


def load_scoring(path: Path) -> dict:
    actual = read_object(path)
    if actual != expected_scoring():
        raise ValueError('scoring configuration differs from frozen school contracts')
    return actual


def prepare(sampling: dict, generation: dict, output: Path, scoring_path: Path = SCORING) -> dict:
    scoring = load_scoring(scoring_path)
    if set(sampling['counts']) != set(SCHOOLS):
        raise ValueError('five-school suite requires all five schools')
    output = output.resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    inventory = prepare_seeds(sampling, output / 'seeds')
    # Reuse the exact tokenizer/template renderer and budget checks. This plan is offline only.
    plan = prepare_plan(output / 'seeds', generation, output / 'generation', five_school_review=True)
    seeds = [r for _, r in rows(output / 'seeds/seeds.jsonl')]
    requests = []
    for seed in seeds:
        context = review_context(seed)
        packet = applicability_packet(context)
        requests.append(dict(sample_id=seed['sample_id'], therapy=seed['therapy'], stage='applicability',
                             messages=packet[0], response_format=packet[1]))
    write_rows(output / 'applicability_requests.jsonl', requests)
    artifacts = [p for p in output.rglob('*') if p.is_file()]
    summary = dict(schema_version='counselor.five-school-pilot/v1', counts=inventory['counts'],
        selected_cases=inventory['selected_cases'], protected_eval_cases=len(inventory['isolation']['protected_cases']),
        case_overlap=inventory['isolation']['case_overlap'], prompt_overlap=inventory['isolation']['prompt_overlap'],
        max_prompt_tokens=plan['max_prompt_tokens'], max_generation_requests=len(seeds) * 2,
        max_judge_requests=len(seeds) * 5, max_requests=len(seeds) * 7,
        model_calls=0, training_started=False, candidate_generations=0, admission_policy=POLICY,
        admission_identity=policy_identity(),
        prompt_freezes=[verify_prompt_freeze(), verify_extra_freeze()], scoring=scoring,
        source_identity=inventory['sources'], files={str(p.relative_to(output)): digest(p) for p in artifacts},
        online_execution_supported=False,
        contexts=dict(Counter(r['therapy'] for r in requests)))
    write_json(output / 'manifest.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--sampling', type=Path, required=True)
    prepare_parser.add_argument('--generation', type=Path, required=True)
    prepare_parser.add_argument('--scoring', type=Path, default=SCORING)
    prepare_parser.add_argument('--output', type=Path, required=True)
    replay_parser = sub.add_parser('replay')
    replay_parser.add_argument('--source-run', type=Path, required=True)
    replay_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(deny_services)
    if args.mode == 'prepare':
        result = prepare(read_object(args.sampling), read_object(args.generation), args.output, args.scoring)
    else:
        from .preference_suite_replay import replay
        result = replay(args.source_run, args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in ('files', 'scoring', 'source_identity', 'changes',
                                                             'prompt_freezes', 'prompt_freeze')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
