"""Prepare a pinned small online plan, then explicitly execute it exactly once.

This CLI is separate from synthesis/replay and its network-denied native probe.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from .files import digest, read_object, rows, write_json
from .native_probe import identity


def _invoke(request: dict, folder: Path, python: str, timeout: int) -> dict:
    request_path = folder / (request['mode'] + '-request.json')
    response_path = folder / (request['mode'] + '-response.json')
    write_json(request_path, request)
    # -I excludes this repository and ambient PYTHONPATH from the native process.
    command = [python, '-I', str(Path(__file__).with_name('online_native.py')),
               '--request', str(request_path), '--response', str(response_path)]
    result = subprocess.run(command, cwd=request['native_root'], capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        (folder / (request['mode'] + '-stderr.txt')).write_bytes(result.stderr)
        raise RuntimeError('native online operation failed; inspect restricted stderr/receipts, do not auto-retry')
    return read_object(response_path)


def _dataset_jobs(selection: dict, manifest: dict) -> list[dict]:
    audit = Path(selection['audit']).resolve(strict=True)
    targets = {r['sample_id']: r for _, r in rows(audit / 'restricted/targets.jsonl')}
    sessions = {r['session_key']: r for _, r in rows(audit / 'restricted/sessions.jsonl')}
    jobs = []
    for sample_id in selection.get('targets', []):
        if sample_id not in targets:
            raise ValueError('unknown target sample ID')
        for dimension in ('readability', 'skill_consistency'):
            eligibility = 'target_readability' if dimension == 'readability' else 'target_skill'
            if not targets[sample_id]['eligibility'][eligibility]:
                raise ValueError('selected target is not eligible for requested dimension')
            jobs.append(dict(job_id=f"{manifest['dataset_id']}:{sample_id}:{dimension}",
                             dataset_id=manifest['dataset_id'], dimension=dimension, record=targets[sample_id]))
    for session in selection.get('sessions', []):
        if set(session) != {'session_key', 'stage', 'rubric_ids'} or session['session_key'] not in sessions:
            raise ValueError('unknown session or session selection fields')
        jobs.append(dict(job_id=f"{manifest['dataset_id']}:{session['session_key']}:{session['stage']}",
                         dataset_id=manifest['dataset_id'], dimension='session_rubrics',
                         record=sessions[session['session_key']], stage=session['stage'],
                         rubric_ids=session['rubric_ids']))
    return jobs


def prepare(config: dict, output: Path) -> dict:
    required = {'native_root', 'native_python', 'datasets', 'limits', 'expected_model'}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError('missing or unknown online plan configuration')
    for key in ('native_root', 'native_python', 'expected_model'):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError('invalid online runtime/model field')
    if not isinstance(config['datasets'], list) or not config['datasets']:
        raise ValueError('explicit dataset selections required')
    native_root = Path(config['native_root']).resolve(strict=True)
    native_identity = identity(native_root)
    jobs, sources, scoring, scoring_identity = [], [], None, None
    for selection in config['datasets']:
        if not isinstance(selection, dict) or set(selection) - {'audit', 'targets', 'sessions'}:
            raise ValueError('invalid dataset selection')
        audit = Path(selection['audit']).resolve(strict=True)
        manifest = read_object(audit / 'manifest.json')
        if manifest['native_identity']['sha256'] != native_identity['sha256']:
            raise ValueError('refresh static inventory for the current native source before scoring')
        if scoring_identity is not None and scoring_identity != manifest['scoring_identity']:
            raise ValueError('datasets use incompatible scoring profiles')
        scoring, scoring_identity = manifest['scoring_request'], manifest['scoring_identity']
        jobs.extend(_dataset_jobs(selection, manifest))
        for name in ('manifest.json', 'restricted/targets.jsonl', 'restricted/sessions.jsonl'):
            path = audit / name
            sources.append({'path': str(path), 'sha256': digest(path)})
    output = output.resolve()
    output.mkdir(parents=True, mode=0o700)
    restricted = output / 'restricted'
    restricted.mkdir(mode=0o700)
    request = dict(mode='prepare', native_root=str(native_root), native_identity=native_identity,
                   scoring=scoring, scoring_identity=scoring_identity, jobs=jobs, sources=sources,
                   limits=config['limits'], expected_model=config['expected_model'])
    plan = _invoke(request, restricted, config['native_python'], 120)
    write_json(output / 'manifest.json', dict(schema_version='counselor.sft-online-run/v1',
               plan_sha256=digest(restricted / 'prepare-response.json'),
               native_root=str(native_root), native_python=config['native_python'],
               native_identity=native_identity, requests=len(plan['jobs']),
               reserved_tokens=plan['reserved_tokens'], scoring_identity=scoring_identity))
    return plan


def execute(folder: Path, env_file: Path) -> dict:
    folder = folder.resolve(strict=True)
    manifest = read_object(folder / 'manifest.json')
    restricted = folder / 'restricted'
    path = restricted / 'prepare-response.json'
    if digest(path) != manifest['plan_sha256']:
        raise ValueError('frozen plan changed')
    plan = read_object(path)
    for source in plan['sources']:
        if digest(Path(source['path'])) != source['sha256']:
            raise ValueError('input audit changed after plan preparation')
    request = dict(mode='execute', plan=plan, native_root=manifest['native_root'],
                   native_identity=manifest['native_identity'], env_file=str(env_file.resolve(strict=True)),
                   output=str(restricted / 'execution'))
    timeout = plan['limits']['max_requests'] * (plan['limits']['timeout_s'] + 60) + 60
    return _invoke(request, restricted, manifest['native_python'], timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--config', required=True, type=Path)
    prep.add_argument('--output', required=True, type=Path)
    run = sub.add_parser('execute')
    run.add_argument('--plan', required=True, type=Path)
    run.add_argument('--env-file', required=True, type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        result = prepare(read_object(args.config), args.output)
        print(f"Prepared {len(result['jobs'])} requests; no judge calls")
    else:
        result = execute(args.plan, args.env_file)
        print(f"{result['status']}: {result['requests']} requests; usage={result['usage']}")


if __name__ == '__main__':
    main()
