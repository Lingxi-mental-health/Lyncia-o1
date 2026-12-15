"""Prepare and execute one explicitly selected complete C4/C5 session."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from .files import digest, read_object, write_json
from .session_input import load_session
from .native_probe import identity


def invoke(request: dict, folder: Path, python: str, timeout: int) -> dict:
    source = folder / (request['mode'] + '-request.json')
    response = folder / (request['mode'] + '-response.json')
    write_json(source, request)
    command = [python, '-I', str(Path(__file__).with_name('full_native.py')),
               '--request', str(source), '--response', str(response)]
    result = subprocess.run(command, cwd=request['native_root'], timeout=timeout,
                            capture_output=True, check=False)
    if result.returncode:
        (folder / (request['mode'] + '-stderr.txt')).write_bytes(result.stderr)
        raise RuntimeError('full evaluation stopped; inspect restricted evidence; do not retry calls')
    return read_object(response)


def prepare(config: dict, output: Path) -> dict:
    required = {'native_root', 'native_python', 'scoring', 'session_key',
                'max_turns', 'limits', 'expected_model'}
    optional = {'input_file', 'rows_file', 'state_file', 'raw_file', 'source_turn_budget', 'recovery_run',
                'reviewed_extra_correction', 'reviewed_budget_extension'}
    if not required <= set(config) or set(config) - required - optional:
        raise ValueError('full smoke configuration fields differ from contract')
    for key in ('native_root', 'native_python', 'expected_model', 'session_key'):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError('missing runtime/model/session selection')
    if ('input_file' in config) == ('rows_file' in config):
        raise ValueError('specify exactly one input_file or legacy rows_file')
    root = Path(config['native_root']).resolve(strict=True)
    source = Path(config.get('input_file', config.get('rows_file'))).resolve(strict=True)
    packet, sources = load_session(source, config)
    output = output.resolve()
    output.mkdir(mode=0o700, parents=True)
    restricted = output / 'restricted'
    restricted.mkdir(mode=0o700)
    request = dict(mode='prepare', native_root=str(root), native_identity=identity(root),
                   packet=packet, scoring=config['scoring'], limits=config['limits'],
                   expected_model=config['expected_model'])
    if config.get('reviewed_budget_extension') is True:
        request['reviewed_budget_extension'] = True
    if config.get('recovery_run'):
        previous = Path(config['recovery_run']).resolve(strict=True)
        previous_manifest = read_object(previous / 'manifest.json')
        previous_plan = previous / 'restricted/prepare-response.json'
        if digest(previous_plan) != previous_manifest['plan_sha256']:
            raise ValueError('previous frozen plan changed')
        if any(digest(Path(s['path'])) != s['sha256'] for s in previous_manifest['sources']):
            raise ValueError('previous source changed')
        request['recovery'] = dict(plan=read_object(previous_plan),
                                   execution=str(previous / 'restricted/execution'),
                                   reviewed_extra=config.get('reviewed_extra_correction') is True)
    plan = invoke(request, restricted, config['native_python'], 120)
    manifest = dict(native_root=str(root), native_python=config['native_python'],
                    native_identity=request['native_identity'], scoring=config['scoring'],
                    plan_sha256=digest(restricted / 'prepare-response.json'),
                    sources=[dict(path=str(p), sha256=digest(p))
                             for p in sources])
    write_json(output / 'manifest.json', manifest)
    return dict(inspection=plan['inspection'], initial_requests=plan['initial_requests'],
                initial_reserved_tokens=plan['initial_reserved_tokens'], limits=plan['limits'])


def execute(folder: Path, env_file: Path) -> dict:
    folder = folder.resolve(strict=True)
    manifest = read_object(folder / 'manifest.json')
    restricted = folder / 'restricted'
    plan_path = restricted / 'prepare-response.json'
    if digest(plan_path) != manifest['plan_sha256']:
        raise ValueError('frozen plan changed')
    for source in manifest['sources']:
        if digest(Path(source['path'])) != source['sha256']:
            raise ValueError('source changed after preparation')
    plan = read_object(plan_path)
    request = dict(mode='execute', native_root=manifest['native_root'],
                   native_identity=manifest['native_identity'], scoring=manifest['scoring'],
                   plan=plan, output=str(restricted / 'execution'), env_file=str(env_file.resolve(strict=True)))
    result = invoke(request, restricted, manifest['native_python'], 10800)
    # Full audits contain private evidence; only compact totals are printed.
    return {**{k: result[k] for k in ('status', 'requests', 'usage', 'usage_complete', 'replay_equal')},
            'scores': {k: dict(total=v['total'], factors=v['factors']) for k, v in result['scores'].items()}}


def main() -> None:
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    pre = sub.add_parser('prepare')
    pre.add_argument('--config', type=Path, required=True)
    pre.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('execute')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--env-file', type=Path, required=True)
    args = parser.parse_args()
    result = (prepare(read_object(args.config), args.output) if args.mode == 'prepare'
              else execute(args.plan, args.env_file))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
