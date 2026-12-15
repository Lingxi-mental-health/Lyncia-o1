"""Isolated, network-denied read-only use of native Harness parsers and prompt builders.

Invoked as a script with cwd in the explicitly selected Harness checkout. Only that
native source root and the local workspace adapter package are added to sys.path;
no other member or benchmark source is imported.
This module deliberately has no scoring entrypoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def deny_services(event: str, args: tuple) -> None:
    if event.startswith('socket.') or event in ('subprocess.Popen', 'os.system', 'os.posix_spawn'):
        raise RuntimeError('offline probe forbids network and child processes')


def identity(root: Path) -> dict:
    files = {}
    for folder in ('harness_rl', 'rubrics'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py', '.json', '.txt'):
                files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    adapter = Path(__file__).resolve().parent
    for path in sorted(adapter.rglob('*.py')):
        if '__pycache__' not in path.parts and 'scoring_tests' not in path.parts:
            files['workspace/' + str(path.relative_to(adapter))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'root': str(root), 'files': files,
            'sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--response', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    root = Path(request['native_root']).resolve()
    if not (root / 'harness_rl/reward/r18.py').is_file():
        raise ValueError('selected native checkout has no native R18 scorer')
    sys.dont_write_bytecode = True
    sys.addaudithook(deny_services)
    sys.path.insert(0, str(root))
    before = identity(root)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from scoring.offline_profiles import load_profile
    profile = load_profile(request.get('scoring', {}))
    result = {'native_identity': before, 'judge_calls': 0, 'scoring_identity': profile.describe(),
              'targets': [profile.inspect_target(item) for item in request['targets']],
              'sessions': [profile.inspect_session(item) for item in request['sessions']]}
    if identity(root) != before:
        raise ValueError('native source changed during offline probe')
    with args.response.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
