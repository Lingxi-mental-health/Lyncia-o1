"""Isolated complete-session boundary; preparation/replay cannot open sockets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from native_probe import deny_services, identity
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--response', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    root = Path(request['native_root']).resolve(strict=True)
    before = identity(root)
    if before != request['native_identity']:
        raise ValueError('native source changed after freeze')
    if request['mode'] in ('prepare', 'replay'):
        sys.addaudithook(deny_services)
    elif request['mode'] != 'execute':
        raise ValueError('unknown full-session operation')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from scoring.offline_profiles import load_profile
    from scoring import full_runner
    profile = load_profile(request['scoring'])
    if request['mode'] == 'prepare':
        result = full_runner.prepare(request, profile)
    elif request['mode'] == 'replay':
        result = profile.full().advance(request['packet'], profile.stages, request['answers'])
    else:
        result = full_runner.execute(request['plan'], profile, Path(request['output']),
                                     Path(request['env_file']))
    if identity(root) != before:
        raise ValueError('native source changed during evaluation; inspect receipts')
    with args.response.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
