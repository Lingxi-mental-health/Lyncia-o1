"""Isolated native online boundary; prepare mode retains the offline network ban."""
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
    if before['sha256'] != request['native_identity']['sha256']:
        raise ValueError('native source differs from frozen audit identity')
    if request['mode'] == 'prepare':
        sys.addaudithook(deny_services)
    elif request['mode'] != 'execute':
        raise ValueError('unknown online operation')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from scoring import online_runner
    if request['mode'] == 'prepare':
        result = online_runner.prepare(request)
    else:
        result = online_runner.execute(request['plan'], Path(request['output']), Path(request['env_file']))
    if identity(root) != before:
        raise ValueError('native source changed during online operation; inspect restricted receipts')
    with args.response.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
