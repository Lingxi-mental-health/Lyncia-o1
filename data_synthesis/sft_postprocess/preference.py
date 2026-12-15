"""Prepare S4 preference pilots offline; online execution always requires a separate explicit flag."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import subprocess

from runner.ports.native_http import HttpError

from .files import read_object
from .native_probe import deny_services


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'plan', 'replay', 'execute'):
        part = sub.add_parser(mode)
        part.add_argument('--output', type=Path, required=True)
        if mode in ('prepare', 'plan'):
            part.add_argument('--config', type=Path, required=True)
        if mode == 'plan':
            part.add_argument('--seeds', type=Path, required=True)
        if mode in ('replay', 'execute'):
            part.add_argument('--plan', type=Path, required=True)
        if mode == 'replay':
            part.add_argument('--answers', type=Path, required=True)
        if mode == 'execute':
            part.add_argument('--runtime', type=Path, required=True)
            part.add_argument('--allow-model-calls', action='store_true')
    args = parser.parse_args()
    if args.mode != 'execute':
        sys.addaudithook(deny_services)
    elif not args.allow_model_calls:
        parser.error('model calls disabled; --allow-model-calls is required')
    if args.mode == 'prepare':
        from .preference_data import prepare_seeds
        result = prepare_seeds(read_object(args.config), args.output)
        result = {k: result[k] for k in ('counts', 'selected_cases', 'model_calls', 'training_started')}
    elif args.mode == 'plan':
        from .preference_plan import prepare_plan
        result = prepare_plan(args.seeds, read_object(args.config), args.output)
        result = {k: result[k] for k in ('counts', 'max_prompt_tokens', 'max_requests', 'model_calls')}
    else:
        from .preference_run import run
        result = run(args.plan, args.output, answers=read_object(args.answers)) if args.mode == 'replay' else run(
            args.plan, args.output, runtime=read_object(args.runtime), allow_model_calls=args.allow_model_calls)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except (HttpError, RuntimeError, subprocess.TimeoutExpired) as exc:
        # Provider payloads and subprocess traces may contain restricted material.
        print(f'operation stopped ({type(exc).__name__}); inspect restricted run receipts', file=sys.stderr)
        raise SystemExit(1) from None
