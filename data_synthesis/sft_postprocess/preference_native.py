"""Isolated reuse of PsychAgent's judge client; exactly one explicit API attempt.

This file is a transport bridge, not an upstream benchmark scorer. Parent process
does not put PsychAgent or any other native repository on its sys.path.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys


async def invoke(request: dict) -> dict:
    root = Path(request['native_root']).resolve(strict=True)
    client_file = root / 'src/eval/core/chat_client.py'
    if hashlib.sha256(client_file.read_bytes()).hexdigest() != request['native_client_sha256']:
        raise ValueError('native client differs from frozen plan')
    if os.environ.get('CHAT_MODEL_NAME'):
        raise ValueError('CHAT_MODEL_NAME override forbidden in frozen preference run')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from src.eval.core.chat_client import GPT5ChatClient
    key = os.environ.get(request['key_env'])
    if not key:
        raise ValueError('missing API key environment variable')
    body = dict(request['body'])
    model = body.pop('model')
    messages = body.pop('messages')
    async with GPT5ChatClient(api_key=key, base_url=request['base_url'], model=model,
                              max_concurrency=1, rps=1, default_timeout=120) as client:
        response = await client.chat_completion(messages, max_retries=1, timeout=120, **body)
        return response.model_dump(mode='json')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--response', type=Path, required=True)
    parser.add_argument('--allow-model-calls', action='store_true')
    args = parser.parse_args()
    if not args.allow_model_calls:
        parser.error('model calls disabled; explicit execution flag required')
    request = json.loads(args.request.read_text(encoding='utf-8'))
    result = asyncio.run(invoke(request))
    with args.response.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
