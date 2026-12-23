"""Bounded single-attempt Qianfan transport; raw receipts are restricted artifacts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from harness_rl.reward.v6_budget import CloudBudget
from harness_rl.util.v6_quota import RollingQuota

TRANSPORT_VERSION = 'qianfan-json-object-local-schema/v1'


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def write(path: Path, value: Any) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def wire_request(prepared: dict) -> dict:
    messages = [dict(m) for m in prepared['messages']]
    messages[0]['content'] += ('\n仅输出 JSON。输出必须符合以下 JSON Schema；不增加其他字段：\n'
                               + json.dumps(prepared['schema'], ensure_ascii=False))
    check = CloudBudget().check(messages, {}, prepared['max_tokens'])
    return dict(messages=messages, response_format={'type': 'json_object'}, temperature=0,
                max_tokens=prepared['max_tokens'], extra_body={'thinking': {'type': 'disabled'}},
                reserved_tokens=check['total_reserved_tokens'])


def usage_summary(usage: dict | None) -> dict:
    if usage is None:
        return {'status': 'missing'}
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    if (any(type(usage.get(k)) is not int or usage[k] < 0 for k in keys)
            or usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']):
        return {'status': 'invalid'}
    return {'status': 'reported', **{k: usage[k] for k in keys},
            'prompt_tokens_details': usage.get('prompt_tokens_details'),
            'completion_tokens_details': usage.get('completion_tokens_details')}


def strict_payload(raw: str) -> dict:
    def unique(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate response JSON key')
            result[key] = value
        return result
    obj = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError('response must be a JSON object')
    return obj


class OneShotTransport:
    def __init__(self, client: Any, model: str, output: Path, limits: dict,
                 *, quota: dict | None = None):
        self.client, self.model, self.output, self.limits = client, model, output, limits
        self.calls = 0
        self.reserved = 0
        quota = {'rpm': 12, 'tpm': 500000} if quota is None else quota
        if (set(quota) != {'rpm', 'tpm'}
                or any(type(v) is not int or v < 1 for v in quota.values())):
            raise ValueError('quota requires positive integer rpm/tpm')
        self.quota = RollingQuota(output / 'quota.json', **quota, max_wait=60)

    def send(self, wire: dict, job_id: str) -> dict:
        reserved = wire['reserved_tokens']
        if (self.calls >= self.limits['max_requests']
                or self.reserved + reserved > self.limits['max_reserved_tokens']):
            raise ValueError('smoke request/token limit exceeded before dispatch')
        _, reservation, _ = self.quota.reserve(reserved)
        self.calls += 1
        self.reserved += reserved
        stem = self.output / f'{self.calls:03d}'
        kwargs = {k: v for k, v in wire.items() if k != 'reserved_tokens'}
        # Durable intent before dispatch: a crash/timeout is unknown, never safe to resend automatically.
        write(stem.with_suffix('.intent.json'), dict(job_id=job_id, model=self.model,
              status='dispatch_intent', sent_at=time.time(), reserved_tokens=reserved, request=kwargs))
        started = time.monotonic()
        from openai import APIError
        try:
            response = self.client.chat.completions.create(model=self.model, **kwargs)
        except APIError as exc:
            receipt = dict(job_id=job_id, status='transport_failed_or_unknown',
                           error_type=type(exc).__name__, http_status=getattr(exc, 'status_code', None),
                           request_id=getattr(exc, 'request_id', None), usage={'status': 'missing'},
                           seconds=time.monotonic() - started)
            write(stem.with_suffix('.receipt.json'), receipt)
            return receipt
        raw = response.model_dump(mode='json')
        usage = usage_summary(raw.get('usage'))
        receipt = dict(job_id=job_id, status='received', response_id=raw.get('id'),
                       request_id=getattr(response, '_request_id', None), model=raw.get('model'),
                       seconds=time.monotonic() - started, usage=usage, response=raw)
        # Preserve usage even for truncated/invalid results and reservation violations.
        write(stem.with_suffix('.receipt.json'), receipt)
        if usage['status'] == 'reported' and usage['total_tokens'] <= reserved:
            self.quota.settle(reservation, usage['total_tokens'])
        elif usage['status'] == 'reported':
            receipt['status'] = 'usage_exceeded_reservation'
        return receipt
