"""Offline stage operations; the protocol entrypoint contains dispatch only."""
from __future__ import annotations

from pathlib import Path

from runner.ports.adapter_entry import AdapterFailure
from runner.ports.jobs import ArtifactRef, RunContext
from .audit import audit
from .config import validate_config
from .files import digest


def validate(payload: dict, context: dict, request: dict) -> dict:
    config = payload.get('config') or {}
    if (payload.get('run_spec') or {}).get('mode', 'replay') != 'replay':
        raise AdapterFailure('offline_only', 'sft_postprocess only supports offline replay; no judge execution')
    try:
        validate_config(config)
    except ValueError as exc:
        raise AdapterFailure('bad_config', str(exc)) from exc
    if not Path(config['input']).is_file() or not Path(config['source_root']).is_dir():
        raise AdapterFailure('missing_input', 'input file or source root missing')
    return {'validated': True, 'scope': 'offline_inventory', 'judge_calls': 0}


def execute(payload: dict, context: dict, request: dict) -> dict:
    validate(payload, context, request)
    run = RunContext.from_json(context)
    output = Path(run.run_dir).resolve() / 'attempts' / str(run.attempt) / 'restricted' / 'sft_inventory'
    audit(payload['config'], output)
    artifacts = [ArtifactRef(f'sft-inventory-{run.attempt}-{name}', str(output / name),
                            digest(output / name), 'counselor.sft-inventory/v1', run.run_id, 'restricted').to_json()
                 for name in ('manifest.json', 'summary.json')]
    return {'artifacts': artifacts, 'judge_calls': 0, 'scoring_status': 'not_scored'}


def reconcile(payload: dict, context: dict, request: dict) -> dict:
    raise AdapterFailure('offline_restart', 'No external side effects; retain partial artifacts and start a new run')
