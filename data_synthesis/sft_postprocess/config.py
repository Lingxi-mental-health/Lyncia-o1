"""Shared validation for CLI, stage protocol and direct offline callers."""
from __future__ import annotations


def validate_config(config: dict) -> None:
    allowed = {'dataset_id', 'input', 'source_root', 'native_root', 'native_python', 'timeout_s',
               'scoring', 'training_version'}
    if not isinstance(config, dict) or set(config) - allowed or not {'dataset_id', 'input', 'source_root'} <= set(config):
        raise ValueError('missing or unsupported static-inventory config fields')
    for key in ('dataset_id', 'input', 'source_root', 'native_root', 'native_python', 'training_version'):
        if key in config and (not isinstance(config[key], str) or not config[key].strip()):
            raise ValueError(f'{key} must be a nonblank string')
    if bool(config.get('native_root')) != bool(config.get('native_python')):
        raise ValueError('native_root and native_python must be paired')
    timeout = config.get('timeout_s', 180)
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError('timeout_s must be between 0 and 3600 seconds')
    if 'scoring' not in config:
        return
    if not config.get('native_root'):
        raise ValueError('explicit scoring profile requires a native runtime')
    scoring = config['scoring']
    keys = {'profile', 'stages', 'expected_reward_version', 'expected_rubric_version'}
    if not isinstance(scoring, dict) or set(scoring) - keys:
        raise ValueError('unsupported scoring configuration fields')
    for key in keys - {'stages'}:
        if key in scoring and (not isinstance(scoring[key], str) or not scoring[key].strip()):
            raise ValueError(f'scoring.{key} must be a nonblank string')
    if 'stages' in scoring:
        stages = scoring['stages']
        if (not isinstance(stages, list) or not stages or any(not isinstance(s, str) or not s for s in stages)
                or len(set(stages)) != len(stages)):
            raise ValueError('scoring.stages must be a nonempty list of unique stage names')
