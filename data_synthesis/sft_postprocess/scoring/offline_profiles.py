"""Workspace compatibility registry for isolated offline evaluation profiles.

Register reviewed implementations here, never accept an import path or arbitrary
HARNESS overrides from a dataset. Each process loads exactly one profile.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from types import ModuleType

DEFAULT_PROFILE = 'r18-v3-rubrics-v6.1.2'
INPUT_CONTRACT = 'counselor.sft-offline-input/v1'
OUTPUT_CONTRACT = 'counselor.sft-offline-result/v1'


@dataclass(frozen=True)
class ProfileSpec:
    identifier: str
    implementation: str
    reward_version: str
    rubric_version: str
    stages: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    online_implementation: str | None = None
    full_implementation: str | None = None
    online_quota: tuple[int, int] = (12, 500000)


# A new adapter/native combination adds a reviewed workspace entry here.
# Changes to input/output semantics require a new contract and workspace support.
PROFILES = {
    DEFAULT_PROFILE: ProfileSpec(
        DEFAULT_PROFILE, 'scoring.offline_r18', 'r18-v3-length-review',
        'rubrics-v6.1.2', ('C4', 'C5'),
        (('HARNESS_R18', '1'), ('HARNESS_R16_RUBRICS', 'v6'), ('HARNESS_EMOTION_SET', 'v2'),
         ('HARNESS_RISK_REQUIRED', '1'), ('HARNESS_TERMINATION', '1')),
        'scoring.online_r18', 'scoring.full_r18', (4341, 32391000)),
}


@dataclass(frozen=True)
class OfflineProfile:
    spec: ProfileSpec
    stages: tuple[str, ...]
    implementation: ModuleType

    def full(self) -> ModuleType:
        """Complete-session scoring is an explicit registered capability."""
        if self.spec.full_implementation is None:
            raise ValueError('profile has no complete-session implementation')
        return importlib.import_module(self.spec.full_implementation)

    def online(self) -> ModuleType:
        """Explicit opt-in; importing this module never opens a client."""
        if self.spec.online_implementation is None:
            raise ValueError('profile has no reviewed online implementation')
        return importlib.import_module(self.spec.online_implementation)

    def inspect_target(self, item: dict) -> dict:
        return self.implementation.inspect_target(item)

    def inspect_session(self, item: dict) -> dict:
        return self.implementation.inspect_session(item, self.stages)

    def describe(self) -> dict:
        identity = {'profile': self.spec.identifier, 'reward_version': self.spec.reward_version,
                    'rubric_version': self.spec.rubric_version, 'stages': list(self.stages),
                    'input_contract': INPUT_CONTRACT, 'output_contract': OUTPUT_CONTRACT,
                    'implementation': self.spec.implementation,
                    'environment': dict(self.spec.environment), 'execution': 'offline_only',
                    'capabilities': ['target_parse', 'skill_validation', 'readability_request',
                                     'skill_consistency_request', 'session_rubric_requests']}
        raw = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
        return {**identity, 'sha256': hashlib.sha256(raw).hexdigest()}


def load_profile(config: dict) -> OfflineProfile:
    """Validate identity and compatibility before importing version-bound parsers."""
    allowed = {'profile', 'stages', 'expected_reward_version', 'expected_rubric_version'}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError('unsupported scoring configuration fields')
    identifier = config.get('profile', DEFAULT_PROFILE)
    if not isinstance(identifier, str) or identifier not in PROFILES:
        raise ValueError('unknown offline scoring profile')
    spec = PROFILES[identifier]
    stages = config.get('stages', list(spec.stages))
    if (not isinstance(stages, list) or not stages
            or any(not isinstance(s, str) or s not in spec.stages for s in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError('unsupported or duplicate offline scoring stages')
    for key in ('reward_version', 'rubric_version'):
        if config.get('expected_' + key, getattr(spec, key)) != getattr(spec, key):
            raise ValueError('scoring version expectation mismatch: ' + key)
    # Environment-dependent parser constants are import-time values. Reject reuse
    # in an already initialized process instead of quietly retaining stale labels.
    import sys
    if ('harness_rl.schema.closed_sets' in sys.modules
            or any(s.implementation in sys.modules for s in PROFILES.values())):
        raise ValueError('offline profiles require a fresh isolated process')
    for key in list(os.environ):
        if key.startswith('HARNESS_'):
            del os.environ[key]
    os.environ.update(dict(spec.environment))
    implementation = importlib.import_module(spec.implementation)
    if implementation.versions() != (spec.reward_version, spec.rubric_version):
        raise ValueError('native code versions differ from registered scoring profile')
    return OfflineProfile(spec, tuple(stages), implementation)


if __name__ == '__main__':
    print(json.dumps({'default': DEFAULT_PROFILE, 'profiles': [
        {'profile': s.identifier, 'reward_version': s.reward_version,
         'rubric_version': s.rubric_version, 'stages': list(s.stages)}
        for s in PROFILES.values()]}, indent=2))
