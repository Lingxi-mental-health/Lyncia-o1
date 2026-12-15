"""Profile selection is isolated from each training/test process's import state."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(os.environ['SFT_NATIVE_ROOT']).resolve(strict=True)
ADAPTER = Path(__file__).resolve().parents[1]


def run_profile(config, suffix='print(json.dumps(p.describe()))'):
    code = (f'import sys,json;sys.path[:0]=[{str(ROOT)!r},{str(ADAPTER)!r}];'
            'from scoring.offline_profiles import load_profile;'
            f'p=load_profile({config!r});' + suffix)
    return subprocess.run([sys.executable, '-I', '-c', code], cwd=ROOT,
                          capture_output=True, text=True, timeout=20)


def test_default_and_explicit_profile_equal():
    default = run_profile({})
    explicit = run_profile({'profile': 'r18-v3-rubrics-v6.1.2', 'stages': ['C4', 'C5'],
                            'expected_reward_version': 'r18-v3-length-review',
                            'expected_rubric_version': 'rubrics-v6.1.2'})
    assert default.returncode == explicit.returncode == 0, default.stderr + explicit.stderr
    assert json.loads(default.stdout) == json.loads(explicit.stdout)


def test_stage_selection_changes_fingerprint():
    default = json.loads(run_profile({}).stdout)
    selected = json.loads(run_profile({'stages': ['C4']}).stdout)
    assert selected['stages'] == ['C4']
    assert selected['sha256'] != default['sha256']
    assert selected['execution'] == 'offline_only'


@pytest.mark.parametrize('config', [
    {'profile': 'r19'}, {'profile': []}, {'stages': ['C6']}, {'stages': []},
    {'stages': ['C4', 'C4']}, {'stages': 'C4'}, {'stages': [4]},
    {'expected_rubric_version': 'rubrics-v7'}, {'expected_reward_version': 'r18-new'},
    {'environment': {'HARNESS_R18': '0'}},
])
def test_unsupported_combinations_fail(config):
    assert run_profile(config).returncode != 0


def test_cannot_switch_profiles_after_import():
    result = run_profile({}, 'load_profile({})')
    assert result.returncode != 0
    assert 'fresh isolated process' in result.stderr


def test_registered_version_drift_fails_before_inspection():
    code = (f'import sys;sys.path[:0]=[{str(ROOT)!r},{str(ADAPTER)!r}];'
            'from dataclasses import replace;'
            'from scoring import offline_profiles as r;'
            'r.PROFILES[r.DEFAULT_PROFILE]=replace(r.PROFILES[r.DEFAULT_PROFILE],reward_version="changed");'
            'r.load_profile({})')
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=ROOT,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert 'native code versions differ' in result.stderr


def test_new_registered_implementation_uses_the_same_contract(tmp_path):
    # Synthetic provider demonstrates extensibility; it is never registered in production.
    (tmp_path / 'fixture_profile.py').write_text(
        'def versions(): return ("fixture-reward", "fixture-rubric")\n'
        'def inspect_target(item): return {"format_ok": True}\n'
        'def inspect_session(item, stages): return {"stages": list(stages)}\n')
    code = (f'import sys,json;sys.path[:0]=[{str(ROOT)!r},{str(ADAPTER)!r},{str(tmp_path)!r}];'
            'from scoring.offline_profiles import PROFILES,ProfileSpec,load_profile;'
            'PROFILES["fixture"]=ProfileSpec("fixture","fixture_profile","fixture-reward",'
            '"fixture-rubric",("C4",),());p=load_profile({"profile":"fixture"});'
            'print(json.dumps([p.inspect_target({}),p.inspect_session({})]))')
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=ROOT,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{'format_ok': True}, {'stages': ['C4']}]
