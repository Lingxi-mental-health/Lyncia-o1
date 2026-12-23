"""Static inventory, conservative eligibility and restricted input bundles."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import subprocess
from typing import Optional

from .config import validate_config
from .files import digest, read_object, reference, rows, text_digest, write_json, write_rows
from .normalize import raw_alignment, session_input, skill_candidates, target_input


def _source_ref(root: Path, meta: dict, key: str, issues: list[str], hashes: dict) -> Optional[dict]:
    if not meta.get(key):
        issues.append(f'{key}_absent')
        return None
    path = reference(root, meta[key])
    if not path.is_file():
        issues.append(f'{key}_missing')
        return None
    hashes[meta[key]] = digest(path)
    return read_object(path)


def _attach(target: dict, root: Path, hashes: dict) -> tuple[list[str], Optional[dict]]:
    meta, issues = target['source_meta'], []
    state = _source_ref(root, meta, 'state_ref', issues, hashes)
    raw = _source_ref(root, meta, 'raw_ref', issues, hashes)
    target['pre_session_state'] = state
    if state and (state.get('modality') != target['therapy']
                  or state.get('session_index') != target['session_number']
                  or state.get('case_id') not in (target['case'], f"{target['therapy']}_{target['case']}")):
        issues.append('state_identity_mismatch')
    if state and (not isinstance(state.get('history_list'), list)
                  or len(state['history_list']) > target['session_number'] - 1):
        issues.append('history_exceeds_pre_session_boundary')
    if state:
        try:
            target['skill_candidates'], target['candidate_identity_check'] = skill_candidates(target['system_prompt'], state)
        except ValueError:
            target['skill_candidates'], target['candidate_identity_check'] = [], 'mismatch'
            issues.append('prompt_state_skill_set_mismatch')
    target['judge_history'] = list(target['history'])
    if target['history'] and re.fullmatch(r'这是第\d+次会话', target['history'][0]['content']):
        target['judge_history'] = target['history'][1:]
        target['excluded_opening_control'] = True
    latest = next((m['content'] for m in reversed(target['judge_history']) if m['role'] == 'user'), None)
    target['patient_input'] = latest
    if meta.get('has_preceding_client_utterance') is False and latest is not None:
        issues.append('patient_eligibility_disagrees')
    if meta.get('has_preceding_client_utterance') is True and latest is None:
        issues.append('patient_input_missing')
    if meta.get('source_client_text') is not None and meta['source_client_text'] != latest:
        issues.append('source_client_text_mismatch')
    # Source exporter hashes the suffix including its literal </end> control token.
    source_spoken = target['target_raw'].split('</think>', 1)[-1].strip()
    if meta.get('spoken_sha256') and meta['spoken_sha256'] != text_digest(source_spoken):
        index = target['turn_of_session']
        calls = raw.get('teacher_calls', []) if raw else []
        raw_text = calls[index].get('text', '') if type(index) is int and 0 <= index < len(calls) else ''
        if raw_text and meta['spoken_sha256'] == text_digest(raw_text) and not raw_alignment(target, raw):
            target['export_normalization'] = 'public_speech_equal_source_bytes_differ'
        else:
            issues.append('spoken_hash_mismatch')
    if raw:
        issues.extend(raw_alignment(target, raw))
        session = session_input(raw, state, target['session_key'])
        budgets = re.findall(r'最多\s*(\d+)\s*轮', target['system_prompt'])
        session['source_turn_budget'] = int(budgets[0]) if len(set(budgets)) == 1 else None
        session['raw_ref'] = meta['raw_ref']
        session['all_turn_labels_available'] = False
        label_keys = []
        for path in sorted(reference(root, f"labels/{target['case']}/s{target['session_number']}").glob('*.ready.json')):
            label_keys.append(path.stem.split('.')[0])
            hashes[str(path.relative_to(root))] = digest(path)
        session['ready_annotation_turns'] = label_keys
        session['teacher_call_count'] = len(raw.get('teacher_calls', []))
        session['ready_annotation_coverage'] = len(label_keys) / max(session['teacher_call_count'], 1)
        # Ready labels omit emotion/risk and are not full native per-turn records.
        return issues, session
    return issues, None


def _native_probe(targets: list[dict], sessions: list[dict], config: dict, output: Path) -> dict:
    request = output / 'restricted/native-request.json'
    response = output / 'restricted/native-response.json'
    write_json(request, {'native_root': str(Path(config['native_root']).resolve()),
                         'targets': targets, 'sessions': sessions, 'scoring': config.get('scoring', {})})
    command = [config['native_python'], '-I', str(Path(__file__).with_name('native_probe.py')),
               '--request', str(request.resolve()), '--response', str(response.resolve())]
    result = subprocess.run(command, cwd=config['native_root'], capture_output=True,
                            text=True, timeout=config.get('timeout_s', 180), check=False)
    if result.returncode:
        # Native exception text may quote raw records: keep diagnostics restricted.
        (output / 'restricted/native-error.txt').write_text(result.stderr, encoding='utf-8')
        raise ValueError('native probe failed; inspect restricted/native-error.txt')
    value = read_object(response)
    scoring = value.get('scoring_identity', {})
    if (scoring.get('input_contract') != 'counselor.sft-offline-input/v1'
            or scoring.get('output_contract') != 'counselor.sft-offline-result/v1'):
        raise ValueError('unsupported native scoring input/output contract')
    if len(value['targets']) != len(targets) or len(value['sessions']) != len(sessions):
        raise ValueError('native scoring result count mismatch')
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=config['native_root'],
                              capture_output=True, text=True, timeout=10, check=False)
    value['native_identity']['git_commit'] = revision.stdout.strip() if revision.returncode == 0 else None
    return value


def _eligibility(target: dict) -> dict:
    native, issues = target.get('native', {}), target['issues']
    aligned = not set(issues) - {'raw_ref_absent', 'raw_ref_missing', 'state_ref_absent', 'state_ref_missing',
                                'prompt_state_skill_set_mismatch'}
    format_ok = native.get('format_ok') is True
    skills = native.get('skill_validation') or {}
    return {'target_readability': aligned and format_ok,
            'target_skill': aligned and format_ok and skills.get('valid') == 1
                            and target.get('candidate_identity_check') in ('matched', 'exact_name_join_from_prompt'),
            'risk_reference_request': aligned and format_ok and target['patient_input'] is not None,
            'emotion_accuracy': False,
            'emotion_reference_status': 'independent_reference_required',
            'analysis_semantics': 'pending_judge_or_human', 'native_episode_total': False}


def audit(config: dict, output: Path) -> dict:
    """Read one dataset, prepare inputs and optionally reuse native static code only."""
    validate_config(config)
    source, root = Path(config['input']).resolve(), Path(config['source_root']).resolve()
    source_hash = digest(source)
    if output.resolve() == root or root in output.resolve().parents:
        raise ValueError('output must be separate from immutable source tree')
    output.mkdir(parents=True, exist_ok=False)
    targets, invalid, hashes, sessions, seen = [], [], {}, {}, set()
    for line, row in rows(source):
        try:
            target = target_input(row, line)
            if target['sample_id'] in seen:
                raise ValueError('duplicate sample_id')
            seen.add(target['sample_id'])
            issues, session = _attach(target, root, hashes)
            target['issues'] = issues
            if session:
                sessions.setdefault(target['session_key'], session)
            targets.append(target)
        except (ValueError, KeyError, TypeError) as exc:
            invalid.append({'line': line, 'error_type': type(exc).__name__,
                            'reason': str(exc) if type(exc) is ValueError else 'invalid source structure'})
    session_list = list(sessions.values())
    native = None
    if config.get('native_root'):
        native = _native_probe(targets, session_list, config, output)
        for item, result in zip(targets, native['targets']):
            item['native'] = result
            if result['spoken'] != item['target_spoken']:
                item['issues'].append('native_speech_projection_mismatch')
        for item, result in zip(session_list, native['sessions']):
            item['native'] = result
    for item in targets:
        item['eligibility'] = _eligibility(item)
    summary = summarize(targets, session_list, invalid)
    if digest(source) != source_hash or any(digest(reference(root, name)) != value for name, value in hashes.items()):
        raise ValueError('source changed during inventory')
    manifest = {'schema_version': 'counselor.sft-inventory/v1', 'dataset_id': config['dataset_id'],
                'source': {'path': str(source), 'sha256': source_hash, 'reference_hashes': hashes},
                'native_identity': native['native_identity'] if native else None,
                'scoring_request': config.get('scoring', {}),
                'scoring_identity': native['scoring_identity'] if native else None,
                'training_version': config.get('training_version'),
                'judge_calls': 0, 'tokenization': 'not_retokenized',
                'semantic_leakage': 'not_verified', 'summary': summary}
    write_rows(output / 'restricted/targets.jsonl', targets)
    write_rows(output / 'restricted/sessions.jsonl', session_list)
    write_json(output / 'restricted/invalid.json', invalid)
    write_json(output / 'manifest.json', manifest)
    write_json(output / 'summary.json', summary)
    return manifest


def summarize(targets: list[dict], sessions: list[dict], invalid: list[dict]) -> dict:
    fields = ('target_readability', 'target_skill', 'risk_reference_request', 'emotion_accuracy', 'native_episode_total')
    return {'rows': len(targets) + len(invalid), 'prepared_targets': len(targets), 'invalid_rows': len(invalid),
            'cases': len({t['case_key'] for t in targets}), 'sessions': len(sessions),
            'target_issues': dict(Counter(issue for t in targets for issue in t['issues'])),
            'native_format_pass': sum(t.get('native', {}).get('format_ok') is True for t in targets),
            'export_normalizations': sum('export_normalization' in t for t in targets),
            'native_format_violations': dict(Counter(v for t in targets for v in t.get('native', {}).get('violations', []))),
            'eligibility': {key: sum(t['eligibility'][key] is True for t in targets) for key in fields},
            'session_ended_by': dict(Counter(str(s['source_ended_by']) for s in sessions)),
            'session_stop_reason': dict(Counter(str(s['source_stop_reason']) for s in sessions)),
            'termination_conflicts': sum(s['termination_conflict'] for s in sessions),
            'sessions_with_empty_events': sum(bool(s['empty_events']) for s in sessions),
            'native_completion_ready': 0, 'historical_think_required': False,
            'semantic_quality': 'not_scored'}
