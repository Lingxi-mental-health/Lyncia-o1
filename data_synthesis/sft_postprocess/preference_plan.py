"""Freeze native template/token IDs offline; never download a tokenizer or truncate input."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .files import digest, read_object, rows, write_json, write_rows
from .preference_data import fingerprint
from .preference_rubric import rubric_identity
from .preference_schools import SCHOOLS


def implementation_identity() -> dict:
    names = ('preference.py', 'preference_data.py', 'preference_plan.py', 'preference_pairs.py',
             'preference_rubric.py', 'preference_run.py', 'preference_native.py', 'normalize.py', 'files.py')
    return {name: digest(Path(__file__).with_name(name)) for name in names}


def load_tokenizer(config: dict):
    from transformers import AutoTokenizer
    root = Path(config['tokenizer_root']).resolve(strict=True)
    expected = config['tokenizer_files']
    if (not isinstance(expected, dict) or 'tokenizer_config.json' not in expected
            or not ('tokenizer.json' in expected or {'vocab.json', 'merges.txt'} <= set(expected))):
        raise ValueError('explicit tokenizer asset hashes required')
    for name, sha in expected.items():
        if Path(name).name != name or digest(root / name) != sha:
            raise ValueError('tokenizer asset hash mismatch')
    template = Path(config['chat_template']).resolve(strict=True)
    if digest(template) != config['chat_template_sha256']:
        raise ValueError('chat template hash mismatch')
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    tokenizer.chat_template = template.read_text(encoding='utf-8')
    return tokenizer


def render(seed: dict, tokenizer, config: dict) -> dict:
    messages = seed['messages']
    if fingerprint(messages) != seed['prompt_sha256']:
        raise ValueError('seed prompt hash mismatch')
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    prefill = config['assistant_prefill']
    if prefill not in ('', '<think>\n'):
        raise ValueError('unsupported assistant prefill')
    if not text.endswith('<|im_start|>assistant\n' + prefill):
        raise ValueError('template assistant prefill differs from declared configuration')
    if ids != tokenizer.encode(text, add_special_tokens=False):
        raise ValueError('template tokenization differs from exact rendered prompt')
    if len(ids) + config['max_new_tokens'] > config['context_window']:
        raise ValueError('context overflow; truncation is forbidden')
    return dict(sample_id=seed['sample_id'], prompt_sha256=seed['prompt_sha256'],
                input_ids=ids, rendered_sha256=fingerprint(text), assistant_prefill=prefill,
                prompt_tokens=len(ids))


def prepare_plan(seed_dir: Path, config: dict, output: Path, *, five_school_review: bool = False) -> dict:
    required = {'tokenizer_root', 'tokenizer_files', 'chat_template', 'chat_template_sha256',
                'assistant_prefill', 'context_window', 'max_new_tokens', 'psycheval_root',
                's299_checkpoint', 'gpt_model', 'judge_model', 'temperature'}
    if set(config) != required:
        raise ValueError('unknown or missing generation plan fields')
    for key in ('context_window', 'max_new_tokens'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError('invalid token budget')
    if type(config['temperature']) not in (int, float) or not 0 <= config['temperature'] <= 2:
        raise ValueError('invalid generation temperature')
    if config['gpt_model'] != 'openai/gpt-5.5' or config['judge_model'] != 'google/gemini-3-flash-preview':
        raise ValueError('pilot model identity differs from approved configuration')
    inventory = read_object(seed_dir / 'manifest.json')
    if digest(seed_dir / 'seeds.jsonl') != inventory['seeds_sha256']:
        raise ValueError('seed manifest mismatch')
    seeds = [r for _, r in rows(seed_dir / 'seeds.jsonl')]
    if five_school_review:
        if set(inventory['counts']) != set(SCHOOLS):
            raise ValueError('five-school review requires all five schools')
    elif set(inventory['counts']) - {'pmt', 'pdt'}:
        raise ValueError('additional schools require the frozen five-school suite, not the legacy judge')
    if (dict(Counter(s['therapy'] for s in seeds)) != inventory['counts']
            or len({s['sample_id'] for s in seeds}) != len(seeds)):
        raise ValueError('seed counts or identity mismatch')
    protected = set(inventory['isolation']['protected_cases'])
    if any(s['case_key'] in protected for s in seeds):
        raise ValueError('protected case in selected seeds')
    native = Path(config['psycheval_root']).resolve(strict=True)
    client = native / 'src/eval/core/chat_client.py'
    rubric = rubric_identity(native / 'prompts/eval', SCHOOLS if five_school_review else ('pmt', 'pdt'))
    tokenizer = load_tokenizer(config)
    prompts = [render(seed, tokenizer, config) for seed in seeds]
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_rows(output / 'seeds.jsonl', seeds)
    write_rows(output / 'prompts.jsonl', prompts)
    write_json(output / 'isolation.json', inventory)
    schema = 'counselor.five-school-generation-plan/v1' if five_school_review else 'counselor.preference-plan/v1'
    manifest = dict(schema_version=schema, config=config,
                    rubric=rubric, native_client_sha256=digest(client),
                    implementation=implementation_identity(),
                    files={name: digest(output / name) for name in
                           ('seeds.jsonl', 'prompts.jsonl', 'isolation.json')},
                    counts=inventory['counts'], model_calls=0, training_started=False,
                    max_prompt_tokens=max(p['prompt_tokens'] for p in prompts),
                    max_requests=len(seeds) * (7 if five_school_review else 5),
                    loss_scope='current_response_only; training adapter not launched')
    if five_school_review:
        manifest['online_execution_supported'] = False
    write_json(output / 'manifest.json', manifest)
    return manifest


def load_plan(folder: Path) -> tuple[dict, list[dict], dict]:
    manifest = read_object(folder / 'manifest.json')
    if manifest['schema_version'] != 'counselor.preference-plan/v1':
        raise ValueError('unknown plan schema')
    if manifest['implementation'] != implementation_identity():
        raise ValueError('implementation changed after preparation; prepare a new plan')
    for name, sha in manifest['files'].items():
        if Path(name).name != name or digest(folder / name) != sha:
            raise ValueError('frozen plan file changed')
    seeds = [r for _, r in rows(folder / 'seeds.jsonl')]
    prompts = {r['sample_id']: r for _, r in rows(folder / 'prompts.jsonl')}
    if set(prompts) != {s['sample_id'] for s in seeds}:
        raise ValueError('prompt/seed join mismatch')
    return manifest, seeds, prompts
