"""Bounded receipts and offline replay for preference generation, with explicit online opt-in."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

from runner.ports.native_http import HttpError, NativeHttp

from .files import digest, read_object, write_json, write_rows
from .preference_data import fingerprint
from .preference_pairs import run_pair
from .preference_plan import load_plan, load_tokenizer
from .preference_rubric import rubric_identity


def verify_server_info(info: dict, config: dict) -> None:
    """Accept SGLang's flat or nested metadata, retaining explicit identity checks."""
    args = info.get('server_args', info)
    if not isinstance(args, dict):
        raise ValueError('invalid server metadata')
    if (args.get('model_path') != config['s299_checkpoint']
            or args.get('tokenizer_path') != config['s299_checkpoint']
            or args.get('disable_cuda_graph') is not False):
        raise ValueError('server checkpoint/tokenizer/CUDA graph identity unverified')
    context = args.get('context_length')
    if type(context) is not int or context < config['context_window']:
        raise ValueError('server context window smaller than frozen plan')


class RecordedCalls:
    """Replay an exact request-hash map. Missing answers fail; they are never generated."""

    def __init__(self, answers: dict):
        self.answers = answers
        self.requests: list[dict] = []

    def __call__(self, request: dict) -> dict:
        self.requests.append(request)
        key = fingerprint(request)
        if key not in self.answers:
            raise ValueError('missing recorded response for exact request')
        return self.answers[key]


class OnlineCalls:
    """No automatic resends. A receipt directory exists before any potentially billable call."""

    def __init__(self, manifest: dict, runtime: dict, output: Path, *, allow_model_calls: bool = False,
                 rubric_schools: tuple[str, ...] = ('pmt', 'pdt')):
        if not allow_model_calls:
            raise ValueError('model calls disabled')
        required = {'native_python', 's299_base_url', 's299_served_model', 's299_key_env',
                    'openrouter_key_env'}
        if set(runtime) != required:
            raise ValueError('unknown or missing runtime bindings')
        for value in runtime.values():
            if not isinstance(value, str) or not value.strip():
                raise ValueError('all runtime bindings must be explicit nonempty strings')
        self.manifest, self.runtime, self.output = manifest, runtime, output
        self.requests: list[dict] = []
        config = manifest['config']
        load_tokenizer(config)  # Recheck template/tokenizer identities before any API call.
        native = Path(config['psycheval_root'])
        if digest(native / 'src/eval/core/chat_client.py') != manifest['native_client_sha256']:
            raise ValueError('native client drift')
        if rubric_identity(native / 'prompts/eval', rubric_schools) != manifest['rubric']:
            raise ValueError('rubric drift')
        if not os.environ.get(runtime['openrouter_key_env']):
            raise ValueError('OpenRouter key environment variable missing')
        parts = urlsplit(runtime['s299_base_url'])
        if parts.path.rstrip('/') != '/v1' or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError('s299 base URL must end in /v1 without credentials/query/fragment')
        key = os.environ.get(runtime['s299_key_env'])
        headers = {'Authorization': f'Bearer {key}'} if key else {}
        root = NativeHttp(f'{parts.scheme}://{parts.netloc}', timeout_s=30, headers=headers)
        _, info = root.request_json('GET', '/get_server_info')
        verify_server_info(info, config)
        # Token IDs are submitted directly. Server chat templates/reasoning parsers are not used.
        self.s299 = NativeHttp(runtime['s299_base_url'], timeout_s=120, headers=headers)
        _, models = self.s299.request_json('GET', '/models')
        if runtime['s299_served_model'] not in {m['id'] for m in models.get('data', [])}:
            raise ValueError('served model identity mismatch')
        write_json(output / 'server_identity.json', info)

    def __call__(self, request: dict) -> dict:
        if len(self.requests) >= self.manifest['max_requests']:
            raise ValueError('frozen request budget exceeded')
        self.requests.append(request)
        folder = self.output / 'calls' / fingerprint(request)
        folder.mkdir(parents=True, mode=0o700, exist_ok=False)
        write_json(folder / 'request.json', request)
        write_json(folder / 'started.json', {'status': 'started_or_unknown', 'automatic_retry': False})
        if request['kind'] == 's299':
            body = dict(request['body'], model=self.runtime['s299_served_model'])
            try:
                _, response = self.s299.request_json('POST', '/completions', body)
            except HttpError as exc:
                write_json(folder / 'error.json', {'status': exc.status, 'body': exc.body})
                raise RuntimeError('s299 request failed/unknown; inspect restricted receipt') from exc
            write_json(folder / 'response.json', response)
        else:
            native_request = dict(native_root=self.manifest['config']['psycheval_root'],
                                  native_client_sha256=self.manifest['native_client_sha256'],
                                  key_env=self.runtime['openrouter_key_env'],
                                  base_url='https://openrouter.ai/api/v1', body=request['body'])
            write_json(folder / 'native-request.json', native_request)
            command = [self.runtime['native_python'], '-I', str(Path(__file__).with_name('preference_native.py')),
                       '--request', str(folder / 'native-request.json'),
                       '--response', str(folder / 'response.json'), '--allow-model-calls']
            result = subprocess.run(command, cwd=native_request['native_root'], timeout=150,
                                    capture_output=True, check=False)
            if result.returncode:
                # Raw provider errors may contain prompt fragments; keep them in restricted run output.
                (folder / 'stderr.txt').write_bytes(result.stderr)
                raise RuntimeError('native request failed/unknown; inspect receipt, do not resend blindly')
            response = read_object(folder / 'response.json')
        write_json(folder / 'received.json', {'status': 'received', 'sha256': fingerprint(response)})
        return response


def run(folder: Path, output: Path, *, answers: dict | None = None,
        runtime: dict | None = None, allow_model_calls: bool = False) -> dict:
    manifest, seeds, prompts = load_plan(folder)
    if answers is None and not allow_model_calls:
        raise ValueError('model calls disabled; supply recorded answers for offline replay')
    if answers is not None and (runtime is not None or allow_model_calls):
        raise ValueError('replay cannot enable online execution')
    output = output.resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    caller = RecordedCalls(answers) if answers is not None else OnlineCalls(
        manifest, runtime, output, allow_model_calls=allow_model_calls)
    results = []
    for seed in seeds:
        def call(request: dict, sample_id: str = seed['sample_id']) -> dict:
            return caller(dict(request, sample_id=sample_id))
        try:
            result = run_pair(seed, prompts[seed['sample_id']], manifest['config'], call)
        except ValueError as exc:
            result = dict(sample_id=seed['sample_id'], status='invalid', error=str(exc))
        # Transport/timeout errors stop the run. Existing call receipts survive; no hidden retries.
        write_json(output / 'results' / (seed['sample_id'] + '.json'), result)
        results.append(result)
    write_rows(output / 'pairs.jsonl', [r for r in results if r['status'] == 'selected'])
    summary = dict(mode='replay' if answers is not None else 'execute',
                   model_calls=0 if answers is not None else len(caller.requests),
                   logical_requests=len(caller.requests), counts=dict(Counter(r['status'] for r in results)),
                   training_started=False, plan_sha256=digest(folder / 'manifest.json'))
    write_json(output / 'summary.json', summary)
    return summary
