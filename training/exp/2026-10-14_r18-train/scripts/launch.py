"""Eight-node R18 entrypoint. Check/probe are offline and never start services."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import socket
import subprocess
import time

WANDB_ENTITY = os.environ.get('COUNSEL_WANDB_ENTITY', 'counsel-o1')
WANDB_USERNAME = os.environ.get('COUNSEL_WANDB_USERNAME', '')

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parents[1]
BOOTSTRAP = ROOT/'exp/2026-08-21_gspo-qwen3omni-30b-r14-emotion14-150step/scripts/launch_8node_gspo.sh'
RANK_KEYS = 'PADDLE_TRAINER_ID RANK NODE_RANK EDL_POD_RANK VC_TASK_INDEX PET_NODE_RANK OMPI_COMM_WORLD_RANK SLURM_NODEID'.split()
WORLD_KEYS = 'PADDLE_TRAINERS_NUM WORLD_SIZE NNODES PET_NNODES VC_WORKER_NUM SLURM_NNODES'.split()
REQUIRED_RELAX_COMMIT = '6d9ecdf0f44fd2214500f993c3f4de4b608c6bdb'


def topology(env):
    ranks = {int(env[k]) for k in RANK_KEYS if env.get(k)}
    worlds = {int(env[k]) for k in WORLD_KEYS if env.get(k)}
    if len(ranks) != 1 or worlds != {8}:
        raise ValueError('Require an unambiguous node rank and node world size 8')
    rank = ranks.pop()
    if not 0 <= rank < 8:
        raise ValueError('R18 node rank must be 0..7')
    if env.get('ROLE'):
        raise ValueError('Remove inherited ROLE; R18 assigns roles from node rank')
    for key in ('PADDLE_TRAINER_ENDPOINTS', 'DISTRIBUTED_TRAINER_ENDPOINTS',
                'TRAINER_ENDPOINTS', 'PADDLE_WORKERS_ENDPOINTS'):
        if env.get(key):
            hosts = [x.split(':')[0] for x in env[key].replace(',', ' ').split()]
            if len(hosts) != 8 or len(set(hosts)) != 8:
                raise ValueError('Node endpoint list must contain eight distinct hosts')
    return rank, 'train-head' if rank == 0 else 'train-worker' if rank < 6 else 'patient'


def configure():
    spec = importlib.util.spec_from_file_location('r18_adapter', HOME/'scripts/curriculum.py')
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    # Building settings is also used by offline callers and must not reconfigure
    # their scoring/parser modules. The CLI applies env only when launching.
    env = adapter.configure_environment(os.environ)
    defaults = dict(
        RELAX_DIR='/workspace/Counsel-o1/training/third_party/Relax',
        RELAX_ENV_PREFIX='/workspace/relax_env/relax',
        PATIENT_MODEL='/workspace/models/Qwen3.5-9B',
        OMNI_HF='/workspace/models/Qwen3-Omni-30B-A3B-Thinking',
        HARNESS_V6_ENV_FILE='/workspace/Counsel-o1/training/.env',
        DEEPSEEK_4_1_FLASH_MODEL_NAME='deepseek-v4.1-flash',
        HARNESS_V6_WORKERS='4', HARNESS_V6_SIMPLE_BATCH='48', HARNESS_V6_COMPLEX_BATCH='12',
        HARNESS_V6_CONTEXT_TOKENS='262144', HARNESS_V6_MAX_PROMPT_BYTES='480000',
        HARNESS_V6_MAX_OUTPUT_TOKENS='4096', HARNESS_V6_TRANSPORT_RETRIES='3',
        HARNESS_V6_JUDGE_TOKENIZER='/workspace/models/Qwen3.5-9B',
        R16_WANDB_ENV_FILE='/workspace/Counsel-o1/training/.env',
        HARNESS_SAVE_TRANSCRIPTS='all', HARNESS_JUDGE_TRACE='1',
        HARNESS_REQUEST_RETRIES='0', HARNESS_JUDGE_RETRIES='0',
        HARNESS_MAX_TOKENS='1024', MAX_TOKENS_PER_GPU='32768',
        LR='1e-6', KL_LOSS_COEF='0.005', R16_INPUT_TOKEN_LIMIT='32768')
    for key, value in defaults.items():
        env.setdefault(key, value)
    env.update(WANDB_ENTITY=WANDB_ENTITY, WANDB_PROJECT='counselor-harness-rl',
        WANDB_MODE='online', R16_WANDB_RUN_GROUP='r18-review', GCS_PORT='6379', DASHBOARD_PORT='8265', N_TRAIN='6', N_PATIENT='2', N_EMOTION='0', NUM_GPUS='8',
        HARNESS_EMOTION_EXTRACTOR_MODE='shared',  # bootstrap layout switch only; R18 emotion is cloud
        HARNESS_JUDGE_BACKEND='qianfan', HARNESS_PATIENT_BACKEND='local',
        HARNESS_JUDGE_MODEL=env['DEEPSEEK_4_1_FLASH_MODEL_NAME'],
        PATIENT_ENABLE_CUDA_GRAPH='1', R16_RESPONSE_BUDGET='20480', RESUME='0', HARNESS_SKIP_DOTENV='1',
        PATIENT_JSON_MODEL_OVERRIDE_ARGS='{"eos_token_id":[248044,248046]}',
        EXP_HOME=str(HOME), RUN_SCRIPT=str(HOME/'scripts/run_curriculum.sh'),
        HARNESS_EPISODE_DIR=str(HOME/'episodes'))
    for key in list(env):
        if key.startswith('EMOTION_') or key in ('HARNESS_EMOTION_ENDPOINTS',
                'HARNESS_EMOTION_EXTRACTOR_TOKENIZER', 'HARNESS_JUDGE_ENDPOINTS', 'LAUNCH_PROBE'):
            env.pop(key, None)
    for key in ('R16_RESTART_C3_FROM', 'R16_RESTART_C4_FROM', 'R16_RESTART_C5_FROM',
                'R16_BENCHMARK_STEPS', 'R16_EXTEND_C7'):
        if env.get(key):
            raise ValueError(f'Remove inherited {key}')
    # Pin shared-file settings once so all agent children inherit the same budget.
    from harness_rl.reward.v6_cloud import quota_limits
    rpm, tpm = quota_limits(env)
    if min(rpm, tpm) < int(env['N_TRAIN']):
        raise ValueError('quota totals must cover every judge host')
    env.update(HARNESS_V6_QUOTA_RPM=str(rpm), HARNESS_V6_QUOTA_TPM=str(tpm))
    return env


def load_wandb_settings(env):
    """Use the reviewed credential file; never print the returned key."""
    reader = runpy.run_path(str(ROOT/'bin/wandb_config_env.py'))['read_settings']
    values = reader(env['R16_WANDB_ENV_FILE'])
    if values['WANDB_ENTITY'] != WANDB_ENTITY:
        raise ValueError('R18 requires the configured W&B entity ' + WANDB_ENTITY)
    if values.get('WANDB_BASE_URL', 'https://api.wandb.ai').rstrip('/') != 'https://api.wandb.ai':
        raise ValueError('R18 requires the reviewed W&B API endpoint')
    env.update(WANDB_API_KEY=values['WANDB_API_KEY'], WANDB_ENTITY=WANDB_ENTITY,
               WANDB_PROJECT='counselor-harness-rl', WANDB_RUN_GROUP='r18-review',
               R16_WANDB_RUN_GROUP='r18-review', WANDB_MODE='online',
               WANDB_BASE_URL='https://api.wandb.ai')


def check_relax_recovery(env):
    result = subprocess.run(['git', '-C', env['RELAX_DIR'], 'merge-base', '--is-ancestor',
                             REQUIRED_RELAX_COMMIT, 'HEAD'], capture_output=True)
    if result.returncode:
        raise ValueError('Relax lacks the reviewed queue/restart recovery fix: ' + REQUIRED_RELAX_COMMIT)


def preflight(env):
    if not str(ROOT).startswith('/workspace/'):
        raise ValueError('Deployment checkout must be under /workspace/')
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'r18_train':
        raise ValueError('Deployment requires r18_train branch')
    check_relax_recovery(env)
    for key in ('RELAX_DIR', 'RELAX_ENV_PREFIX', 'PATIENT_MODEL', 'SFT_CKPT',
                'PROMPT_DATA', 'EVAL_PROMPT_DATA', 'R18_C6_TRAIN_DATA', 'R18_C6_EVAL_DATA',
                'HARNESS_V6_JUDGE_TOKENIZER', 'OMNI_HF'):
        if not Path(env[key]).exists():
            raise ValueError(f'Missing deployment input: {key}')
    from harness_rl.r18_inputs import validate
    train_cases = validate(env['PROMPT_DATA'], env['R18_C6_TRAIN_DATA'], env['OMNI_HF'], int(env['R16_INPUT_TOKEN_LIMIT']))
    val_cases = validate(env['EVAL_PROMPT_DATA'], env['R18_C6_EVAL_DATA'], env['OMNI_HF'], int(env['R16_INPUT_TOKEN_LIMIT']))
    if train_cases & val_cases:
        raise ValueError('C6 train/val profile overlap')
    ckpt = Path(env['SFT_CKPT'])
    if (ckpt/'latest_checkpointed_iteration.txt').read_text().strip() != '271' or not (ckpt/'iter_0000271').is_dir():
        raise ValueError('Expected R16-formal SFT iteration 271')
    # Validate credentials without printing them or sending any request.
    os.environ.update(env)
    from harness_rl.reward.v6_cloud import settings
    settings()
    load_wandb_settings(env)
    os.environ.update(env)
    import wandb
    if wandb.Api(timeout=30).viewer.username != WANDB_USERNAME:
        raise ValueError('W&B credential does not match COUNSEL_WANDB_USERNAME')


def rendezvous(env, rank, home=None):
    """All eight pods agree on source before any service starts; allocate judge quota."""
    run_id = env.get('RENDEZVOUS_ID', '')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id):
        raise ValueError('Set a fresh common RENDEZVOUS_ID on all eight pods')
    directory = (home or HOME)/'.rendezvous'/run_id/'r18_members'
    directory.mkdir(parents=True, exist_ok=True)
    tracked = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
    digest = hashlib.sha256()
    for name in sorted(filter(None, tracked)):
        path = ROOT/name
        if path.is_file():
            digest.update(name.encode() + b'\0' + path.read_bytes())
    record = dict(host=socket.gethostname(), source=digest.hexdigest())
    # Exclusive reservation prevents accidentally reusing an old job's directory.
    with (directory/f'{rank}.claim').open('x') as stream:
        stream.write(record['host'])
    temp = directory/f'{rank}.tmp'
    temp.write_text(json.dumps(record))
    temp.replace(directory/f'{rank}.json')
    deadline = time.monotonic() + 600
    while not all((directory/f'{i}.json').exists() for i in range(8)):
        if time.monotonic() > deadline:
            raise ValueError('Eight-node rendezvous timed out; submit a fresh job ID')
        time.sleep(2)
    members = [json.loads((directory/f'{i}.json').read_text()) for i in range(8)]
    if len({m['host'] for m in members}) != 8 or any(m['source'] != record['source'] for m in members):
        raise ValueError('Require eight distinct hostnames with identical tracked source')
    env['RDV_DIR'] = str(directory.parent)
    env['HARNESS_V6_QUOTA_HOSTS'] = ','.join(m['host'] for m in members[:6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ('check', 'probe', 'preflight', 'launch'):
        modes.add_argument('--'+mode, action='store_true')
    args = parser.parse_args()
    # Check before imports, rendezvous, Ray, or patient startup on EVERY node.
    gate = json.loads((HOME/'training_gate.json').read_text())
    if args.launch and not gate['formal_training_allowed']:
        raise ValueError('Formal R18 training is locked pending review; no services started')
    env = configure()
    summary = dict(nodes=8, train_nodes=6, patient_nodes=2, emotion_nodes=0,
                   train_gpus=48, patient_gpus=16, judge='qianfan/deepseek',
                   formal_training_allowed=gate['formal_training_allowed'])
    if args.probe or args.preflight or args.launch:
        rank, role = topology(env)
        summary.update(rank=rank, role=role)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.preflight or args.launch:
        preflight(env)
    if args.launch:
        rendezvous(env, rank)
        env.pop('R16_WANDB_ENV_FILE', None)  # settings already loaded and identity verified
        # Pin dispatch to the validated rank, bypass historical static IP fallback.
        env.update(ROLE=role, RANK=str(rank), WORLD_SIZE='8')
        os.execve('/bin/bash', ['bash', str(BOOTSTRAP)], env)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(str(exc))
