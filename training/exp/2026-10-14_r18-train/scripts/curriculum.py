"""R18 configuration adapter; formal launch remains locked for review."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Mapping

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from harness_rl.reward import r18

HOME = Path(__file__).resolve().parents[1]


def configure_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build deployment settings without changing the process using this adapter."""
    env = dict(os.environ if environ is None else environ)
    run_home = env.get('R18_RUN_HOME')
    legacy_home = env.get('R16_RUN_HOME')
    if run_home and legacy_home and Path(run_home).resolve() != Path(legacy_home).resolve():
        raise ValueError('R18_RUN_HOME conflicts with legacy R16_RUN_HOME')
    run_home = run_home or legacy_home or str(HOME/'runs/formal')
    # The shared curriculum driver retains its historical internal key.
    env.update(R18_RUN_HOME=run_home, R16_RUN_HOME=run_home)
    env.update(HARNESS_R18='1', HARNESS_REWARD_MODE='r16_v5',
        HARNESS_R16_RUBRICS='v6', HARNESS_V6_BACKEND='qianfan',
        HARNESS_R16_EARLY_EMPATHY='0', HARNESS_R16_EARLY_EMOTION='1',
        HARNESS_R16_EARLY_RISK='1', R16_EARLY_STOP_ENABLED='0',
        HARNESS_EMOTION_SET='v2', HARNESS_RISK_REQUIRED='1',
        HARNESS_TERMINATION='1', HARNESS_PATIENT_PROMPT='psychagent',
        HARNESS_PATIENT_TRANSCRIPT='eval', HARNESS_JUDGE_SHARED_V6_QUOTA='1',
        R16_HOME=str(HOME), STAGES='C1 C2 C3 C4 C5 C6',
        R16_MODEL_PREFIX='r18', WANDB_RUN_GROUP='r18-review',
        SAVE_INTERVAL='25', EVAL_INTERVAL='25',
        R16_CUDA_GRAPH_REQUIRED='1')
    env.setdefault('SFT_CKPT', '/workspace/Counsel-o1/training/exp/2026-09-13_sft-qwen3omni-30b-r16-crisis-16k/checkpoints')
    env.setdefault('R16_RUN_HOME', str(HOME/'runs/formal'))
    env['HARNESS_DIR'] = str(ROOT)
    for key, split in [('PROMPT_DATA', 'train'), ('EVAL_PROMPT_DATA', 'val')]:
        env.setdefault(key, str(ROOT/'exp/2026-09-17_gspo-qwen3omni-30b-r16/data'/f'{split}.jsonl'))
    env.setdefault('R18_C6_TRAIN_DATA', str(HOME/'data/c6_train/prompts.jsonl'))
    env.setdefault('R18_C6_EVAL_DATA', str(HOME/'data/c6_val/prompts.jsonl'))
    return env


def configure():
    """Configure the standalone driver process; environment building stays pure."""
    os.environ.update(configure_environment())
    spec = importlib.util.spec_from_file_location('r18_formal_driver',
        ROOT/'exp/2026-09-17_gspo-qwen3omni-30b-r16/scripts/curriculum.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.CURRICULUM = r18.CURRICULUM
    driver.CONTRACT = {**driver.CONTRACT, 'version': r18.VERSION}
    original = driver.stage_env
    def stage_env(stage, home, load, steps):
        env = original(stage, home, load, steps)
        env['HARNESS_R18_ADMISSION_DIR'] = str(home/'admissions')
        if stage == 'C6':
            env['PROMPT_DATA'] = os.environ['R18_C6_TRAIN_DATA']
            env['EVAL_PROMPT_DATA'] = os.environ['R18_C6_EVAL_DATA']
        return env
    driver.stage_env = stage_env
    return driver


if __name__ == '__main__':
    if sys.argv[1:] != ['--dry-run']:
        gate = json.loads((HOME/'training_gate.json').read_text())
        if not gate['formal_training_allowed']:
            raise SystemExit('Formal R18 training is locked pending user review; use --dry-run.')
        for key in ('R16_RESTART_C3_FROM', 'R16_RESTART_C4_FROM', 'R16_RESTART_C5_FROM', 'R16_BENCHMARK_STEPS', 'R16_EXTEND_C7'):
            if os.environ.get(key):
                raise SystemExit(f'R18 fresh C1-C6 run rejects inherited {key}')
        driver = configure()
        for key in ('SFT_CKPT', 'PROMPT_DATA', 'EVAL_PROMPT_DATA', 'R18_C6_TRAIN_DATA', 'R18_C6_EVAL_DATA'):
            if not Path(os.environ[key]).exists():
                raise SystemExit(f'Missing reviewed deployment input: {key}')
        driver.main()
        raise SystemExit(0)
    configure().main()
