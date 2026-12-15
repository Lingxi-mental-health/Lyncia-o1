# Training (R19 → Lyncia-o1)

Training code for **Lyncia-o1**: the released checkpoint is **R19, curriculum stage C6,
update 199 (S199)**. The policy is Qwen3-Omni-30B-A3B, trained with GSPO against a live
simulated client over a six-stage curriculum, with DR Tulu rubric evolution in the second
half of C6.

See [`PROVENANCE.md`](PROVENANCE.md) for the exact source commits, what was rewritten for
publication, and which fingerprints were re-frozen.

## Layout

```text
training/
├── harness_rl/                 # training harness: environment, rewards, curriculum, launch
│   ├── r19_train.py            #   entry point (dry-run / check-launch / launch)
│   ├── r19_curriculum.py       #   C1–C6 schedule, difficulty quotas
│   ├── r19_rollout.py          #   recoverable rollout loaded into Relax via r19-difficulty.patch
│   ├── reward/                 #   group reward, admission, safety veto, patient outcome, DR Tulu
│   ├── rubric_evo/             #   DR Tulu rubric-evolution core
│   └── agent/relax_app.py      #   Relax agentic process contract
├── patient/                    # simulated client (patient_agent_v2_pro) and its minimal deps
├── rubrics/v7/                 # rubric library and judge calibration profile
├── prompts/                    # counselor / summary / profile templates
├── recipes/r19.json            # formal recipe (r19-train/11)
├── scripts/
│   ├── setup_relax.sh          # prepare the engine (submodule + patches)
│   ├── preflight_r19.py        # acceptance checks before a real launch
│   └── run_*.sh                # GSPO / SFT launch scripts
├── exp/                        # the three launcher script groups the harness references
├── patches/relax/              # engine patch + R19 hooks
├── third_party/Relax/          # submodule: github.com/redai-studio/Relax @ 4899b8f3
├── pyproject.toml / uv.lock
└── PROVENANCE.md
```

## Curriculum

| Stage | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| Updates (850 total) | 50 | 100 | 100 | 200 | 200 | 200 |
| Max turns per session | 12 | 12 | 24 | 24 → 36 | 36 → 45 | 45 |
| Save / validation interval | 50 | 25 | 25 | 25 | 25 | 25 |

- C1 starts from S6 SFT update 335; each later stage loads the previous stage's final
  checkpoint. The KL reference is the S6 weights for all six stages.
- LR `1e-6`, KL coefficient `0.005`, 24 groups × 8 trajectories (global batch 192), up to 30
  candidate groups per wave, prepare pool 24, CUDA graph on.
- DR Tulu is used only for C6 updates 101–200; updates 1–100 use the fixed reward. **S199 is
  the last update of C6.**

## Setup

```bash
# Set REPOSITORY_URL to the clone URL of this repository.
git clone --recurse-submodules "$REPOSITORY_URL" Lyncia-o1
cd Lyncia-o1/training

# 1. Harness environment (CPU is enough for checks)
uv sync --locked          # or: pip install -e '.[providers,service]'

# 2. Engine: pin Relax and apply the Lyncia-o1 patches
bash scripts/setup_relax.sh
# then install third_party/Relax into your GPU environment per its own README
```

`uv sync --locked` requires [uv](https://docs.astral.sh/uv/); `uv.lock` is committed.

## Offline check

```bash
python -m harness_rl.r19_train --dry-run              # resolved C1 configuration
python -m harness_rl.r19_train --stage C2 --load <C1-checkpoint-dir> --dry-run
```

The dry-run verifies the recipe, the frozen implementation fingerprints, the calibration
profile and the patient source fingerprint, then prints the stage environment. It needs no
GPU, no services and no keys.

## Real training

The launcher was built for a multi-node cluster on a shared filesystem. Paths in
`recipes/r19.json` use a neutral layout:

| Path | Contents |
|---|---|
| `/workspace/Lyncia-o1/training` | this directory |
| `/workspace/models` | `Qwen3-Omni-30B-A3B-Thinking`, `Qwen3.5-9B` |
| `/workspace/artifacts/r19_s6_sft_20261119/checkpoints` | S6 SFT checkpoint (update 335) |
| `/workspace/artifacts/r18-c6-inputs-4ebbc23/{train,val}/prompts.jsonl` | C6 inputs (with frozen prior-session summaries) |
| `/workspace/Lyncia-o1/training/exp/2026-09-17_gspo-qwen3omni-30b-r16/data/{train,val}.jsonl` | C1–C5 inputs |
| `/workspace/PsychEval/data` | PsychEval case corpus |
| `/workspace/relax_env/relax` | conda env prefix with the Relax GPU stack |

Either mount your storage at `/workspace` or edit the `deployment` block of the recipe.
The data files, the SFT checkpoint and the model weights are **not** in this repository.

Services and credentials:

| Variable | Purpose |
|---|---|
| `TRAIN_NODES`, `PATIENT_NODES` | Training and simulated-client node IPs (required by the launchers) |
| `HARNESS_PATIENT_ENDPOINTS` | OpenAI-compatible simulated-client servers (Qwen3.5-9B, temperature 0.8, thinking on) |
| `HARNESS_JUDGE_ENDPOINTS`, `DEEPSEEK_4_1_FLASH_MODEL_NAME`, `BAIDU_API_KEY` | Training judge (DeepSeek V4.1 Flash, temperature 0, thinking off), read from `HARNESS_V6_ENV_FILE` (default `training/.env`) |
| `HARNESS_CRISIS_API_URL` | Risk classifier service (RoBERTa); not released — default `http://127.0.0.1:3244/predict` |
| `LYNCIA_WANDB_ENTITY`, `LYNCIA_WANDB_USERNAME`, `WANDB_ENTITY` | Experiment tracking identity |

The formal recipe ships with `launch_allowed: false` and no acceptance receipt, as in the
original run. Run `scripts/preflight_r19.py` and the acceptance flow in
`harness_rl/r19_acceptance.py` on your own infrastructure to bind one, then:

```bash
python -m harness_rl.r19_train --stage C1 --check-launch
python -m harness_rl.r19_train --stage C1 --launch
```

## What is not here

- Training data, the S6 SFT checkpoint, and model weights (Lyncia-o1 weights are published
  on Hugging Face).
- The RoBERTa crisis classifier service.
- Experiment logs and incident-recovery scripts from the original run.
- Tests.
