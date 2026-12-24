# Training (R19 → Lyncia-o1)

Training code for **Lyncia-o1**: the released checkpoint is **R19, curriculum stage C6,
update 199 (S199)**. The policy is Qwen3-Omni-30B-A3B, trained with GSPO against a live
simulated client over a six-stage curriculum, with DR Tulu rubric evolution in the second
half of C6.

See [`PROVENANCE.md`](PROVENANCE.md) for release changes and limitations and [THIRD_PARTY.md](THIRD_PARTY.md) for attribution.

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

## Offline setup

The release and its Python packages exclude the v1–v7 rubric bundle. To run R19,
the offline smoke test or the full training test suite, supply an authorized copy
matching the recipe at `training/rubrics/` in your local checkout. Keep the original
directory structure, including shared rules, prompts and the v7 calibration profile.
The editable install reads these files from the checkout. Keep them out of Git.
Without the bundle, R19 stops before launch. The original fingerprint checks still apply.

Run these commands in `training/` from a Git checkout with Python 3.11 and uv.
No credentials are needed. The first sync downloads the locked dependencies.

```bash
uv sync --locked --extra providers --extra dev
source .venv/bin/activate
python -m harness_rl.r19_train --dry-run
python scripts/smoke_offline.py
python -m pytest -q tests
```

A dry-run resolves the stage, validates the recipe, rubric and reward implementation,
and prints the environment. Actual patient source verification runs in the deployment check.
The original recipe retains its data hashes and archived acceptance requirements.
Use the separate local workflow below for new training.

## Prepare Relax

```bash
bash scripts/setup_relax.sh
TEST_RELAX_DIR="$PWD/.runtime/Relax" python -m pytest -q tests
```

The script initializes the public submodule when necessary, clones its pinned commit
into `.runtime/Relax`, applies two patches and verifies the resulting Git tree and
`r19-provider.json`. Set `RELAX_SOURCE` to an existing pinned checkout to work offline.
Set `RELAX_DIR` to change the output and set `engine_root` to the same directory.
Repeated runs verify the existing output. Use a fresh output directory for a new version.
Keep build products and logs outside the verified engine. Install the GPU dependencies
in a separate environment using the upstream instructions. The launcher loads the
verified source through `PYTHONPATH`. Set `MEGATRON` to the Megatron-LM checkout.

The integration test uses the real patched engine files and a simulated Ray CLI.
It does not start a cluster or contact a judge.

## Prepare local data

Copy the deployment map, then edit its absolute paths for the shared filesystem.
The following command sets the engine and state locations for this checkout.

```bash
python - <<'PY'
from pathlib import Path
import json
paths = json.loads(Path("recipes/r19.json").read_text())["deployment"]
paths.update(engine_root=str(Path(".runtime/Relax").resolve()),
             state_root=str(Path("artifacts").resolve()))
with open("paths.local.json", "x") as f:
    json.dump(paths, f, indent=2)
PY
```

| Path | Expected input |
|---|---|
| `train_data`, `eval_data` | Nonempty C1–C5 JSONL files. Each row contains chat `messages` and `metadata.state_ref`. |
| `c6_train_data`, `c6_eval_data` | Same format plus an absolute `metadata.r18_history_ref` and the file's hex SHA-256 in `metadata.r18_history_sha256`. |
| `state_root` | Root of relative state paths. See [CourseState](harness_rl/orchestra/schemas.py) for the schema. |
| `psycheval_data` | Case files, for example `cbt/1.json` for case `cbt_1`. |
| `sft_checkpoint` | S6 root containing `iter_0000335/` and `latest_checkpointed_iteration.txt` with value 335. |
| `engine_root`, `environment_prefix` | Verified Relax directory and GPU Python environment prefix. |
| `model_root` | Base policy and simulated client model directories. |
| `output_root` | New run directory shared across nodes. Each stage writes to its own subdirectory. |

Example row for structural checks only

```json
{"messages":[{"role":"user","content":"你好"}],"metadata":{"state_ref":"cbt_1/s1.json"}}
```

C6 starts at session 2 or later. [prepare_history](harness_rl/r18_history.py)
freezes the preceding summaries, goals and homework from the same state.
[The tests](tests/test_release.py) build minimal synthetic states and histories.
Use complete cases, valid messages and enough examples for curriculum sampling in a real run.

```bash
python -m harness_rl.r19_local --paths paths.local.json --output run.local.json
python -m harness_rl.r19_train --config run.local.json --dry-run
```

The generator checks all four files and writes their hashes into a new recipe.
It refuses to overwrite existing files. Keep that recipe unchanged across stages.
To change the classifier URL, set the top-level `crisis_api_url` in the new recipe
before the first launch. The default is `http://127.0.0.1:3244/predict`.

## Services and launch

The reference deployment uses a pre-existing 48-GPU policy Ray cluster and separate
patient servers. Use private interfaces and restrict network access to trusted nodes.
The Ray dashboard defaults to loopback. The optional patient launcher runs in the
foreground and accepts `SGLANG_HOST`, `PATIENT_PORT`, `PATIENT_MODEL`,
`RELAX_ENV_PREFIX` and `PATIENT_LOG_DIR`. Stop only the processes you started.

Copy [.env.example](.env.example) to `training/.env`, restrict permissions and fill
in the credentials. The judge receives synthetic dialogue and scoring instructions.
The default endpoint is Baidu Qianfan. Set `QIANFAN_BASE_URL` in the shared file
to a trusted compatible HTTPS endpoint or local loopback HTTP endpoint.
The model must match the selected calibration profile. For a different judge,
use a separately validated profile with matching model and response identifiers.
The RoBERTa crisis classifier, model weights, data and live deployments are not included.

Export these settings on the submitting host, replacing the example hostnames.

```bash
export HARNESS_V6_ENV_FILE="$PWD/.env"
export HARNESS_PATIENT_ENDPOINTS="http://patient-host:30001/v1"
export HARNESS_V6_QUOTA_HOSTS="worker-1,worker-2,worker-3,worker-4,worker-5,worker-6"
export HARNESS_V6_QUOTA_DIR="/dev/shm"
export WANDB_MODE=disabled
python -m harness_rl.r19_train --config run.local.json --stage C1 --check-launch
```

The quota hostnames must match the names returned by `socket.gethostname()` on
all calling workers. For W&B, provision credentials privately on the workers,
set `WANDB_ENTITY` and unset `WANDB_MODE`. Avoid credentials in command arguments.

The check validates the local files, patient provider, engine identity, checkpoint
layout and configuration. It does not test service connectivity or GPU availability.
After independently testing those resources, explicitly submit the stage.

```bash
python -m harness_rl.r19_train --config run.local.json --stage C1 --launch
```

For C2–C6 pass `--load /absolute/output_root/C1/checkpoints` with the immediately
preceding stage substituted. A same-stage resume requires the original journal,
the stage's own checkpoint directory and `--resume-update` with its saved zero-based ID.
The historical handoff scripts in `exp/` are separate from this workflow.

## Training security

Use loopback for local SGLang services. For multi-node jobs, use the node's
RFC 1918 IPv4 address and firewall all HTTP and distributed ports to the
training nodes only (C7 uses 30001–30008 and 31001–31008). Do not publish
ports, expose a proxy or forward traffic from untrusted networks. These
helpers do not authenticate clients.

Replay uses restricted tensor loading. For native refill review, use only
your own trusted local training outputs. Native objects can execute code.
For each of the two reviewed steps, supply the producer's SHA-256 digests
through the trusted launch environment, for example
`R19_TRUSTED_COMMON_SHA256_200` for `iter_0000200/common.pt` and
`R19_TRUSTED_METADATA_SHA256_200` for `iter_0000200/.metadata`.
Replace 200 with the actual step number. Keep these values independently
at creation time. Never derive trust from a downloaded checkpoint, its
receipt or scripts bundled with it. Use absolute paths without symlinks
and owner-controlled files without group or other write permissions.
Missing digests stop review before deserialization.

Rebuild the isolated Relax provider in a fresh output directory for the
updated dataset loader. Legacy replay or dataset files requiring arbitrary
Python objects will fail restricted loading. Do not disable the restriction.
