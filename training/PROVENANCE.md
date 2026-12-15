# Provenance of `training/`

This directory is the training code that produced the **Lyncia-o1** checkpoint:
**R19, curriculum stage C6, update 199 (S199)**, with DR Tulu rubric evolution
enabled for C6 updates 101–200.

## Source

| Item | Value |
|---|---|
| Training harness | internal repository `counselor_agent_harness_rl`, commit `d6bbc25` (branch `feat/r19-c6-s199-drtulu`, merged to main as `7cb9e678`) |
| Formal recipe | `recipes/r19.json` — version `r19-train/11`, updates C1–C6 = 50/100/100/200/200/200 (850 total), C1 initialized from S6 SFT update 335 |
| DR Tulu | `HARNESS_R19_DR_TULU=after-100` for formal C6 (`harness_rl/r19_train.py`), reward in `harness_rl/reward/r19_dr_tulu.py` and `harness_rl/rubric_evo/` |
| Simulated client | `patient/` — framework repository commit `5d3d29b`, factory `user.providers.patient_agent_v2_pro:create_environment` |
| Engine base | `third_party/Relax` → `https://github.com/redai-studio/Relax` at `4899b8f3a90489840a736897b4c341d87c6267cf` |
| Engine changes | `patches/relax/0001-lyncia-o1-engine.patch` — 17 internal commits squashed, `relax/` only |
| R19 engine hooks | `patches/relax/r19-difficulty.patch` + `r19-difficulty.json` (pre-image hashes) |

The checkpoint checks of this release were run offline:

- `patient/` reproduces the recipe's frozen `patient.source_sha256`
  (`7b0f31806577fba2d500095148e6ca8c0a336143479517a1a1e78f9bf1b143ab`) byte for byte.
- After `scripts/setup_relax.sh`, `third_party/Relax/relax/` is identical to the
  internal engine revision `4c29e77` except for the five files changed by
  `r19-difficulty.patch`.
- `python -m harness_rl.r19_train --dry-run` produces the same curriculum,
  parameters and stage environment as the source commit; the only differences
  are the filesystem locations, service endpoints and model identifiers listed
  below.

## What was changed for publication

Only deployment-specific values were rewritten. No curriculum, reward, admission,
optimizer or rollout logic was changed.

| Kind | Change |
|---|---|
| Filesystem paths | The authors' shared mount was rewritten to a neutral layout rooted at `/workspace` (see `README.md`). |
| Service endpoints | Cluster-internal hosts became `127.0.0.1`; node lists (`TRAIN_NODES`, `PATIENT_NODES`, `PATIENT_ENDPOINTS`) must now be supplied. |
| Judge model id | A private deployment id was replaced by the public name `deepseek-v4.1-flash`. |
| Experiment tracking | The W&B entity/username checks read `LYNCIA_WANDB_ENTITY` / `LYNCIA_WANDB_USERNAME` instead of a personal account. |
| Removed | Cluster-ops scripts, one-off incident-recovery scripts, experiment logs, internal design notes, the `annotation/` package and tests. Only the three launcher script groups the code references remain under `exp/`. |

### Re-frozen fingerprints

The harness refuses to start when its own source differs from fingerprints
frozen into the recipe. Because the rewrites above touch fingerprinted files,
two fingerprints were re-frozen against this public tree:

| Fingerprint | Original run | This release |
|---|---|---|
| `recipes/r19*.json` → `patient_reward.implementation_sha256` | `0d1687dbc629b73d…` | `567a5e4aded09ecf…` |
| `rubrics/v7/calibration_profile.json` → `harness_rl/reward/r19_dispatch.py` | `4a9121fb638a…` | `2062e9cacc7f…` |

The two historical baseline calibration profiles
(`calibration_profile_12_reference_baseline.json`,
`calibration_profile_4_item_baseline.json`) keep their original hashes: they
record earlier calibrations and are not used by the R19 recipes.

## Known gaps

- **Engine patch revision.** The engine directory on the training cluster
  carried an earlier revision of `r19-difficulty.patch` (sha256 `e0eee48d…`,
  overlap refill). This release ships the revision in `d6bbc25` (sha256
  `c71700a8…`), which adds deterministic refill prioritization. The formal run
  assembled its engine from a provider manifest at launch time; which revision
  the S199 job used has not been confirmed from the job's own manifest.
- **Launch gate.** `recipes/r19.json` ships with `launch_allowed: false` and
  `acceptance_receipt: null`, exactly as in the source commit. A real launch
  needs your own acceptance run (`scripts/preflight_r19.py`,
  `harness_rl/r19_acceptance.py`) to bind a receipt.
- **Not included:** training and validation inputs, the S6 SFT checkpoint, the
  RoBERTa crisis classifier service (expected at `HARNESS_CRISIS_API_URL`), and
  the judge/patient model deployments.
