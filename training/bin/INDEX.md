# Command index

Source inventory: 2026-10-28, base `b692b96`; current uncommitted refactor. This index preserves existing command names and imports. Inclusion is not execution certification. Start with [current development guidance](../docs/guides/development.md), [working agreement](../AGENTS.md) and [review ledger](../docs/changes/core/2026-10-28-ai-native-refactor/review-resolution.md).

## Supported verification entrypoints

Run from the repository root after `uv sync --frozen --extra dev --extra service --extra annotation --extra providers`:

| Command | Purpose and evidence boundary |
|---|---|
| `uv run python scripts/check_quality.py` | L0 architecture, guide consistency, scoped lint/format and strict typing; see its explicit maintained list. |
| `uv run python -m pytest tests -q` | L1 offline suite; collect skip reasons separately. Optional external corpus/engine skips are not acceptance. |
| `uv run python scripts/smoke_offline.py` | L1 deterministic synthetic episode, no API key or live model. |
| `uv run python scripts/check_external_parity.py --eval-repo /absolute/path/to/PsychAgent` | Strict externally provisioned template/source parity: missing assets or any selected skip fail. No live inference implied. |
| `uv run python scripts/settings_inventory.py` | Inventory registered and remaining environment reads; inspect parser for output options. |
| `uv run python scripts/aggregate_metrics.py artifacts/episodes/metrics/train artifacts/episodes/train.jsonl` | Rebuild legacy JSONL view from atomically published metric shards; preserves source records. |

## Operational boundaries

- `bin/serve_harness.py` starts the legacy service; use explicit endpoint and `HARNESS_PRODUCT_SECRET`. Default bind is loopback. It stores restricted course data. See [service migration](../docs/guides/development.md#服务状态与身份迁移) before opening access or rolling back.
- `bin/smoke_episode.py`, `smoke_r13_patient.py`, evaluation/generation/relabel/probe commands may call external services, require data/model assets, or incur costs. They are not substitutes for the offline smoke. `--help` is not assumed side-effect-free for old scripts; read source first.
- Build/conversion/scoring tools generally consume local assets and write output; inspect the individual parser, file paths and model requirements. A name containing `offline` does not guarantee no optional model loading or network download.
- Shell launch/watch/hold utilities require the owning cluster environment. They were not executed as part of local L0/L1 acceptance. Do not add global `set -e` to best-effort polling scripts without reviewing intended failure handling.
- `emotion_gold_v1/` is a versioned research preparation/review pipeline. Local source presence does not establish corpus availability, authorization or a successful generation/review run. Preserve its staged outputs and owning experiment provenance.
- Manual closure probes remain at [tests/run_closure_probe.py](../tests/run_closure_probe.py) and [tests/closure_probe_cases.py](../tests/closure_probe_cases.py) for compatibility; they are not mandatory offline pytest acceptance.

## Complete tracked command inventory

Descriptions below come from source docstrings/comments and describe intent, not a claim that every command was run. Inspect the linked implementation and any owning experiment before dispatching network, filesystem or GPU work.

### Service / cluster operations

| Entry | Source-stated purpose |
|---|---|
| [gpu_placeholder.py](gpu_placeholder.py) | Hold one GPU (memory + a trickle of compute) so an idle card isn't reclaimed. |
| [hold_gpus.sh](hold_gpus.sh) | Free the cluster's GPUs, then squat on all 64 of them so a sibling container |
| [launch_empathy_eval_judges.sh](launch_empathy_eval_judges.sh) | Source entrypoint; inspect argument parser and owning experiment before use. |
| [serve_harness.py](serve_harness.py) | Serve the harness API (harness_rl/service/app.py). |
| [wandb_config_env.py](wandb_config_env.py) | Read literal W&B settings from a dotenv file for a shell launcher. |
| [watch_training_liveness.sh](watch_training_liveness.sh) | Liveness watchdog for a GSPO run — the gap that cost r10 two phases. |

### Data / assets / model conversion

| Entry | Source-stated purpose |
|---|---|
| [bench_build.py](bench_build.py) | 外部 benchmark → 推理输入包（val 格式 jsonl + 行序对齐的侧车 meta）。 |
| [bench_fetch.py](bench_fetch.py) | benchmark 原始数据下载/落地（**在有 GPU 的远端机器上跑**，本地不要下全量）。 |
| [build_course_states.py](build_course_states.py) | Build per-(case, session_index) course-state files for session-slice RL. |
| [build_emotion_sft.py](build_emotion_sft.py) | 情绪识别 SFT 数据集构建：归并好的老师标签 -> chat messages JSONL。 |
| [build_emotion_tts_relax.py](build_emotion_tts_relax.py) | Build Relax multimodal rows from emotion gold rows plus TTS audio files. |
| [build_prompts.py](build_prompts.py) | Source entrypoint; inspect argument parser and owning experiment before use. |
| [build_prompts_v1.py](build_prompts_v1.py) | Emit the v1 (session-slice) RL prompt pool from precomputed course states. |
| [build_psycheval_rubrics.py](build_psycheval_rubrics.py) | Generate rubrics v4 item data from the EVAL repo's own scoring prompts. |
| [build_rubrics_v6.py](build_rubrics_v6.py) | Build an opt-in, source-anchored v6 rubric package; never change live defaults. |
| [build_seed_cbt.py](build_seed_cbt.py) | Source entrypoint; inspect argument parser and owning experiment before use. |
| [build_seed_rest.py](build_seed_rest.py) | same output file as cbt: .done sidecar skips finished cases, vocab accumulates |
| [build_seed_v3.py](build_seed_v3.py) | Build the sft-r3 seed (v3): closing signals + eval-aligned context. |
| [build_sft_dataset.py](build_sft_dataset.py) | WP5: export the PsychEval seed into a trainable SFT dataset. |
| [build_sft_relax.py](build_sft_relax.py) | Render the SFT dataset into Relax SFT format (instruction/output). |
| [build_skill_map.py](build_skill_map.py) | WP1 deliverable: map PsychEval atomic skill IDs -> CBT_TOOLBOX closed set. |
| [build_skill_shortlists.py](build_skill_shortlists.py) | Precompute per-(modality, stage) skill shortlists from the eval library. |
| [convert_relax_lora_to_peft.py](convert_relax_lora_to_peft.py) | Convert a legacy Relax LoRA export into a standard HF-PEFT directory. |
| [merge_emotion_lora.py](merge_emotion_lora.py) | Merge the validated emotion-SFT PEFT adapter into a standalone HF model. |
| [merge_emotion_votes.py](merge_emotion_votes.py) | 把 Flash / Terra / Sol 三票归并为 labels_final.jsonl。 |
| [package_sft.py](package_sft.py) | WP5 prep: package the PsychEval seed into SFT-ready datasets. |
| [sync_ours_templates.py](sync_ours_templates.py) | Build + sync the shared counselor system templates (train/eval parity). |
| [validate_peft_adapter.py](validate_peft_adapter.py) | Load a PEFT adapter through the public API and verify its LoRA-B weights. |

### Analysis / scoring / reporting

| Entry | Source-stated purpose |
|---|---|
| [analyze_r16_empathy_rollouts.py](analyze_r16_empathy_rollouts.py) | Freeze accepted C3/C4 candidate groups, rescore B, and report reward separation. |
| [analyze_r16_tail.py](analyze_r16_tail.py) | 汇总一个训练运行的 AgenticTail 日志；不读取 prompt，不调用模型。 |
| [bench_score.py](bench_score.py) | benchmark 预测打分 → markdown + json 报告。 |
| [document_rubrics_v6.py](document_rubrics_v6.py) | Render v6.1 canonical judging and benchmark reporting into Markdown. |
| [episode_stats.py](episode_stats.py) | WP4 acceptance stats from the episode metrics sink. |
| [normalize_quick5x10_emotion.py](normalize_quick5x10_emotion.py) | Losslessly normalize rollout formatting for emotion-only evaluation. |
| [plot_val_curves.py](plot_val_curves.py) | Plot validation-set (sample pool) metric curves from the eval sink. |
| [plot_val_curves_omni.py](plot_val_curves_omni.py) | Plot validation-set metric curves for the Qwen3-Omni GSPO run. |
| [score_emotion_audio_predictions.py](score_emotion_audio_predictions.py) | Score offline Omni predictions and produce auditable slices/report. |
| [score_quick5x10_emotion.py](score_quick5x10_emotion.py) | Build Emotion-SFT inputs from PsychAgent rollouts and score r15 emotions. |
| [seed_v3_stats.py](seed_v3_stats.py) | Gate check for the v3 seed before SFT export. |
| [summarize_rollout_format.py](summarize_rollout_format.py) | Summarize raw and execution-view formatting in rollout session JSONs. |

### Evaluation / generation / probes

| Entry | Source-stated purpose |
|---|---|
| [compare_r17_judges.py](compare_r17_judges.py) | Freeze accepted R17 C3 groups and rescore through the production judge path. |
| [eval_checkpoints_offline.py](eval_checkpoints_offline.py) | 离线逐-checkpoint val 推理(不用 Relax 训练期 predict / 不碰 SGLang)。 |
| [eval_emotion_openai.py](eval_emotion_openai.py) | Label Emotion-SFT JSONL through an OpenAI-compatible served checkpoint. |
| [eval_emotion_qianfan.py](eval_emotion_qianfan.py) | Evaluate a Qianfan chat model on the held-out emotion gold set. |
| [eval_emotion_remote.py](eval_emotion_remote.py) | Evaluate a remote OpenAI-compatible model on the emotion gold set. |
| [eval_emotion_sft.py](eval_emotion_sft.py) | Evaluate a base or HF-PEFT emotion model on the held-out gold JSONL. |
| [generate_emotion_gold_tts.py](generate_emotion_gold_tts.py) | Generate Doubao Seed-TTS 2.0 audio for the emotion gold set. |
| [generate_emotion_gold_tts_v2.py](generate_emotion_gold_tts_v2.py) | Build emotion gold TTS v2, replacing rejected voices with approved ones. |
| [generate_emotion_train_tts.py](generate_emotion_train_tts.py) | Select and synthesize a stratified 1,200-row emotion SFT audio set. |
| [probe_d1_cot.py](probe_d1_cot.py) | 探针：能不能用底座自己的思维链给 D1（语音情绪）补 CoT，且不编造。 |
| [relabel_sft_r14_emotion.py](relabel_sft_r14_emotion.py) | Relabel state-backed SFT-r3 rows with r14 multi-label emotions. |
| [run_harness_emotion_eval.py](run_harness_emotion_eval.py) | Quick5x10 rollout using the unchanged RL episode loop. |
| [run_psychagent_emotion_eval.py](run_psychagent_emotion_eval.py) | Run PsychAgent with the compatibility fixes required by emotion eval. |
| [smoke_emotion_tts_voices.py](smoke_emotion_tts_voices.py) | Generate comparable negative-emotion samples for candidate Seed-TTS voices. |
| [smoke_episode.py](smoke_episode.py) | End-to-end smoke: qianfan plays BOTH policy and patient (no GPU needed). |
| [smoke_r13_patient.py](smoke_r13_patient.py) | r13 acceptance smoke #1: one full episode on the new patient path. |

### Emotion-gold research pipeline

| Entry | Source-stated purpose |
|---|---|
| [emotion_gold_v1/adapt_emotion_gold_v1.py](emotion_gold_v1/adapt_emotion_gold_v1.py) | Generate controlled adaptations for emotion-gold-v1 quota slots. |
| [emotion_gold_v1/build_emotion_gold_v1_adapted_difficulty_plan.py](emotion_gold_v1/build_emotion_gold_v1_adapted_difficulty_plan.py) | Build the 720-row adapted plan with balanced difficulty and dialogue form. |
| [emotion_gold_v1/build_emotion_gold_v1_adapted_plan.py](emotion_gold_v1/build_emotion_gold_v1_adapted_plan.py) | Build the full adapted-data execution plan while preserving approved pilot styles. |
| [emotion_gold_v1/build_emotion_gold_v1_gap_plan.py](emotion_gold_v1/build_emotion_gold_v1_gap_plan.py) | Assign independent raw candidates to final demographic quota slots. |
| [emotion_gold_v1/build_emotion_gold_v1_grounded_plan.py](emotion_gold_v1/build_emotion_gold_v1_grounded_plan.py) | Build exact post-review quota gaps and match them to unused real backgrounds. |
| [emotion_gold_v1/build_emotion_gold_v1_plan.py](emotion_gold_v1/build_emotion_gold_v1_plan.py) | Build the deterministic 1,500-slot plan for emotion gold set v1. |
| [emotion_gold_v1/classify_emotion_gold_v1_grounded_disposition.py](emotion_gold_v1/classify_emotion_gold_v1_grounded_disposition.py) | Classify grounded candidates after independent review without mutating candidates. |
| [emotion_gold_v1/classify_emotion_gold_v1_scenarios.py](emotion_gold_v1/classify_emotion_gold_v1_scenarios.py) | Resumable scenario classification for the consolidated v1 source pool. |
| [emotion_gold_v1/consolidate_emotion_gold_v1_raw_pool.py](emotion_gold_v1/consolidate_emotion_gold_v1_raw_pool.py) | Consolidate automatic and Codex-reviewed raw candidates into one pool. |
| [emotion_gold_v1/extract_emotion_gold_v1_event_cards.py](emotion_gold_v1/extract_emotion_gold_v1_event_cards.py) | Extract neutral event cards from grounded-generation source evidence. |
| [emotion_gold_v1/generate_emotion_gold_v1_audio.py](emotion_gold_v1/generate_emotion_gold_v1_audio.py) | Generate a reproducible Seed Audio 1.0 listening pilot without preset voices. |
| [emotion_gold_v1/generate_emotion_gold_v1_repair.py](emotion_gold_v1/generate_emotion_gold_v1_repair.py) | Generate demographic repairs with Sol. |
| [emotion_gold_v1/generate_emotion_gold_v1_tts_smoke.py](emotion_gold_v1/generate_emotion_gold_v1_tts_smoke.py) | Pilot or full gold generation using approved voices and Seed TTS 2.0. |
| [emotion_gold_v1/inventory_emotion_gold_v1_background_seeds.py](emotion_gold_v1/inventory_emotion_gold_v1_background_seeds.py) | Inventory unused dialogue-level backgrounds as grounded-generation seeds. |
| [emotion_gold_v1/inventory_emotion_gold_v1_sources.py](emotion_gold_v1/inventory_emotion_gold_v1_sources.py) | Inventory raw utterances for emotion-gold-v1 candidate discovery. |
| [emotion_gold_v1/materialize_emotion_gold_v1_adapted.py](emotion_gold_v1/materialize_emotion_gold_v1_adapted.py) | Merge generated adaptations and independent reviews into candidate records. |
| [emotion_gold_v1/materialize_emotion_gold_v1_after_combined_review.py](emotion_gold_v1/materialize_emotion_gold_v1_after_combined_review.py) | Materialize reviewed direct slots while preserving the 127 locked candidates. |
| [emotion_gold_v1/materialize_emotion_gold_v1_demographic_repairs.py](emotion_gold_v1/materialize_emotion_gold_v1_demographic_repairs.py) | Apply 82 independently accepted repairs into a new 1,500-row candidate artifact. |
| [emotion_gold_v1/materialize_emotion_gold_v1_direct.py](emotion_gold_v1/materialize_emotion_gold_v1_direct.py) | Materialize direct quota assignments into the canonical gold-v1 candidate schema. |
| [emotion_gold_v1/materialize_emotion_gold_v1_final.py](emotion_gold_v1/materialize_emotion_gold_v1_final.py) | Materialize the final 1,500-row emotion gold set and release QA artifacts. |
| [emotion_gold_v1/materialize_emotion_gold_v1_full_candidates.py](emotion_gold_v1/materialize_emotion_gold_v1_full_candidates.py) | Materialize and merge the 1,500-row emotion-gold-v1 candidate set. |
| [emotion_gold_v1/merge_emotion_gold_v1_combined.py](emotion_gold_v1/merge_emotion_gold_v1_combined.py) | Merge combined blind reviews field-by-field without forcing unresolved votes. |
| [emotion_gold_v1/merge_emotion_gold_v1_votes.py](emotion_gold_v1/merge_emotion_gold_v1_votes.py) | Merge v1 relabel votes into accepted candidates and a human-review queue. |
| [emotion_gold_v1/migrate_emotion_gold_v1_u18_plan.py](emotion_gold_v1/migrate_emotion_gold_v1_u18_plan.py) | Build the official U18-aware gap plan around locked completed candidates. |
| [emotion_gold_v1/prepare_emotion_gold_v1_event_card_generation.py](emotion_gold_v1/prepare_emotion_gold_v1_event_card_generation.py) | Join target slots with neutral event cards for dialogue generation. |
| [emotion_gold_v1/prepare_emotion_gold_v1_repair_full.py](emotion_gold_v1/prepare_emotion_gold_v1_repair_full.py) | Prepare all 82 non-pass demographic/life-stage cases for repair. |
| [emotion_gold_v1/prescreen_emotion_gold_v1_expansion.py](emotion_gold_v1/prescreen_emotion_gold_v1_expansion.py) | Locally prescreen and stratify expanded raw candidates before model labeling. |
| [emotion_gold_v1/rebuild_emotion_gold_v1_gap_after_review.py](emotion_gold_v1/rebuild_emotion_gold_v1_gap_after_review.py) | Rebuild the quota plan using locked work plus strictly accepted combined reviews. |
| [emotion_gold_v1/relabel_emotion_gold_v1.py](emotion_gold_v1/relabel_emotion_gold_v1.py) | Blind, resumable single-label voting for emotion-gold-v1 pilot sources. |
| [emotion_gold_v1/review_emotion_gold_v1_adapted.py](emotion_gold_v1/review_emotion_gold_v1_adapted.py) | Independent model review for adapted emotion-gold-v1 candidates. |
| [emotion_gold_v1/review_emotion_gold_v1_adapted_demographics.py](emotion_gold_v1/review_emotion_gold_v1_adapted_demographics.py) | Source-aware demographic review for the 748 adapted candidates. |
| [emotion_gold_v1/review_emotion_gold_v1_grounded.py](emotion_gold_v1/review_emotion_gold_v1_grounded.py) | Independent Gemini review for source-grounded emotion-gold-v1 candidates. |
| [emotion_gold_v1/review_emotion_gold_v1_raw_mandatory.py](emotion_gold_v1/review_emotion_gold_v1_raw_mandatory.py) | Recorded Codex review for all raw-pool numbness/disgust candidates. |
| [emotion_gold_v1/review_emotion_gold_v1_raw_remaining.py](emotion_gold_v1/review_emotion_gold_v1_raw_remaining.py) | Conservative Codex review for non-mandatory raw boundary candidates. |
| [emotion_gold_v1/review_emotion_gold_v1_repair.py](emotion_gold_v1/review_emotion_gold_v1_repair.py) | Independent Gemini review of repaired samples. |
| [emotion_gold_v1/sample_emotion_gold_v1_adapted.py](emotion_gold_v1/sample_emotion_gold_v1_adapted.py) | Select a deterministic, demographically varied adapted-data pilot. |
| [emotion_gold_v1/sample_emotion_gold_v1_adapted_batch.py](emotion_gold_v1/sample_emotion_gold_v1_adapted_batch.py) | Select a balanced generation batch from the remaining adapted plan. |
| [emotion_gold_v1/sample_emotion_gold_v1_raw_candidates.py](emotion_gold_v1/sample_emotion_gold_v1_raw_candidates.py) | High-recall sampling directly from raw Psy-Insight/PsychEval/SMILE corpora. |
| [emotion_gold_v1/sample_emotion_gold_v1_u18_open.py](emotion_gold_v1/sample_emotion_gold_v1_u18_open.py) | Open-recall one usable seeker turn per remaining explicit 13-17 dialogue. |
| [emotion_gold_v1/screen_emotion_gold_v1_combined.py](emotion_gold_v1/screen_emotion_gold_v1_combined.py) | Blind Gemini screening for emotion, explicit demographics, and dual scenarios. |
| [emotion_gold_v1/validate_emotion_gold_v1_tts.py](emotion_gold_v1/validate_emotion_gold_v1_tts.py) | Validate full audio release against source gold and decode every file. |

Inventory: 97 tracked Python/shell commands. Regenerate this list from `git ls-files bin` when adding/removing an entrypoint; do not move historical scripts merely to change a count.
