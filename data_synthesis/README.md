# Data synthesis

Code that turns client profiles into supervision data: a counselor agent conducts
a multi-session course with a simulated client, the course is converted into the
evaluation/ SFT format, and the resulting records are checked, scored, and
assembled into SFT and preference pairs.

| Directory | Responsibility |
|---|---|
| `omni_bridge/` | Bridge between a synthesis run and the evaluator: convert `result.json` into per-session transcripts, naturalize, voicify, evaluate |
| `sft_postprocess/` | SFT/DPO assembly: input validation, native scoring (`scoring/`), preference-pair construction (`preference_*.py`), auditing, inventory |
| `recipes/` | Declarative JSON recipes: which models, which schools, how many samples per school, which seed |

## omni_bridge

```bash
# Score an existing synthesis result
python -m data_synthesis.omni_bridge eval \
  --result <result.json> \
  --model "$EVAL_MODEL" \
  --metrics WAI,Crisis

# End-to-end: synthesize, convert, evaluate
python -m data_synthesis.omni_bridge run --name t1 --model "$COUNSELOR_MODEL" \
  -- --profile <profile_id> --max-turns 20 --cbt-url "$COUNSELOR_BASE_URL"
```

`--model` takes either `vendor/model` (an HTTP gateway) or `model@host:port`
(a local OpenAI-compatible server). Conversation generation itself runs in the
counselor/patient service environments, not in this package.

Install: `pip install -r omni_bridge/requirements.txt`.

## sft_postprocess

```bash
python -m data_synthesis.sft_postprocess --config config.json --output runs/<run-id>/inventory
```

See `sft_postprocess/README.md` and `sft_postprocess/config.example.json`. The
scoring path is opt-in and separately documented in `sft_postprocess/scoring/`;
missing labels are reported as missing, never imputed as zero.

## recipes

Recipes describe a synthesis or preference-generation job. All filesystem
locations appear as `${...}` placeholders; fill them from the environment
before use. Example (`five_school_dpo_fixed200.json`): five therapeutic schools,
200 samples each, seed `20261026`.

## What is not here

Raw transcripts, tokenized datasets, and run artifacts are not part of this
repository. `runs/` is git-ignored.
