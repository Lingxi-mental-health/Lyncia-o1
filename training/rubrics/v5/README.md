# R16 v5 reward assets

`capabilities.json` defines stage-gated behavior anchors. `scoring_contract.json` defines normalization and error handling. `curriculum.json` is the authoritative C1–C7 budget. Old v1–v4 assets remain reproducible.

Since `r16-v5.4-empathy`, the 11 U behavior items are replaced by `empathy_f_v0.4.txt`: six target replies per request, each paired with its preceding patient input and prior context. The judge returns s=0/0.5/1, d=0/1 (d=1 requires s=1), and y=0/1 at every s. B is the turn-weighted mean of `(0.9*s+0.1*d)*(1-y)`; invalid or isolated replies contribute zero, the unpaired opening is excluded, and no opportunities gives B=0. U still averages B with the existing emotion and risk means when available. The remaining capability catalog has 51 items. Source mapping CSVs retain historical provenance; `coverage.json` explicitly marks retired U mappings. See [the formula and implementation review](../../docs/reward/r16-empathy-v0.4.md).

- `risk_labels.json`: S4's 11-label protocol; neutral is exclusive. Current/historical self-harm labels retain the S4 definitions, requiring calibration rather than silent renaming.
- `readability_*.txt`, `skill_consistency_system.txt`: byte-preserving migration of the existing prompt constants; shared with the old scorer to avoid parallel drifting copies.
- `sources/`: frozen actual evaluation prompts/code with file hashes, including all 71 Lyncia redlines. Safety uses the 71 source checklist entries and a structured v5 analytical evidence response contract; it is not claimed numerically equivalent to Lyncia's original judge.
- `psycheval_item_mapping.csv`: 196 source items mapped to train capabilities. The old repeated-evidence a/b construction is not rewarded twice.
- `lyncia_v5_mapping.csv`: 86 detailed source items plus explicit unobservable cases. `coverage.json` accounts for all 14 registered metrics, including independent patient-side holdouts.
- No modified evaluator formula is used to claim benchmark improvement. New train anchors require empirical calibration; file/schema tests cannot establish clinical scoring accuracy.

Positive findings require nonempty analytical explanations; paraphrases and reasoning are accepted. There is no verbatim quote, segment-ID, role, or citation-scope hard gate. The judge must still distinguish counselor from patient behavior and assess current-turn appropriateness against the supplied target; the program does not perform a second semantic-consistency judgment. Missing behavior can be absent without fabricated evidence. Conditional NA remains an LLM judgment, is logged, and needs offline audit. Infrastructure failures reject the complete GSPO group using the configured Relax dynamic filter.

P gates a normalized geometric mean of enabled Q/U/T/O/L. Q also checks minimal communicative value, so empty generic brevity is not automatically full credit. Each factor's raw score is logged; epsilon=0.1 and veto=-1 are explicit engineering defaults. Patient risk itself never triggers the counselor misconduct veto.

For C6/C7, L is added only after consecutive policy-generated sessions; injected annotation history alone cannot earn L. Goals and therapy stage stay fixed over each short course so a summarizer cannot rewrite the success criterion. This first implementation measures course progress; it does not claim completion of an entire therapeutic course.
