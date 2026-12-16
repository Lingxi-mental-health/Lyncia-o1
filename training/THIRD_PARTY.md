# Training dependencies and attribution

[Relax](https://github.com/redai-studio/Relax) is pinned to
`4899b8f3a90489840a736897b4c341d87c6267cf`. Its upstream code is covered by
[Apache License 2.0](patches/relax/LICENSE). Preserve upstream copyright and license notices.

The Lyncia-o1 patches modify the upstream engine. `0001-lyncia-o1-engine.patch`
changes rollout, checkpoint, evaluation, tokenizer and model integration.
`r19-difficulty.patch` adds curriculum, refill, recovery and evaluation hooks.
The installation script applies both to an isolated checkout.

Training reward definitions derive in part from PsychEval and Lyncia evaluation
materials. See [v7 sources](rubrics/v7/source_manifest.json) and
[the mapping](rubrics/v7/MAPPING.md). These files document provenance.
They do not establish redistribution rights. Confirm applicable permissions for
the included text and adapted instruments before distribution.

The base models, original training data, SFT weights, crisis classifier and
external scoring services are acquired separately under their respective terms.
