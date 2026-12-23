# Training dependencies and attribution

[Relax](https://github.com/redai-studio/Relax) is pinned to
`4899b8f3a90489840a736897b4c341d87c6267cf`. Its upstream code is covered by
[Apache License 2.0](patches/relax/LICENSE). Preserve upstream copyright and license notices.

The Counsel-o1 patches modify the upstream engine. `0001-counsel-o1-engine.patch`
changes rollout, checkpoint, evaluation, tokenizer and model integration.
`r19-difficulty.patch` adds curriculum, refill, recovery and evaluation hooks.
The installation script applies both to an isolated checkout.

Training reward definitions derive in part from PsychEval and Counsel evaluation
materials. The rubric bundle is excluded from this release.
Confirm permissions for any externally supplied evaluation text and adapted
instruments before use or redistribution.

The base models, original training data, SFT weights, crisis classifier and
external scoring services are acquired separately under their respective terms.
