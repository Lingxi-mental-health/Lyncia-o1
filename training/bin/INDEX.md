# Training utilities

Run commands from the training directory. See [the training guide](../README.md)
for prerequisites, launch options and release tests.

| Task | Entry point |
|---|---|
| Build course states | [build_course_states.py](build_course_states.py) |
| Prepare S6 records | [build_s6_dataset.py](build_s6_dataset.py) |
| Convert SFT records | [build_sft_relax.py](build_sft_relax.py) |
| Inspect episode summaries | [episode_stats.py](episode_stats.py) |
| Score optional benchmarks | [bench_score.py](bench_score.py) |

Other helpers may require separate corpora, model runtimes or services.
The supported R19 path uses the Python modules documented in the training guide.
