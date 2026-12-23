"""Build the sft-r3 seed (v3): closing signals + eval-aligned context.

vs the v1 seed (build_seed_cbt.py + build_seed_rest.py):
  - final counselor turn per session carries the </end> suffix;
  - tail oversampling (final x3 / T-1 x2 / T-2 x2);
  - eval opener "这是第N次会话" + history window 24 (char budget 12k);
  - meta.state_ref -> course_states/annotations (build those FIRST:
    python bin/build_course_states.py);
  - emotion labels reused from the v1 seed index (≈zero new LLM calls).

Resumable (.done sidecar). Needs BAIDU_API_KEY only for rows the v1 index
misses (use --no-llm to run fully offline and drop those).

Usage:
  python bin/build_seed_v3.py [--limit-cases N] [--no-llm]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.data.psycheval_seed import SeedV2Options, build_seed

# integrative is dropped in v3: the PsychAgent eval covers exactly these five
# modalities and only they have shared templates + course states — every v3
# row must be state-backed (build_sft_dataset --v3 skips stateless rows).
THERAPIES = ("cbt", "bt", "het", "pdt", "pmt")


def main() -> int:
    limit = None
    if "--limit-cases" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit-cases") + 1])
    use_llm = "--no-llm" not in sys.argv

    out = Path("artifacts/seed_v3.jsonl")
    total = build_seed(
        out,
        therapies=THERAPIES,
        limit_cases=limit,
        use_llm=use_llm,
        resume=True,
        v2=SeedV2Options(),
        emotion_reuse_from=Path("artifacts/seed_cbt.jsonl"),
    )
    print(total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
