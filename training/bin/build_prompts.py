import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness_rl.data.persona_pool import build_prompt_dataset
n = build_prompt_dataset(Path('artifacts/prompts_rft.jsonl'), 'rft')
m = build_prompt_dataset(Path('artifacts/prompts_sample.jsonl'), 'sample')
print(f"rft={n} sample={m}")
