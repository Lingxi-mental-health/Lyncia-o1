import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness_rl.data.psycheval_seed import build_seed
t0 = time.time()
stats = build_seed(Path('artifacts/seed_cbt.jsonl'), therapies=('cbt',), use_llm=True)
print("DONE", stats, f"{(time.time()-t0)/60:.1f} min", flush=True)
