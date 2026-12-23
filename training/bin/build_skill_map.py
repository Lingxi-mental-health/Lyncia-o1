"""WP1 deliverable: map PsychEval atomic skill IDs -> CBT_TOOLBOX closed set.

Batch-classify each atomic skill's description with the OFFLINE patient
servers (20 per call). Output: artifacts/atomic_skill_map.json
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl import config
from harness_rl.schema.closed_sets import SKILLS

SKILL_MENU = "\n".join(f"- {k}: {v}" for k, v in SKILLS.items())
PROMPT = """把下面每条心理咨询技能描述归类到这个闭集中最贴切的一项(只能选一项):
{menu}

输出格式:每行『序号: 技能英文名』,不输出其他任何字。

{items}"""

id2desc = json.load(open("artifacts/atomic_id2desc.json"))
ids = sorted(id2desc)
BATCH = 20


def classify(chunk_ids):
    items = "\n".join(f"{j+1}. {id2desc[i]}" for j, i in enumerate(chunk_ids))
    try:
        resp = config.patient_chat(
            [{"role": "user", "content": PROMPT.format(menu=SKILL_MENU, items=items)}],
            temperature=0.0, max_tokens=40 * len(chunk_ids))
    except Exception as e:
        print("batch failed:", e)
        return {}
    out = {}
    for line in resp.splitlines():
        m = re.match(r"\s*(\d+)\s*[:.、]\s*([a-z_]+)", line.strip())
        if m:
            idx = int(m.group(1)) - 1
            name = m.group(2)
            if 0 <= idx < len(chunk_ids) and name in SKILLS:
                out[chunk_ids[idx]] = name
    return out


chunks = [ids[i:i + BATCH] for i in range(0, len(ids), BATCH)]
mapping = {}
with ThreadPoolExecutor(max_workers=16) as ex:
    for res in ex.map(classify, chunks):
        mapping.update(res)
        if len(mapping) % 500 < BATCH:
            print(f"mapped {len(mapping)}/{len(ids)}", flush=True)

json.dump(mapping, open("artifacts/atomic_skill_map.json", "w"),
          ensure_ascii=False, indent=0)
print(f"DONE: {len(mapping)}/{len(ids)} mapped -> artifacts/atomic_skill_map.json")
