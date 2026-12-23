"""外部 benchmark 评测框架（情绪识别为第一批用例）。

设计目标是**加新数据集只写一个 adapter 文件**：

    adapters/<name>.py  ── 原始数据 → BenchSample（统一样本）
    routes.py           ── BenchSample → 提问方式（路 A 闭集选择 / 路 B 自由作答）
    scoring.py          ── 模型自由文本 → 标签 → 对错
    report.py           ── 按任意分组维度聚合出报告

推理**不在本包内**：builder 产出的 jsonl 就是 `bin/eval_checkpoints_offline.py`
认的 val 格式（messages + audios + case_id/block/subblock/source），直接复用那条
torchrun 8 卡链路，避免再造一套 Omni 推理代码。
"""

from harness_rl.bench.sample import BenchSample  # noqa: F401
