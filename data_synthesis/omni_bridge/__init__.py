"""omni_bridge —— 打通 assistant/counselor-agent(合成) 与 benchmark/omni-psycheval(评测)。

架构 v0.3 唯一实现和入口位于 data_pipeline/omni_bridge。

编程入口：
    from data_pipeline.omni_bridge import convert_experiment_result, run_eval
    from data_pipeline.omni_bridge import eval_from_result, synthesize_and_eval

    # 仅评测已有 result.json
    eval_from_result("<result.json>", data_root="...", output_root="...",
                     model="deepseek/deepseek-chat")

    # 端到端：合成 → 评测（前置：cbt + patient 服务在跑）
    synthesize_and_eval(data_root="...", output_root="...",
                        model="Qwen3.5-35B-A3B@host:port",
                        sim_args=["--profile", "<id>", "--max-turns", "20"])
"""
from __future__ import annotations

from .convert import (
    build_transcript,
    convert_experiment_result,
    convert_public_dialogue,
    resolve_visitor_key,
)
from .evaluate import run_eval
from .pipeline import eval_from_result, synthesize_and_eval

__version__ = "0.1.0"
__all__ = [
    "build_transcript",
    "convert_experiment_result",
    "convert_public_dialogue",
    "resolve_visitor_key",
    "run_eval",
    "eval_from_result",
    "synthesize_and_eval",
]
