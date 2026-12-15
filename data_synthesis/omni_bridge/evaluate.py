"""封装 omnieval.evaluate：sys.path 导入 omnieval，按后端补默认参数后调用。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from . import backends, paths


def run_eval(
    data_root: Union[str, Path],
    output_root: Union[str, Path],
    model: str,
    visitors: Optional[List[str]] = None,
    sessions: Optional[List[int]] = None,
    metrics: Optional[List[str]] = None,
    eval_config: Optional[str] = None,
    rps: Optional[float] = None,
    api_concurrency: Optional[int] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """跑 omnieval 评测并返回 summary（含 run_dir / run_id / scored）。

    - model 含 '@' → 本地 vLLM，否则 → OpenRouter（本模块自动补 rps/api_concurrency）。
    - metrics=None → 注册表全量指标。
    - 额外 EvalConfig 字段可经 **overrides 传入（覆盖后端默认）。
    """
    paths.add_omnieval_to_syspath()
    from omnieval import evaluate as omnieval_evaluate  # noqa: E402  (submodule 动态导入)

    be = backends.resolve_backend(model, rps=rps, api_concurrency=api_concurrency)
    merged = {**be["overrides"], **overrides}          # 调用方 overrides 优先
    return omnieval_evaluate(
        model=model,
        data_root=str(data_root),
        output_root=str(output_root),
        visitors=visitors,
        sessions=sessions,
        metrics=metrics,
        config=eval_config,
        **merged,
    )
