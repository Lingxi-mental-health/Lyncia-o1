"""两个入口：仅评测(已有 result.json) 与 端到端(合成→评测)。"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from . import paths
from .convert import convert_experiment_result
from .evaluate import run_eval


def eval_from_result(
    result_path: Union[str, Path],
    data_root: Union[str, Path],
    output_root: Union[str, Path],
    model: str,
    visitor_id: Optional[str] = None,
    visitor_name: Optional[str] = None,
    metrics: Optional[List[str]] = None,
    **eval_opts: Any,
) -> Dict[str, Any]:
    """仅评测：转换已有 result.json → omnieval dataset → 评测。"""
    conv = convert_experiment_result(
        result_path, data_root, visitor_id=visitor_id, visitor_name=visitor_name,
    )
    summary = run_eval(
        data_root=data_root,
        output_root=output_root,
        model=model,
        visitors=[conv["visitor_key"]],
        metrics=metrics,
        **eval_opts,
    )
    return {"convert": conv, "eval": summary}


def _newest_result_json(
    experiments_dir: Path, since: float, name_prefix: Optional[str]
) -> Optional[Path]:
    """在 experiments_dir 下找 mtime>=since 且（可选）目录名以 name_prefix 开头的最新 result.json。"""
    if not experiments_dir.exists():
        return None
    best: Optional[Path] = None
    best_m = since
    for d in experiments_dir.iterdir():
        if not d.is_dir():
            continue
        if name_prefix and not d.name.startswith(name_prefix):
            continue
        rj = d / "result.json"
        if rj.exists():
            m = rj.stat().st_mtime
            if m >= best_m:
                best_m = m
                best = rj
    return best


def synthesize_and_eval(
    data_root: Union[str, Path],
    output_root: Union[str, Path],
    model: str,
    sim_args: Optional[List[str]] = None,
    name: str = "experiment",
    metrics: Optional[List[str]] = None,
    visitor_id: Optional[str] = None,
    visitor_name: Optional[str] = None,
    cbt_python: Optional[str] = None,
    **eval_opts: Any,
) -> Dict[str, Any]:
    """端到端：subprocess 跑 cbt 合成 → 定位 result.json → 转换 → 评测。

    前置条件：CBT WebSocket 服务(默认 :8000) 与 外部 Patient 服务(默认 :5000) 已在运行。
    合成在 cbt 自己的 python 环境里跑（cbt_python 指定；默认当前解释器），避免依赖混装。
    """
    cbt_root = paths.CBT_ROOT
    if not (cbt_root / "src" / "simulation").exists():
        raise FileNotFoundError(f"未找到 cbt_agent_demo 合成模块：{cbt_root}/src/simulation")
    experiments_dir = cbt_root / "data" / "experiments"
    since = time.time()
    py = cbt_python or sys.executable
    cmd = [py, "-m", "src.simulation", "run", "--name", name] + list(sim_args or [])
    proc = subprocess.run(cmd, cwd=str(cbt_root))
    if proc.returncode != 0:
        raise RuntimeError(
            f"合成子进程失败（returncode={proc.returncode}）：{' '.join(cmd)}"
        )
    result_json = _newest_result_json(experiments_dir, since - 1.0, name)
    if not result_json:
        raise FileNotFoundError(
            f"未找到合成产物 result.json（在 {experiments_dir} 下匹配前缀 {name!r}）"
        )
    return {
        "result_json": str(result_json),
        **eval_from_result(
            result_json, data_root, output_root, model,
            visitor_id=visitor_id, visitor_name=visitor_name, metrics=metrics, **eval_opts,
        ),
    }
