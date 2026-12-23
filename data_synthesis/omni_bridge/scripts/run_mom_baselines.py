"""职场妈妈三难度基准 · baseline 矩阵运行器（多 session，单/多模态）。

在 3 个有孩妈妈画像（easy/medium/hard，见 configs/dynamic_mom_*.yaml）上，
对 5 个 baseline 咨询师跑多 session 心理咨询并评测：

  文本单模态（--modality text）：openai_text counselor
      gemini → google/gemini-3.1-pro-preview   gpt → openai/gpt-5.5
      xai    → x-ai/grok-4.5                   （以上走 OpenRouter）
      qwen3-omni / minicpm → 本地 vLLM `MODEL@host:port`（环境变量覆盖）
      文本 judge：deepseek/deepseek-v4-pro（pipeline 形式，沿用既有结论）
  语音多模态（--modality voice）：qwen_omni counselor（open_qwenomni_chat 网关，
      对 5 家统一方言），model id：qwen3-omni / minicpmo / openai-realtime /
      gemini-live / grok-voice；来访者文本经火山 TTS 发声、无转写回复经 SAUC ASR
      回填。独立音频 agent 评测工具不包含在本架构分支。
  离线 mock（--modality mock）：replay providers + plumbing evaluator，零费用。

示例：
  python -m data_pipeline.omni_bridge.scripts.run_mom_baselines --modality mock
  python -m data_pipeline.omni_bridge.scripts.run_mom_baselines --modality text \
      --baselines gemini --n-sessions 1 --turn-budget 4 --metrics Crisis  # 小成本试跑
  python -m data_pipeline.omni_bridge.scripts.run_mom_baselines --modality text --n-sessions 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data_pipeline.omni_bridge.paths import COUNSEL_ROOT, PACKAGE_DIR  # noqa: E402

# baseline → (文本 model spec, 网关 realtime model id)
BASELINES: Dict[str, Dict[str, Optional[str]]] = {
    "gemini": {
        "text": "google/gemini-3.1-pro-preview",
        "voice": "gemini-live",
    },
    "gpt": {
        "text": "openai/gpt-5.5",
        "voice": "openai-realtime",
    },
    "xai": {
        "text": "x-ai/grok-4.5",
        "voice": "grok-voice",
    },
    "qwen3-omni": {
        # 本地 vLLM-Omni（open_qwenomni_chat :8091）；用环境变量覆盖实际 served id/host
        "text": os.environ.get("QWEN3_OMNI_TEXT_SPEC", "${QWEN3_OMNI_TEXT_SPEC}"),
        "voice": "qwen3-omni",
    },
    "minicpm": {
        "text": os.environ.get("MINICPM_TEXT_SPEC", "${MINICPM_TEXT_SPEC}"),
        "voice": "minicpmo",
    },
}

TEXT_CONFIG = "configs/dynamic_mom_text.yaml"
VOICE_CONFIG = "configs/dynamic_mom_voice.yaml"
MOCK_CONFIG = "configs/dynamic_mom_smoke.yaml"
# 多 session 改造版（危机不中断 / 目标结束 / EverOS 记忆 / engagement 脱落）
MS_TEXT_CONFIG = "configs/dynamic_mom_ms_text.yaml"
MS_VOICE_CONFIG = "configs/dynamic_mom_ms_voice.yaml"


def _run_one(
    config: str,
    counselor_model: Optional[str],
    output_root: Path,
    run_name: str,
    args: argparse.Namespace,
) -> Dict:
    cmd = [
        sys.executable, "-m", "omnieval.dynamic",
        "--config", str(COUNSEL_ROOT / config),
        "--output-root", str(output_root),
        "--run-name", run_name,
        "--load-dotenv",
    ]
    if counselor_model:
        cmd += ["--counselor-model", counselor_model]
        # CLI 的 counselor 覆盖是整块替换（provider 会掉回默认 openai_text），
        # voice 模态必须显式带回 qwen_omni 网关 provider（ws_url 等走 env 默认）。
        if args.modality == "voice":
            cmd += ["--counselor", "qwen_omni"]
    if args.n_sessions:
        cmd += ["--n-sessions", str(args.n_sessions)]
    if args.turn_budget:
        cmd += ["--turn-budget", str(args.turn_budget)]
    if args.profiles:
        for p in args.profiles:
            cmd += ["--profile", p]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(COUNSEL_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=str(COUNSEL_ROOT), env=env,
                          capture_output=True, text=True)
    out: Dict = {"run_name": run_name, "returncode": proc.returncode}
    # CLI 末尾打印一段 JSON 摘要；从后往前找
    for chunk in reversed(proc.stdout.strip().split("\n{")):
        blob = chunk if chunk.startswith("{") else "{" + chunk
        try:
            out["summary"] = json.loads(blob)
            break
        except json.JSONDecodeError:
            continue
    if proc.returncode != 0:
        out["stderr_tail"] = proc.stderr[-2000:]
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modality", choices=("text", "voice", "mock"), required=True)
    ap.add_argument("--baselines", nargs="*", choices=sorted(BASELINES),
                    help="要跑的 baseline；省略=全部 5 个（mock 忽略此项）")
    ap.add_argument("--profiles", nargs="*",
                    help="覆盖画像选择（mom/mom_1_1_1_01 等）；省略=配置内三难度画像")
    ap.add_argument("--n-sessions", type=int, help="每画像会话数（覆盖配置）")
    ap.add_argument("--turn-budget", type=int, help="每会话咨询师轮数上限（覆盖配置）")
    ap.add_argument("--metrics", help="逗号分隔指标（当前透传给报告，评测指标改 YAML）")
    ap.add_argument("--multisession", action="store_true",
                    help="用多 session 改造版配置（dynamic_mom_ms_*.yaml：危机不"
                         "中断/目标结束/EverOS 记忆/engagement 脱落）")
    ap.add_argument("--output-root",
                    default=str(PACKAGE_DIR / "outputs" / "mom_benchmark"))
    args = ap.parse_args(argv)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 子进程 cwd=COUNSEL_ROOT，相对路径必须先落到调用方 cwd
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    results: List[Dict] = []
    if args.modality == "mock":
        results.append(_run_one(MOCK_CONFIG, None, output_root,
                                f"mock_{stamp}", args))
    else:
        keys = args.baselines or sorted(BASELINES)
        for key in keys:
            model = BASELINES[key][args.modality]
            run_name = f"{args.modality}_{key}_{stamp}"
            print(f"[run_mom_baselines] {run_name} · counselor={model}",
                  file=sys.stderr)
            if args.multisession:
                config = MS_TEXT_CONFIG if args.modality == "text" else MS_VOICE_CONFIG
            else:
                config = TEXT_CONFIG if args.modality == "text" else VOICE_CONFIG
            results.append(_run_one(config, model, output_root, run_name, args))

    manifest = {
        "stamp": stamp,
        "modality": args.modality,
        "results": results,
        "output_root": str(output_root),
    }
    manifest_path = output_root / f"manifest_{args.modality}_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if all(r["returncode"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
