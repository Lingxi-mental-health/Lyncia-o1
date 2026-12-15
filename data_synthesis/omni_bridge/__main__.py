"""CLI：python -m data_pipeline.omni_bridge eval|run ...

示例：
    # 仅评测已有 result.json（OpenRouter，小指标集）
    python -m data_pipeline.omni_bridge eval \
        --result assistant/counselor-agent/data/experiments/experiment_20260623_215554/result.json \
        --model deepseek/deepseek-chat --metrics WAI,Crisis --rps 12

    # 仅评测（本地 vLLM，全量指标）
    python -m data_pipeline.omni_bridge eval --result <result.json> \
        --model "${EVAL_MODEL}"

    # 端到端：合成(cbt) → 转换 → 评测（-- 之后的参数透传给 cbt 合成）
    python -m data_pipeline.omni_bridge run --name t1 --model deepseek/deepseek-chat \
        -- --profile <profile_id> --max-turns 20 --cbt-url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
from typing import List, Optional

from . import paths
from .naturalize import cmd_naturalize
from .pipeline import eval_from_result, synthesize_and_eval


def _default_data_root() -> str:
    return str(paths.PACKAGE_DIR / "data")      # 桥接自建的临时 omnieval dataset


def _default_output_root() -> str:
    return str(paths.PACKAGE_DIR / "outputs")   # 桥接的评测输出


def _split_metrics(v: Optional[str]) -> Optional[List[str]]:
    if not v:
        return None
    return [x.strip() for x in v.split(",") if x.strip()]


def _strip_leading_sep(args: Optional[List[str]]) -> List[str]:
    args = list(args or [])
    if args and args[0] == "--":
        args = args[1:]
    return args


def cmd_eval(args) -> None:
    res = eval_from_result(
        result_path=args.result,
        data_root=args.data_root,
        output_root=args.output,
        model=args.model,
        visitor_id=args.visitor_id,
        visitor_name=args.visitor_name,
        metrics=_split_metrics(args.metrics),
        rps=args.rps,
        api_concurrency=args.api_concurrency,
        eval_config=args.eval_config,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_run(args) -> None:
    res = synthesize_and_eval(
        data_root=args.data_root,
        output_root=args.output,
        model=args.model,
        sim_args=_strip_leading_sep(args.sim_args),
        name=args.name,
        metrics=_split_metrics(args.metrics),
        visitor_id=args.visitor_id,
        visitor_name=args.visitor_name,
        cbt_python=args.cbt_python,
        rps=args.rps,
        api_concurrency=args.api_concurrency,
        eval_config=args.eval_config,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="data_pipeline.omni_bridge",
        description="cbt_agent_demo × Lyncia-OmniPsychoEval 评测桥接",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument(
            "--model", required=True,
            help="judge 模型：含 @ → 本地 vLLM(MODEL@host:port)，否则 → OpenRouter(vendor/model)",
        )
        sp.add_argument("--data-root", default=_default_data_root(),
                        help="转换后的 omnieval dataset 根目录")
        sp.add_argument("--output", default=_default_output_root(),
                        help="omnieval 评测输出根目录")
        sp.add_argument("--metrics", help="逗号分隔的指标白名单；省略=全量")
        sp.add_argument("--visitor-id", help="覆盖 visitor id（默认取 profile_id/cbt_user_id）")
        sp.add_argument("--visitor-name", help="覆盖 visitor 名（默认取 experiment_name）")
        sp.add_argument("--rps", type=float, help="OpenRouter 限速（默认 12）")
        sp.add_argument("--api-concurrency", type=int, help="全局在途请求上限（vLLM 默认 48）")
        sp.add_argument("--eval-config", help="omnieval YAML 配置路径（透传给 evaluate(config=...)）")

    ep = sub.add_parser("eval", help="仅评测：转换已有 result.json 并评测")
    ep.add_argument("--result", required=True, help="cbt result.json 路径")
    add_common(ep)
    ep.set_defaults(func=cmd_eval)

    rp = sub.add_parser("run", help="端到端：合成(cbt) → 转换 → 评测")
    rp.add_argument("--name", default="experiment", help="合成实验名（用于定位产物）")
    rp.add_argument("--cbt-python", help="运行 cbt 合成的 python 解释器（默认当前解释器）")
    add_common(rp)
    rp.add_argument(
        "sim_args", nargs=argparse.REMAINDER,
        help="-- 之后的参数原样透传给 `python -m src.simulation run`（如 --profile xxx --max-turns 20）",
    )
    rp.set_defaults(func=cmd_run)

    npp = sub.add_parser("naturalize", help="对 result.json 做事后清理并输出自然度指标")
    npp.add_argument("--result", required=True, help="cbt result.json 路径")
    npp.add_argument("--out", required=True, help="清理后输出路径（同时写 <out>.metrics.json）")
    npp.set_defaults(func=cmd_naturalize)

    from .voicify import DEFAULT_CLIENT_VOICE, DEFAULT_COUNSELOR_VOICE, cmd_voicify

    vp = sub.add_parser("voicify", help="把文本转录合成双音色语音（火山/本地 Qwen3 TTS），供音频评测")
    vp.add_argument("--data-root", required=True,
                    help="omnieval 布局的数据根（visitor-*/session_NN/record_*.txt）")
    vp.add_argument("--visitors", nargs="*", help="visitor 目录名子串筛选；省略=全部")
    vp.add_argument("--sessions", nargs="*", type=int, help="session 序号筛选；省略=全部")
    vp.add_argument("--speech", default="huoshan", choices=("huoshan", "qwen_local"),
                    help="TTS/ASR 后端；qwen_local=本地 Qwen3-TTS/ASR（音色自动映射 vivian/ryan）")
    vp.add_argument("--client-voice", default=DEFAULT_CLIENT_VOICE, help="来访者音色")
    vp.add_argument("--counselor-voice", default=DEFAULT_COUNSELOR_VOICE, help="咨询师音色")
    vp.add_argument("--asr-check", action="store_true", help="逐轮 ASR 回环质检（写进 meta）")
    vp.add_argument("--overwrite", action="store_true", help="忽略已有 voicify 产物重新合成")
    vp.set_defaults(func=cmd_voicify)

    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
