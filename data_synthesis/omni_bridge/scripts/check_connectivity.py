"""连通性小规模验证：baseline 文本模型 / judge / 火山语音 / 网关。

每个文本模型只发一次 max_tokens=8 的最小请求（合计 < $0.02）；
火山 TTS 合成一句短文本并 ASR 回环；网关只查健康接口不发对话。

用法： python -m data_pipeline.omni_bridge.scripts.check_connectivity [--skip-llm] [--skip-speech]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data_pipeline.omni_bridge.paths import COUNSEL_ROOT, add_omnieval_to_syspath  # noqa: E402
from data_pipeline.omni_bridge.scripts.run_mom_baselines import BASELINES  # noqa: E402

JUDGE_TEXT = "deepseek/deepseek-v4-pro"
JUDGE_AUDIO = "google/gemini-3.1-pro-preview"
GATEWAY_PROBES = (
    ("omni_gateway_8005", os.environ.get("OMNI_GATEWAY_HEALTH_URL", "")),
    ("omni_gateway_8006", os.environ.get("OMNI_GATEWAY_ALT_HEALTH_URL", "")),
    ("qwen3_omni_vllm_8091", os.environ.get("QWEN3_OMNI_HEALTH_URL", "")),
    ("minicpm_vllm_8092", os.environ.get("MINICPM_HEALTH_URL", "")),
)


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(COUNSEL_ROOT / ".env", override=False)
    except Exception:
        pass


def check_openrouter_model(model: str) -> Dict:
    import httpx

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return {"ok": False, "error": "OPENROUTER_API_KEY missing"}
    t0 = time.monotonic()
    try:
        r = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            # reasoning 模型会把过小的 max_tokens 全部耗在思考上导致空 content，
            # 故给足 64 并请求排除 reasoning；连通性以 choices 是否返回为准。
            json={"model": model, "max_tokens": 64,
                  "reasoning": {"exclude": True, "effort": "low"},
                  "messages": [{"role": "user", "content": "回复：好"}]},
            timeout=60,
        )
        data = r.json()
        if r.status_code != 200 or "choices" not in data:
            return {"ok": False, "status": r.status_code,
                    "error": str(data.get("error", data))[:200]}
        content = (data["choices"][0].get("message") or {}).get("content") or ""
        usage = data.get("usage", {})
        return {"ok": True, "latency_ms": int((time.monotonic() - t0) * 1000),
                "reply": content[:20],
                "cost_usd": usage.get("cost"),
                "tokens": usage.get("total_tokens")}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def check_local_vllm(spec: str) -> Dict:
    import httpx

    if "@" not in spec:
        return {"ok": False, "error": f"not a local spec: {spec}"}
    _, host = spec.split("@", 1)
    try:
        r = httpx.get(f"http://{host}/v1/models", timeout=10)
        ids = [m.get("id") for m in r.json().get("data", [])]
        return {"ok": r.status_code == 200, "served_models": ids[:5]}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def check_gateway(url: str) -> Dict:
    import httpx

    try:
        r = httpx.get(url, timeout=8, verify=False)
        body = r.text[:120]
        return {"ok": r.status_code == 200, "status": r.status_code, "body": body}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


async def check_huoshan() -> Dict:
    add_omnieval_to_syspath()
    from omnieval.dynamic.providers.speech_huoshan import HuoshanSpeech

    out_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "huoshan_probe"
    speech = HuoshanSpeech({"audio_dir": str(out_dir)})
    res: Dict = {}
    try:
        t0 = time.monotonic()
        ref = await speech.tts("你好，我最近有些焦虑。", "")
        res["tts"] = {"ok": True, "latency_ms": int((time.monotonic() - t0) * 1000),
                      "duration_ms": ref.duration_ms}
    except Exception as exc:
        res["tts"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        return res
    try:
        t0 = time.monotonic()
        text = await speech.stt(ref)
        res["stt"] = {"ok": bool(text), "latency_ms": int((time.monotonic() - t0) * 1000),
                      "text": text}
    except Exception as exc:
        res["stt"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--skip-speech", action="store_true")
    ap.add_argument("--skip-gateway", action="store_true")
    args = ap.parse_args(argv)
    _load_env()

    report: Dict = {"llm": {}, "speech": {}, "gateway": {}}
    if not args.skip_llm:
        for key, spec in [(k, v["text"]) for k, v in BASELINES.items()] + [
                ("judge_text", JUDGE_TEXT), ("judge_audio", JUDGE_AUDIO)]:
            if "@" in spec:
                report["llm"][key] = {"model": spec, **check_local_vllm(spec)}
            else:
                report["llm"][key] = {"model": spec, **check_openrouter_model(spec)}
    if not args.skip_speech:
        report["speech"]["huoshan"] = asyncio.run(check_huoshan())
    if not args.skip_gateway:
        for name, url in GATEWAY_PROBES:
            report["gateway"][name] = {"url": url, **check_gateway(url)}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    flat_ok = all(
        v.get("ok", all(x.get("ok") for x in v.values() if isinstance(x, dict)))
        for grp in report.values() for v in grp.values()
    )
    return 0 if flat_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
