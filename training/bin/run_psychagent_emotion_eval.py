#!/usr/bin/env python3
"""Run PsychAgent with the compatibility fixes required by emotion eval."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

QUICK5X10_CASES = {
    "bt": (1, 8, 36, 41, 42),
    "cbt": (412, 426, 447, 455, 466),
    "het": (831, 836, 849, 851, 856),
    "pdt": (1237, 1238, 1242, 1249, 1253),
    "pmt": (1648, 1653, 1655, 1660, 1661),
}
DEFAULT_SAVE_DIR = (
    "/workspace/Counsel-o1/"
    "counselor_agent_harness_rl/artifacts/emotion_eval/quick5x10"
)


def _is_qianfan(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "qianfan.baidubce.com" or host.endswith(".qianfan.baidubce.com")


def _install_patches(eval_root: Path):
    """Patch the external checkout in-process; do not modify its files."""
    sys.path.insert(0, str(eval_root))
    import src.sample.main as sample_main
    import src.sample.backends.openai_api as backend

    original_merge = sample_main._apply_baseline_runtime_overrides

    def preserve_extraction(baseline_cfg, runtime_cfg):
        merged = original_merge(baseline_cfg, runtime_cfg)
        return dataclasses.replace(
            merged, response_extraction=baseline_cfg.response_extraction)

    sample_main._apply_baseline_runtime_overrides = preserve_extraction
    original_post = backend.OpenAIStyleBackend._async_post_chat

    async def qianfan_post(self, *, model, messages, temperature,
                           max_tokens, timeout_sec):
        if not _is_qianfan(self._settings.base_url or ""):
            return await original_post(
                self, model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, timeout_sec=timeout_sec)
        try:
            return await self.client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, timeout=timeout_sec,
                extra_body={"thinking": {"type": "disabled"}},
            )
        except backend.APITimeoutError as exc:
            raise backend.RetryableError(f"timeout: {exc!r}") from exc
        except backend.APIConnectionError as exc:
            raise backend.RetryableError(f"connection error: {exc!r}") from exc
        except backend.APIStatusError as exc:
            status = int(getattr(exc, "status_code", 0) or 0)
            response = getattr(exc, "response", None)
            body = getattr(response, "text", "") if response is not None else ""
            if status in {408, 409, 425, 429, 500, 502, 503, 504}:
                raise backend.RetryableError(
                    f"retryable http status {status}") from exc
            raise backend.FatalBackendError(
                f"fatal http status {status}: {body}") from exc

    backend.OpenAIStyleBackend._async_post_chat = qianfan_post

    return sample_main


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


@contextmanager
def _dry_run_api_key_placeholders(root: Path, args):
    """Satisfy config validation without needing or using production secrets."""
    import yaml

    missing = set()
    for value in (args.baseline, args.runtime):
        raw = yaml.safe_load(_resolve(root, value).read_text(encoding="utf-8")) or {}
        for key, env_name in raw.items():
            if key.endswith("api_key_env") and env_name and not os.environ.get(env_name):
                missing.add(str(env_name))
    try:
        for env_name in missing:
            os.environ[env_name] = "dry-run-placeholder-not-used"
        yield
    finally:
        for env_name in missing:
            os.environ.pop(env_name, None)


def _effective(sample_main, root: Path, args):
    baseline = sample_main.load_baseline_config(str(_resolve(root, args.baseline)))
    runtime = sample_main.load_runtime_config(str(_resolve(root, args.runtime)))
    dataset = sample_main.load_dataset_config(str(_resolve(root, args.dataset)))
    runtime = sample_main._apply_runtime_overrides(
        runtime, resume_override=args.resume,
        overwrite_override=args.overwrite,
        concurrency_override=args.concurrency,
        save_dir_override=args.save_dir)
    baseline = sample_main._apply_baseline_runtime_overrides(baseline, runtime)
    cases = sample_main.DatasetLoader(dataset).load_cases(seed=runtime.random_seed)
    return baseline, runtime, cases


def _dry_run(sample_main, root: Path, args) -> int:
    with _dry_run_api_key_placeholders(root, args):
        baseline, runtime, cases = _effective(sample_main, root, args)
    if baseline.response_extraction != "think_split":
        raise SystemExit("emotion eval requires response_extraction=think_split")
    selected = [(str(x.modality).lower(), int(x.case_id)) for x in cases]
    expected = [(modality, case) for modality, case_ids in QUICK5X10_CASES.items()
                for case in case_ids]
    if args.require_quick5x10 and selected != expected:
        raise SystemExit(
            "dataset does not resolve to the fixed quick5x10 cases:\n"
            f"expected={expected}\nactual={selected}")
    print(json.dumps({
        "dry_run": True,
        "requests_sent": 0,
        "eval_root": str(root),
        "baseline": baseline.to_dict(),
        "runtime": runtime.to_dict(),
        "qianfan_thinking_disabled": {
            "counselor": _is_qianfan(baseline.base_url),
            "patient": _is_qianfan(runtime.client_base_url),
        },
        "case_count": len(cases),
        "quick5x10_exact_match": selected == expected,
        "cases": [{"modality": x.modality, "case": x.case_id} for x in cases],
    }, ensure_ascii=False, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-quick5x10", action="store_true",
                    help="fail unless the dataset resolves to the fixed 25 cases")
    ap.add_argument("--resume", dest="resume", action="store_true")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.set_defaults(resume=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument(
        "--save-dir", default=DEFAULT_SAVE_DIR,
        help=f"rollout output root (default: {DEFAULT_SAVE_DIR})")
    ap.add_argument("--log-level", default="INFO")
    return ap


def main() -> int:
    args = _parser().parse_args()
    root = args.eval_root.resolve()
    if not (root / "src" / "sample" / "main.py").is_file():
        raise SystemExit(f"invalid PsychAgent checkout: {root}")
    sample_main = _install_patches(root)
    if args.dry_run:
        return _dry_run(sample_main, root, args)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    forwarded = argparse.Namespace(
        mode="psychagent", baseline=args.baseline, runtime=args.runtime,
        dataset=args.dataset, resume=args.resume, overwrite=args.overwrite,
        concurrency=args.concurrency, save_dir=args.save_dir,
        strict_config=False, log_level=args.log_level)
    return asyncio.run(sample_main.run_from_args(forwarded))


if __name__ == "__main__":
    raise SystemExit(main())
