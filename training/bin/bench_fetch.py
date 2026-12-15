#!/usr/bin/env python3
"""benchmark 原始数据下载/落地（**在有 GPU 的远端机器上跑**，本地不要下全量）。

落地后的目录结构就是 adapter 期望的：
  MMAR:  <root>/MMAR-meta.jsonl(或 .json)  <root>/audio/*.wav
  MMAU:  <root>/mmau-test-mini.json        <root>/test-mini-audios/<id>.wav

MMAU 的音频官方以 HF parquet 内嵌形式发布（`gamma-lab-umd/MMAU-test-mini`，非 gated），
本脚本把它摊成 `test-mini-audios/<id>.wav`，好和 GitHub 上那份带 sub-category 的
`mmau-test-mini.json` 对齐——metadata 以 GitHub 那份为准，parquet 只取音频。

用法：
  python bin/bench_fetch.py --benchmark mmar --data-root /data/MMAR
  python bin/bench_fetch.py --benchmark mmau --data-root /data/MMAU
  python bin/bench_fetch.py --benchmark mmau --data-root /data/MMAU --dry-run   # 只打印要做什么

依赖：huggingface_hub（两者都要）、pyarrow（MMAU 解 parquet）。
网络受限时先 `export HF_ENDPOINT=https://hf-mirror.com`。
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

MMAU_META_URL = "https://raw.githubusercontent.com/Sakshi113/MMAU/main/mmau-test-mini.json"
MMAU_AUDIO_REPO = "gamma-lab-umd/MMAU-test-mini"
MMAU_AUDIO_FILE = "test_mini.parquet"
MMAR_REPO = "BoJack/MMAR"
MMAR_META_URL = "https://raw.githubusercontent.com/ddlBoJack/MMAR/main/MMAR-meta.jsonl"


def _hf_download(repo: str, filename: str, root: Path) -> Path:
    # 已经在本地就直接用（断点重跑 / 事先用 curl 拉好 / 离线环境），别再拉一遍几个 G
    local = root / Path(filename).name
    if local.exists() and local.stat().st_size > 0:
        print(f"[skip] 已存在 {local}（{local.stat().st_size / 1e9:.1f} GB）")
        return local
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:  # pragma: no cover
        raise SystemExit("缺 huggingface_hub：pip install huggingface_hub")
    print(f"[hf] {repo}:{filename} → {root}", flush=True)
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                                local_dir=str(root)))


def _http_get(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] 已存在 {dst}")
        return dst
    print(f"[get] {url} → {dst}", flush=True)
    urllib.request.urlretrieve(url, dst)  # noqa: S310 - 固定的公开 URL
    return dst


def fetch_mmar(root: Path, dry_run: bool) -> None:
    print(f"计划：\n  1) {MMAR_META_URL} → {root}/MMAR-meta.jsonl"
          f"\n  2) HF {MMAR_REPO}:mmar-audio.tar.gz → 解到 {root}/audio/")
    if dry_run:
        return
    _http_get(MMAR_META_URL, root / "MMAR-meta.jsonl")
    tar = _hf_download(MMAR_REPO, "mmar-audio.tar.gz", root)
    if (root / "audio").exists():
        print(f"[skip] {root}/audio 已存在，不重复解压")
        return
    print(f"[tar] 解压 {tar}", flush=True)
    with tarfile.open(tar) as tf:
        tf.extractall(root)  # noqa: S202 - 官方发布包
    print(f"[ok] 音频 {len(list((root / 'audio').glob('*')))} 个")


def fetch_mmau(root: Path, dry_run: bool) -> None:
    audio_dir = root / "test-mini-audios"
    print(f"计划：\n  1) {MMAU_META_URL} → {root}/mmau-test-mini.json"
          f"\n  2) HF {MMAU_AUDIO_REPO}:{MMAU_AUDIO_FILE} → 摊成 {audio_dir}/<id>.wav")
    if dry_run:
        return
    _http_get(MMAU_META_URL, root / "mmau-test-mini.json")
    if audio_dir.exists() and any(audio_dir.iterdir()):
        print(f"[skip] {audio_dir} 已有文件，不重复摊开")
        return
    pq = _hf_download(MMAU_AUDIO_REPO, MMAU_AUDIO_FILE, root)
    try:
        import pyarrow.parquet as pqlib
    except ImportError:  # pragma: no cover
        raise SystemExit("缺 pyarrow：pip install pyarrow")

    audio_dir.mkdir(parents=True, exist_ok=True)
    table = pqlib.read_table(pq)
    cols = table.column_names
    audio_col = next((c for c in ("context", "audio") if c in cols), None)
    if audio_col is None:
        raise SystemExit(f"parquet 里找不到音频列，实有列：{cols}")
    n = 0
    for batch in table.to_batches():
        d = batch.to_pydict()
        for i, a in enumerate(d[audio_col]):
            # HF Audio feature 落到 parquet 是 {"bytes": ..., "path": ...}
            attrs = d.get("other_attributes", [None] * len(d[audio_col]))[i]
            meta = json.loads(attrs) if isinstance(attrs, str) else (attrs or {})
            sid = meta.get("id")
            if not sid:
                continue
            raw = a.get("bytes") if isinstance(a, dict) else None
            if raw is None:
                print(f"[warn] {sid} 没有内嵌音频字节，跳过")
                continue
            (audio_dir / f"{sid}.wav").write_bytes(raw)
            n += 1
    print(f"[ok] 摊出 {n} 个音频 → {audio_dir}")


#: 加新 benchmark 时在这里补一行
FETCHERS = {"mmar": fetch_mmar, "mmau": fetch_mmau}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=sorted(FETCHERS))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不下载")
    args = ap.parse_args()
    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    FETCHERS[args.benchmark](root, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
