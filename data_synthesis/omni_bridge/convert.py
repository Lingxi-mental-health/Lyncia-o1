"""把 cbt_agent_demo 的 ExperimentResult(result.json) 转成 omnieval 的 dataset 目录。

omnieval 期望（见 Counsel omnieval/data_adapter.py）：
    data_root/visitor-{id}_{name}/session_NN/record_anonymized.txt
每行 ``咨询师: …`` / ``来访者: …``；visitor 目录名正则为 ``^visitor-([^_]+)_(.+)$``，
故 id 段**不能含下划线**。

cbt 的一个 ExperimentResult == 一个 visitor；其 sessions[].session_index 为 0-based，
映射到 omnieval 的 1-based session_NN（顺序决定 baseline/terminal 跨 session 聚合）。
每个 TurnRecord 有 patient_message + therapist_message，逐轮展开为「来访者→咨询师」两行。

本模块为纯函数、无第三方依赖，可独立单测。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

TRANSCRIPT_FILENAME = "record_anonymized.txt"

_ID_SANITIZE = re.compile(r"[^0-9A-Za-z]+")     # id 段去掉下划线等（omnieval _VISITOR_RE 约束）
_NAME_STRIP = re.compile(r"[\\/\r\n\t]+")        # name 段去掉路径分隔/控制符（保留中文）
_WS = re.compile(r"\s+")


def _sanitize_id(raw: str) -> str:
    return _ID_SANITIZE.sub("", raw or "") or "sim"


def _sanitize_name(raw: str) -> str:
    return _NAME_STRIP.sub("", (raw or "").strip()) or "visitor"


def _one_line(text: str) -> str:
    """把单条消息内的换行/多空白折叠为一行，避免被 omnieval 续行逻辑误并到上一轮。"""
    return _WS.sub(" ", (text or "").replace("\n", " ")).strip()


def _load(result: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(result, (str, Path)):
        return json.loads(Path(result).read_text(encoding="utf-8"))
    return result


def build_transcript(turns: List[Dict[str, Any]]) -> str:
    """把一个 session 的 turns 渲染成 omnieval 逐行文本（来访者→咨询师）。"""
    lines: List[str] = []
    for t in turns:
        pm = _one_line(t.get("patient_message", ""))
        tm = _one_line(t.get("therapist_message", ""))
        if pm:
            lines.append(f"来访者: {pm}")
        if tm:
            lines.append(f"咨询师: {tm}")
    return ("\n".join(lines) + "\n") if lines else ""


def resolve_visitor_key(
    result: Dict[str, Any],
    visitor_id: Optional[str] = None,
    visitor_name: Optional[str] = None,
) -> str:
    """推导 omnieval 的 visitor 目录名 visitor-{id}_{name}。"""
    sessions = result.get("sessions") or []
    cfg = result.get("config") or {}
    raw_id = (
        visitor_id
        or cfg.get("profile_id")
        or (sessions[0].get("cbt_user_id") if sessions else None)
        or result.get("experiment_name")
        or "sim"
    )
    raw_name = visitor_name or result.get("experiment_name") or "visitor"
    return f"visitor-{_sanitize_id(str(raw_id))}_{_sanitize_name(str(raw_name))}"


def convert_experiment_result(
    result: Union[str, Path, Dict[str, Any]],
    data_root: Union[str, Path],
    visitor_id: Optional[str] = None,
    visitor_name: Optional[str] = None,
    transcript_filename: str = TRANSCRIPT_FILENAME,
) -> Dict[str, Any]:
    """转换单个 ExperimentResult 到 data_root 下的 omnieval dataset 目录。

    返回 {visitor_key, visitor_dir, sessions:[{session_index, session_name, path, n_turns}]}。
    """
    data = _load(result)
    data_root = Path(data_root)
    visitor_key = resolve_visitor_key(data, visitor_id, visitor_name)
    visitor_dir = data_root / visitor_key

    sessions = sorted(
        data.get("sessions") or [],
        key=lambda s: s.get("session_index", 0),
    )
    written: List[Dict[str, Any]] = []
    for s in sessions:
        idx = int(s.get("session_index", 0))
        session_no = idx + 1                      # cbt 0-based → omnieval 1-based
        session_name = f"session_{session_no:02d}"
        turns = s.get("turns") or []
        transcript = build_transcript(turns)
        out_dir = visitor_dir / session_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / transcript_filename
        out_path.write_text(transcript, encoding="utf-8")
        written.append({
            "session_index": idx,
            "session_name": session_name,
            "path": str(out_path),
            "n_turns": len(turns),
        })
    return {
        "visitor_key": visitor_key,
        "visitor_dir": str(visitor_dir),
        "sessions": written,
    }


def convert_public_dialogue(bundle, data_root):
    """Convert validated C1 in a fresh output directory, with an audit sidecar."""
    from runner.evaluation import to_omni_files, write_new_files

    files = to_omni_files(_load(bundle))
    write_new_files(data_root, files)
    return {"data_root": str(data_root), "files": sorted(files)}
