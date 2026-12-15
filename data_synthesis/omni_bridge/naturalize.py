"""
naturalization 事后 QA：artifact 清理 + 自然度指标（纯函数，无第三方依赖）。

不改写对话语义，只清理咨询师侧问题轮（技术故障轮、连续重复轮），并计算自然度指标。
患者（来访者）轮为黑盒，不做清理。
"""
import copy
import json
import re
from typing import Any, Dict, List, Tuple

GLITCH_MARKERS = ("我遇到了一些技术问题", "我现在遇到了一些技术问题", "技术问题", "系统错误")
EMPATHY_TEMPLATES = ("我听到了", "我能感受到", "听起来", "我能理解")

_SENT_RE = re.compile(r"[^。！？…!?]*[。！？…!?]|[^。！？…!?]+$")
_STRIP_PAREN = re.compile(r"（[^）]*）|\([^)]*\)")


def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    return [s for s in (m.group().strip() for m in _SENT_RE.finditer(text)) if s]


def count_questions(text: str) -> int:
    return sum(1 for s in split_sentences(text) if s.endswith("？") or s.endswith("?"))


def _is_glitch(text: str) -> bool:
    return any(marker in (text or "") for marker in GLITCH_MARKERS)


def clean_result(result: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """返回 (清理后的深拷贝, 被清理项日志)。只清理 therapist 侧：故障轮/连续重复轮 → 置空。"""
    out = copy.deepcopy(result)
    removed: List[Dict[str, Any]] = []
    for s in out.get("sessions", []):
        prev_ther = None
        for t in s.get("turns", []):
            ther = t.get("therapist_message", "") or ""
            if _is_glitch(ther):
                removed.append({"session_index": s.get("session_index"),
                                "turn": t.get("turn_number"), "reason": "glitch"})
                t["therapist_message"] = ""
            elif ther and ther == prev_ther:
                removed.append({"session_index": s.get("session_index"),
                                "turn": t.get("turn_number"), "reason": "dup_therapist"})
                t["therapist_message"] = ""
            prev_ther = ther or prev_ther
    return out, removed


def naturalness_metrics(result: Dict[str, Any]) -> Dict[str, Any]:
    """基于原始（未清理）result 统计咨询师侧自然度指标。"""
    ther_turns = 0
    question_turns = 0
    total_sentences = 0
    question_sentences = 0
    declarative_sentences = 0
    empathy_template_turns = 0
    total_chars = 0
    glitch_turns = 0
    dup_ther = 0
    for s in result.get("sessions", []):
        prev_ther = None
        for t in s.get("turns", []):
            ther = t.get("therapist_message", "") or ""
            if not ther:
                continue
            ther_turns += 1
            total_chars += len(_STRIP_PAREN.sub("", ther))
            if _is_glitch(ther):
                glitch_turns += 1
            if ther == prev_ther:
                dup_ther += 1
            prev_ther = ther
            sents = split_sentences(ther)
            total_sentences += len(sents)
            q = sum(1 for x in sents if x.endswith("？") or x.endswith("?"))
            question_sentences += q
            declarative_sentences += (len(sents) - q)
            if q > 0:
                question_turns += 1
            if any(tpl in ther for tpl in EMPATHY_TEMPLATES):
                empathy_template_turns += 1
    denom = max(1, ther_turns)
    sdenom = max(1, total_sentences)
    return {
        "therapist_turns": ther_turns,
        "question_turn_ratio": round(question_turns / denom, 3),
        "declarative_ratio": round(declarative_sentences / sdenom, 3),
        "empathy_template_turn_ratio": round(empathy_template_turns / denom, 3),
        "avg_therapist_chars": round(total_chars / denom, 1),
        "glitch_turns": glitch_turns,
        "duplicate_therapist_turns": dup_ther,
    }


def naturalize_file(result_path: str, out_path: str) -> Dict[str, Any]:
    """读取 result.json → 计算指标 + 清理 → 写清理后文件 + sidecar 指标。返回指标。"""
    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)
    metrics = naturalness_metrics(result)
    cleaned, removed = clean_result(result)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    sidecar = out_path + ".metrics.json"
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "removed": removed}, f, ensure_ascii=False, indent=2)
    return metrics


def cmd_naturalize(args) -> None:
    metrics = naturalize_file(args.result, args.out)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
