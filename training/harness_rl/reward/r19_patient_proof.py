"""K evidence positions v2: deterministic projection, unchanged scoring validation."""

from __future__ import annotations

import json
import re
from typing import Any, NoReturn

from harness_rl.reward.r19_transport import catalog
from harness_rl.schema.json_reply import _unique
from harness_rl.schema.json_contract import JudgmentValidationError

CONTRACT = "k-proof-v2"
INSTRUCTION = (
    "\n当前唯一输出协议k-proof-v2：每题保留id/status/score/opportunity/reason，将quotes替换为evidence。"
    '1或2分：evidence={"patient_refs":{"tN.p":"tN.p/q编号","tM.p":"tM.p/q编号"},'
    '"context_ref":null或一个本场引用ID}。patient_refs恰好两个不同患者发言键，各选该发言一条引用；'
    "同一轮的两句不能用作两个键。程序按实际轮次还原排序。"
    '0分：evidence={"opportunity_ref":"机会引用ID","response_ref":"该机会之后的患者引用ID"}。'
    "NA：evidence=null且score=null、opportunity=false，并有无机会的明确情境依据。"
    "评分按完整对话和原锚点决定，不能因难找证据降分或改NA；不得输出quotes或其他字段。"
)


def _quotes(evidence: Any, score: Any, refs: dict[str, Any]) -> list[str]:
    def reject(rule: str) -> NoReturn:
        raise JudgmentValidationError(rule, contract=CONTRACT)

    if type(score) is not int:
        reject("K scored value must be an integer")
    if not isinstance(evidence, dict):
        reject("K evidence must be an object for scored items")
    if score in (1, 2):
        if set(evidence) != {"patient_refs", "context_ref"}:
            reject("K positive evidence requires patient_refs and context_ref")
        pair = evidence["patient_refs"]
        if not isinstance(pair, dict) or len(pair) != 2:
            reject("K requires two distinct patient turn keys")
        for sid, ref in pair.items():
            if (
                not re.fullmatch(r"t[0-9]+\.p", sid)
                or not isinstance(ref, str)
                or ref not in refs
                or refs[ref]["segment"] != sid
                or refs[ref]["role"] != "patient"
            ):
                reject("K patient key and quote must identify the same current patient turn")
        result = list(pair.values())
        if evidence["context_ref"] is not None:
            result.append(evidence["context_ref"])
    elif score == 0:
        if set(evidence) != {"opportunity_ref", "response_ref"}:
            reject("K zero evidence requires opportunity_ref and response_ref")
        result = [evidence["opportunity_ref"], evidence["response_ref"]]
    else:
        reject("K scored value must be 0, 1 or 2")
        return []
    if any(not isinstance(q, str) or q not in refs for q in result):
        reject("K unknown current quote reference")
    if score in (1, 2):
        result.sort(key=lambda q: (int(refs[q]["segment"][1:-2]), refs[q]["segment"][-1]))
    return result


def parse_proof(
    content: str, finish: str, public: dict[str, Any], ids: list[str]
) -> dict[str, Any]:
    from harness_rl.reward.r19_patient_judge import parse_k

    obj = json.loads(content, object_pairs_hook=_unique)
    if not isinstance(obj, dict) or set(obj) != {"items"} or not isinstance(obj["items"], list):
        raise JudgmentValidationError("K envelope requires only items", allowed_ids=ids)
    refs = {
        f"{q['segment']}/{k}": q
        for k, q in catalog(public).items()
        if re.fullmatch(r"t[0-9]+\.[cp]", q["segment"])
    }
    projected = []
    if len(obj["items"]) != len(ids):
        raise JudgmentValidationError("K missing or extra items", allowed_ids=ids)
    seen = set()
    fields = {"id", "status", "score", "opportunity", "reason", "evidence"}
    for row in obj["items"]:
        if not isinstance(row, dict) or set(row) != fields:
            raise JudgmentValidationError("invalid K proof fields", allowed_fields=sorted(fields))
        if not isinstance(row["id"], str) or row["id"] not in ids or row["id"] in seen:
            raise JudgmentValidationError("K unknown or duplicate item", allowed_ids=ids)
        seen.add(row["id"])
        item = dict(row)
        evidence = item.pop("evidence")
        if row["status"] == "na":
            if evidence is not None:
                raise JudgmentValidationError("K NA evidence must be null")
            item["quotes"] = []
        else:
            item["quotes"] = _quotes(evidence, row["score"], refs)
        projected.append(item)
    return parse_k(json.dumps(dict(items=projected)), finish, public, ids, scoped_ids=True)
