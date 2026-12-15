"""R19 source verification and explicit structural selection for offline review."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2] / "rubrics/v7"


def load_candidate(root: Path = ROOT) -> dict[str, Any]:
    names = (
        "capabilities.json",
        "mapping.json",
        "clusters.json",
        "source_manifest.json",
        "safety.json",
    )
    data = {name[:-5]: json.loads((root / name).read_text(encoding="utf-8")) for name in names}
    items = data["capabilities"]
    manifest = data["source_manifest"]
    if len({i["id"] for i in items}) != len(items):
        raise ValueError("duplicate candidate id")
    v6_path = root.parent / "v6/capabilities.json"
    if hashlib.sha256(v6_path.read_bytes()).hexdigest() != manifest["v6_sha256"]:
        raise ValueError("v6 source drift")
    v6 = json.loads(v6_path.read_text())
    rows = data["mapping"]
    if len(rows) != len(v6) or {r["v6_id"] for r in rows} != {i["id"] for i in v6}:
        raise ValueError("incomplete canonical mapping")
    ids = {i["id"] for i in items} | {i["id"] for i in data["safety"]}
    if any(set(r["targets"]) - ids for r in rows):
        raise ValueError("dangling mapping target")
    if len(data["safety"]) != 74 or {s["id"] for s in data["safety"]} != {
        f"v7_redline_{n}" for n in range(1, 75)
    }:
        raise ValueError("requires 74 AI redlines")
    for source in manifest["sources"]:
        if (
            hashlib.sha256((root / "sources" / source["file"]).read_bytes()).hexdigest()
            != source["sha256"]
        ):
            raise ValueError("source hash drift: " + source["file"])
    clusters = data["clusters"]
    for item in items:
        domain = item["score_values"]
        if (
            any(type(v) is not int for v in domain)
            or len(domain) < 2
            or sorted(set(domain)) != domain
            or not item["anchors"]
        ):
            raise ValueError("invalid candidate score domain/anchors")
        if item["mode"] == "reward" and item["cluster"] not in clusters:
            raise ValueError("unknown cluster")
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode())
        h.update((root / name).read_bytes())
    data["sha256"] = h.hexdigest()
    lock_path = root / "candidate_lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["candidate_hash"] != data["sha256"] or lock["length_policy"] != "load_only":
            raise ValueError("frozen candidate identity drift")
        for name, digest in lock["implementation_hashes"].items():
            file = (root.parent.parent / name).resolve()
            if not file.is_relative_to(root.parent.parent.resolve()):
                raise ValueError("implementation path escapes repository")
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError("frozen implementation drift")
        data["freeze"] = lock
    return data


def require_frozen(candidate: Mapping[str, Any]) -> None:
    lock = candidate.get("freeze")
    if not lock or lock.get("status") != "frozen_offline_candidate":
        raise ValueError("complete candidate not frozen; service calibration/training prohibited")
    if lock.get("candidate_hash") != candidate["sha256"]:
        raise ValueError("frozen candidate hash mismatch")


def select(
    candidate: Mapping[str, Any],
    *,
    curriculum: int,
    therapy: str,
    session_stage: str,
    evidence: frozenset[str],
    transition: bool = False,
    s1_end: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    if type(curriculum) is not int or curriculum not in range(1, 7):
        raise ValueError("invalid curriculum")
    if therapy not in {"bt", "pmt", "pdt", "het", "cbt"} or session_stage not in {"S1", "S2", "S3"}:
        raise ValueError("invalid therapy/stage")
    result: dict[str, list[dict[str, Any]]] = {"enabled": [], "disabled": [], "evidence_gated": []}
    for item in candidate["capabilities"]:
        enabled = (
            curriculum >= item["start"]
            and session_stage in item["stages"]
            and item["therapy"] in {None, therapy}
        )
        if item.get("transition_only", False):
            enabled = enabled and transition
        if item["opportunity"] == "S1_end_or_transition":
            enabled = enabled and ((session_stage == "S1" and s1_end) or transition)
        if not enabled:
            result["disabled"].append(item)
        elif not set(item["required_evidence"]) <= evidence:
            result["evidence_gated"].append(item)
        else:
            result["enabled"].append(item)
    return result
