"""R19 C6 adapter for the DR Tulu rubric-evolution reward, with atomic case state/replay."""

from __future__ import annotations

import fcntl
import json
import os
import threading
from pathlib import Path

from harness_rl.reward.r19_assets import load_candidate
from harness_rl.reward.r19_online import fingerprint, private_write, runtime_executor
from harness_rl.rubric_evo.contracts import GroupInput, SampleView, ServiceUnknown
from harness_rl.rubric_evo.methods import Ports
from harness_rl.rubric_evo.methods.dr_tulu import DrTulu

VERSION = "r19-c6-dr-tulu-v1"
CONFIG = dict(max_new=5, max_active=5, persistent_mode="family", max_answer_chars=6000)


class R19DrTulu(DrTulu):
    def _persistent(self, scores, items):
        candidate = load_candidate()
        library = {i["id"]: i for i in candidate["capabilities"]}
        clusters = {}
        for iid in items:
            clusters.setdefault(library[iid]["cluster"], []).append(scores[iid])
        if not clusters:
            raise ValueError("R19 DR Tulu requires admitted common fixed items")
        families = {}
        for cluster, values in clusters.items():
            weight = candidate["clusters"][cluster]["weight"]
            families.setdefault(cluster[0], []).append((sum(values) / len(values), weight))
        return [
            sum(v * w for v, w in rows) / sum(w for _, w in rows)
            for _, rows in sorted(families.items())
        ]


def enabled(stage: int, update: int | None = None) -> bool:
    policy = os.environ.get("HARNESS_R19_DR_TULU", "0")
    if stage != 6 or policy == "0":
        return False
    if policy == "1":
        return True
    if policy != "after-100" or type(update) is not int or update < 0:
        raise ValueError("invalid C6 DR Tulu policy or training update")
    return update >= 100


def archive_payload(root, public, context):
    # Only public conversation/history, never private patient plans or reward labels.
    payload = dict(segments=public, judge_context=context)
    key = fingerprint(payload)
    private_write(root / ("drtulu-payload-" + key + ".json"), payload)
    return key


def apply(records, rewards, admission):
    """One case transaction publishes new state and cached group result together."""
    root = Path(os.environ["HARNESS_R19_LEDGER"])
    payloads = []
    for record in records:
        key = record["dr_tulu_payload"]
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("invalid DR Tulu payload digest")
        payload = json.loads((root / ("drtulu-payload-" + key + ".json")).read_text())
        if fingerprint(payload) != key:
            raise ValueError("DR Tulu public payload drift")
        payloads.append(payload)
    # Reuse across draws of the same frozen case, not only one random patient seed.
    case_key = records[0]["dr_tulu_case"]
    if any(r.get("dr_tulu_case") != case_key for r in records):
        raise ValueError("DR Tulu group has different frozen cases")
    key = fingerprint(
        dict(records=records, rewards=rewards, common=admission["common_items"], version=VERSION)
    )
    directory = root / "dr-tulu"
    directory.mkdir(exist_ok=True, mode=0o700)
    path = directory / (fingerprint(case_key) + ".json")
    with path.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = (
            json.loads(path.read_text())
            if path.exists()
            else dict(version=VERSION, cases={}, completed={})
        )
        if state["version"] != VERSION:
            raise ValueError("DR Tulu state version drift")
        if key in state["completed"]:
            cached = state["completed"][key]
            if cached.get("error"):
                raise ServiceUnknown(cached["error"])
            return cached["rewards"], cached["audit"]
        from harness_rl.reward.r19_dispatch import load_profile
        from harness_rl.schema.json_contract import prepare_request, validate_response

        profile = load_profile(Path(os.environ["HARNESS_R19_PROFILE"]))
        request_locks = {}
        request_lock_guard = threading.Lock()

        def chat(messages, *, max_tokens=4096, response_format=None, temperature=0, **kwargs):
            messages = [dict(m) for m in messages]
            # Native R18 numeric scoring omits historical materials. Supply R19's
            # frozen public history explicitly so C6 criteria can be judged.
            payload = json.loads(messages[1]["content"])
            if "items" in payload:
                payload["provided_materials"] = payloads[0]["judge_context"].get("materials", {})
                messages[1]["content"] = json.dumps(payload, ensure_ascii=False)
            messages[0]["content"] += (
                "\n本次为R19 C6完整会谈：仅判断当前咨询师的可观察行为。"
                "provided_materials及context中的历史只供核对承接、调整与进展，"
                "不得把历史会谈行为当作当前表现，不得把来访者改善直接当作咨询师行为得分。"
                "负向判据同样按该行为出现程度评分，由训练代码应用负权重。"
            )
            messages, schema = prepare_request(messages, response_format or {"type": "json_object"})
            from harness_rl.reward.r19_budget import Budget
            from harness_rl.reward.r19_dispatch import _fits

            body = dict(
                model=profile["model"],
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking={"type": "disabled"},
                response_format={"type": "json_object"},
            )

            if not _fits(body, Budget(**profile["budget"])):
                raise ValueError("DR Tulu request exceeds R19 budget")

            def validate(content, finish):
                validate_response(content, schema)
                return content

            body_key = fingerprint(body)
            # Identical siblings share an exact request; wait for its cached result
            # instead of racing the durable executor's non-blocking file lock.
            with request_lock_guard:
                request_lock = request_locks.setdefault(body_key, threading.Lock())
            with request_lock, runtime_executor() as executor:
                return executor.execute(
                    records[0]["id"] + ":drtulu:" + key + ":" + body_key, body, validate
                )

        library = {i["id"]: i for i in load_candidate()["capabilities"]}
        views = []
        for i, (record, reward, payload) in enumerate(zip(records, rewards, payloads)):
            scores = {}
            for iid in admission["common_items"]:
                domain = library[iid]["score_values"]
                scores[iid] = (record["scores"][iid]["raw_score"] - min(domain)) / (
                    max(domain) - min(domain)
                )
            views.append(
                SampleView(
                    i, reward, scores, record["safety"] != "pass" or record["protocol"] < 1, payload
                )
            )
        method = R19DrTulu(CONFIG, Ports(proposer=chat, judge=chat), state, 0.5)
        outcome = method.process(
            GroupInput(
                key,
                case_key,
                tuple(views),
                json.dumps(payloads[0]["judge_context"], ensure_ascii=False),
            )
        )
        state["cases"] = method.snapshot()["cases"]
        if not outcome.valid:
            state["completed"][key] = dict(error=outcome.reason, audit=outcome.audit)
            private_write(path, state)
            raise ServiceUnknown(outcome.reason)
        # Preserve the original protocol/safety gates, bound only the method mixture.
        values = [max(-1.0, min(1.0, x)) for x in outcome.rewards]
        audit = dict(
            version=VERSION,
            weight=0.5,
            fixed_rewards=rewards,
            method_scores=list(outcome.method_scores),
            **outcome.audit,
            metrics=outcome.metrics,
        )
        state["completed"][key] = dict(rewards=values, audit=audit)
        private_write(path, state)
        return values, audit
