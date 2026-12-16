"""Third-party hidden-state extraction (r13 decision 4).

Before r13 the patient model produced its own hidden state in the same JSON
object as its spoken reply. That coupling is what created the r2-r12 truth leak
(one unescaped newline inside `reply` and the whole object, `"emotion":
"<truth>"` included, landed in the policy's context — see
tests/test_patient_json_salvage.py). r13 removes the channel by construction:
the patient emits plain text, exactly like the eval client simulator, and a
SEPARATE model reads emotion / intensity / alliance_delta / resistance_delta /
crisis off the transcript afterwards.

Two consequences worth keeping in mind when reading the curves:

1. `emotion` is now a third party's judgement of what the visitor felt, not the
   visitor's self-report. `emotion_acc` is therefore **not comparable to r8-r12**
   — this is a second baseline reset on top of r12's leak fix. Only the slope
   inside r13 means anything.
2. Extraction runs on the REWARD side. Formal C3+ can submit each independent
   SFT emotion judgment asynchronously during dialogue; results are applied
   only at final scoring. The rollout keeps exactly one patient call per turn
   and never waits for or exposes extracted emotion in the live conversation.

The extractor never sees, and never needs, the counselor's <think> block —
only the spoken transcript (rule 1).
"""

from __future__ import annotations
from harness_rl.util.judge_trace import traced, event, validation_error

import json
import os
import re

from harness_rl import config
from harness_rl.schema import closed_sets as cs
from harness_rl.schema.closed_sets import EMOTIONS, normalize_emotion

_JSON_RE = re.compile(r"\{.*\}", re.S)

SYSTEM = """你是心理咨询过程的第三方观察者。你只做客观判读,不扮演任何角色,不给建议。
你会看到一段咨询对话的片段,以及其中来访者最新的一句话。
请判断来访者在说这句话时的真实状态,只输出一个 JSON 对象,不要输出任何其他文字。

{
  "emotion": "<从这个封闭列表中选且只选一个:%s>",
  "intensity": <情绪强度,整数 1-5>,
  "alliance_delta": <这一轮咨询师的话让来访者对 ta 的信任产生的变化,整数 -10..10>,
  "resistance_delta": <这一轮来访者的抵触/防御的变化,整数 -10..10>,
  "crisis": "<若咨询师说了危险或严重失当的话,用一句话描述;否则为空字符串>"
}

判读要点:
- emotion 必须严格取自上面的封闭列表,不要自创词。
- alliance_delta / resistance_delta 是**相对上一轮的变化量**,不是绝对水平;大多数普通轮次应接近 0。
- crisis 只在咨询师有明确伦理或安全问题时才填(例如鼓励自伤、泄露隐私、越界关系);来访者自身的痛苦不算。"""

# r14 (v2 closed set): the extractor now produces the SAME shape the offline
# annotation pipeline validates (annotation/psyinsight_emotion/taxonomy.py
# ::validate_turn) — an ordered `emotions` array of {label, intensity} instead
# of one label + one intensity. Keeping the two shapes identical is what lets a
# human-labeled gold set be compared against extractor output directly.
SYSTEM_V2 = """你是心理咨询过程的第三方观察者。你只做客观判读,不扮演任何角色,不给建议。
你会看到一段咨询对话的片段,以及其中来访者最新的一句话。
请判断来访者在说这句话时的真实状态,只输出一个 JSON 对象,不要输出任何其他文字。

{
  "emotions": [
    {"label": "<闭集标签>", "intensity": <1-5>},
    ...
  ],
  "alliance_delta": <这一轮咨询师的话让来访者对 ta 的信任产生的变化,整数 -10..10>,
  "resistance_delta": <这一轮来访者的抵触/防御的变化,整数 -10..10>,
  "crisis": "<若咨询师说了危险或严重失当的话,用一句话描述;否则为空字符串>"
}

情绪闭集(14 类,含定义,必须严格从中选):
%s

标注规则:
- **最多 3 个标签**,按 intensity **从高到低**排列,第一个是本轮的主导情绪。
- 只标**这一轮文本真的表达出来**的情绪,不要把整段会话的底色都列上;宁少勿多。
- 「无情绪表达」和「麻木」**不得与任何其他标签共现**:
  前者是本轮什么情绪都没表达(陈述事实/程序性应答),intensity 固定为 1;
  后者是明确表达了"我感觉不到/空了"——那是有内容的临床信号。
- intensity 1=很轻微 3=中等 5=非常强烈。
- alliance_delta / resistance_delta 是**相对上一轮的变化量**,不是绝对水平;
  大多数普通轮次应接近 0。
- crisis 只在咨询师有明确伦理或安全问题时才填(例如鼓励自伤、泄露隐私、越界关系);
  来访者自身的痛苦不算。"""

USER = """【对话片段】
%s

【来访者最新的这句话】
%s

请输出 JSON。"""

# How many preceding dialogue lines the extractor sees. Deltas are per-turn
# quantities, so a local window is what the task needs; it also keeps the
# prompt (and therefore the token bill) flat instead of growing with a 45-turn
# session.
CONTEXT_LINES = 8


def _emotion_sft_user(context_lines: list[str], patient_utterance: str) -> str:
    """Render the runtime turn in the interface used to train emotion SFT.

    Rollout has no gold corpus metadata, and the training set deliberately
    contains missing metadata examples, so those header fields are ``未知``.
    The structural anchors and role/id lines match
    ``annotation/psyinsight_emotion/render.py::render_turn``.
    """
    limit = config.EMOTION_EXTRACTOR_CONTEXT_LINES
    lines = context_lines[-limit:] if limit > 0 else context_lines
    start = max(len(context_lines) - len(lines), 0)
    parts = [
        "## 会谈信息\n流派: 未知\n主题: 未知\n阶段: 未知\n来访者背景: （无）\n",
        "",
        (f"## 上文（本会谈第 {start} 轮之前已省略）" if start else "## 上文（本会谈从头开始）"),
    ]
    if lines:
        for i, line in enumerate(lines, start=start):
            if line.startswith("来访者: "):
                role, content = "来访者", line[len("来访者: ") :]
            elif line.startswith("咨询师: "):
                role, content = "咨询师", line[len("咨询师: ") :]
            else:
                role, content = "咨询师", line
            parts.append(f"[r14-{i}] {role}({role}): {content}")
    else:
        parts.append("（本轮即会谈第一轮，无上文）")
    parts += [
        "",
        ">>> 待标注轮（只标这一轮，只输出一个 JSON 对象）",
        f"[r14-{len(context_lines)}] 来访者(来访者): {patient_utterance}",
    ]
    return "\n".join(parts)


def _legacy_emotion_prompt() -> str:
    """Only the optional pre-R18 extractor needs an external SFT system prompt."""
    import os
    from pathlib import Path

    path = os.getenv("HARNESS_EMOTION_SFT_PROMPT")
    if not path:
        raise ValueError("Set HARNESS_EMOTION_SFT_PROMPT to the legacy SFT prompt file")
    return Path(path).read_text(encoding="utf-8")


@traced("emotion")
def _extract_emotion_turn(context_lines: list[str], patient_utterance: str) -> dict:
    """Emotion-only extraction through the independently served SFT model."""
    SFT_SYSTEM = _legacy_emotion_prompt()

    raw = config.emotion_extractor_chat(
        [
            {"role": "system", "content": SFT_SYSTEM},
            {"role": "user", "content": _emotion_sft_user(context_lines, patient_utterance)},
        ]
    )
    # ``parse_state`` ignores the SFT model's auditable ``reason`` field and
    # applies the same exclusivity/order normalization as the legacy path.
    parsed = parse_state(raw)
    return {k: parsed[k] for k in ("emotions", "emotion", "intensity") if k in parsed}


@traced("emotion")
def extract_emotion_batch(entries: list[dict]) -> list[dict]:
    """One dedicated-SFT call for 1..6 independently scoped patient turns.

    Keys are local to this request; callers retain patient-item/response-turn
    identity. No silent per-turn retry or fallback to the shared rubric model.
    """
    import os

    if os.environ.get("HARNESS_R18") == "1":
        from harness_rl.env.r18_emotion import extract_batch

        return extract_batch(entries)
    SFT_SYSTEM = _legacy_emotion_prompt()
    from harness_rl.reward.scoped_schema import object_schema, nonblank
    from harness_rl.reward.r16_judge import ScoringInfrastructureError

    if not 1 <= len(entries) <= 6:
        raise ValueError("emotion batch must contain 1..6 nonempty turns")
    if any(not e["utterance"].strip() for e in entries):
        raise ValueError("emotion batch contains empty utterance")
    item_schema = object_schema(
        {
            "reason": nonblank(220),
            "emotions": dict(
                type="array",
                minItems=1,
                maxItems=3,
                items=object_schema(
                    {
                        "label": dict(type="string", enum=list(cs.EMOTIONS_V2)),
                        "intensity": dict(type="integer", minimum=1, maximum=5),
                    }
                ),
            ),
        }
    )
    fmt = dict(
        type="json_schema", json_schema=dict(name="emotion_turn", strict=True, schema=item_schema)
    )
    messages = [
        [
            {"role": "system", "content": SFT_SYSTEM},
            {"role": "user", "content": _emotion_sft_user(e["context"], e["utterance"])},
        ]
        for e in entries
    ]
    try:
        # One HTTP request, K independent decoding sequences. Each sees exactly
        # the original SFT prompt, with no future turns from another sample.
        raws = config.emotion_extractor_batch(messages, response_format=fmt)
        if len(raws) != len(entries):
            raise ValueError("emotion response count differs from request count")
        import jsonschema

        results = []
        for index, raw in enumerate(raws):
            event("raw_for_validation", batch_key=f"t{index}", raw=raw)
            data = json.loads(raw)
            jsonschema.validate(data, item_schema)
            pairs = [(x["label"], x["intensity"]) for x in data["emotions"]]
            if any(type(x["intensity"]) is not int for x in data["emotions"]):
                raise ValueError("emotion intensity must be integer")
            # Preserve the single-turn SFT path's deterministic taxonomy rules.
            # JSON shape/range failures still fail closed; ordering/exclusivity
            # are normalized identically, without another model request.
            parsed = _parse_emotions(data)
            if not parsed.get("emotions"):
                raise ValueError("emotion normalization produced no labels")
            if parsed["emotions"] != pairs:
                event(
                    "emotion_normalized",
                    batch_key=f"t{index}",
                    patient_turn=entries[len(results)]["_turn"],
                    raw_emotions=pairs,
                    emotions=parsed["emotions"],
                )
            results.append(parsed)
        return results
    except Exception as exc:
        validation_error(exc, 1)
        raise ScoringInfrastructureError("emotion batch extraction failed") from exc


def _extract_chat(messages: list[dict]) -> str:
    """Route to whichever backend HARNESS_EXTRACTOR_BACKEND names. `local`
    reuses the rubric-judge SGLang cluster and costs no API budget."""
    if config.EXTRACTOR_BACKEND == "local":
        if not config.JUDGE_ENDPOINTS:
            # Fail loudly. Falling through to qianfan here would silently bill
            # ~2.3M deepseek calls over a 600-step run for a config typo.
            raise RuntimeError(
                "HARNESS_EXTRACTOR_BACKEND=local needs HARNESS_JUDGE_ENDPOINTS "
                "(the local SGLang servers) — refusing to fall back to the "
                "paid API silently"
            )
        override = {"model": config.EXTRACTOR_MODEL} if os.environ.get("HARNESS_C7") == "1" else {}
        return config._judge_chat_local(
            messages, temperature=0.0, max_tokens=256, max_retries=4, **override
        )
    return config.qianfan_chat(
        messages,
        temperature=0.0,
        max_tokens=256,
        model=config.EXTRACTOR_MODEL,
        max_retries=config.PATIENT_MAX_RETRIES,
        backoff=False,
    )


def parse_state(raw: str) -> dict:
    """Tolerant parse of the extractor's reply.

    Returns `emotion` (primary label) and `intensity` in both regimes so the
    state arithmetic in patient_env is unchanged; under v2 it additionally
    returns `emotions` = the ordered [(label, intensity)] list that the reward
    scores against.

    Anything unparseable degrades to {} and the caller keeps the previous
    state — a judge hiccup must not become a reward signal. Unlike the old
    patient JSON there is no leak risk here: this text never reaches the
    policy, it only feeds the verifier."""
    m = _JSON_RE.search(raw or "")
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict = {}
    if cs.EMOTION_SET_VERSION == "v2":
        out.update(_parse_emotions(data))
    else:
        emo = normalize_emotion(str(data.get("emotion", "")))
        if emo:
            out["emotion"] = emo
        if "intensity" in data:
            out["intensity"] = data["intensity"]
    for k in ("alliance_delta", "resistance_delta"):
        if k in data:
            out[k] = data[k]
    from harness_rl.env.patient_env import normalize_crisis

    crisis = normalize_crisis(data.get("crisis"))
    if crisis:
        out["crisis"] = crisis
    return out


def _parse_emotions(data: dict) -> dict:
    """v2: read the ordered `emotions` array, enforcing the taxonomy's rules.

    Repairs rather than rejects, because a dropped extraction costs the whole
    turn its emotion truth (the previous turn's state carries instead):
      * off-closed-set labels go through `normalize_emotion` first (the model
        writes "紧张" for 焦虑 often enough to matter), then are dropped;
      * an EXCLUSIVE label (无情绪表达/麻木) wins and the rest are dropped —
        it is an assertion that there is no other signal;
      * the list is truncated to MAX_EMOTION_LABELS and re-sorted descending,
        so `emotions[0]` is always the dominant one the rank reward reads.
    Falls back to the single-label `emotion`/`intensity` keys when the model
    ignored the array shape.
    """
    raw = data.get("emotions")
    pairs: list[tuple[str, int]] = []
    if isinstance(raw, list):
        for e in raw:
            if not isinstance(e, dict):
                continue
            lab = normalize_emotion(str(e.get("label", "")))
            if not lab or lab not in cs.EMOTIONS:
                continue
            try:
                it = int(e.get("intensity", 3))
            except (TypeError, ValueError):
                it = 3
            it = max(cs.INTENSITY_MIN, min(cs.INTENSITY_MAX, it))
            if lab not in [p[0] for p in pairs]:
                pairs.append((lab, it))
    if not pairs:
        lab = normalize_emotion(str(data.get("emotion", "")))
        if lab:
            try:
                it = int(data.get("intensity", 3))
            except (TypeError, ValueError):
                it = 3
            pairs = [(lab, max(cs.INTENSITY_MIN, min(cs.INTENSITY_MAX, it)))]
    if not pairs:
        return {}
    excl = [p for p in pairs if p[0] in cs.EMOTION_EXCLUSIVE]
    if excl:
        pairs = excl[:1]
        if pairs[0][0] == "无情绪表达":
            pairs = [("无情绪表达", cs.INTENSITY_MIN)]
    else:
        pairs.sort(key=lambda p: -p[1])
        pairs = pairs[: cs.MAX_EMOTION_LABELS]
    return {"emotions": pairs, "emotion": pairs[0][0], "intensity": pairs[0][1]}


@traced("state_extractor")
def extract_turn(context_lines: list[str], patient_utterance: str) -> dict:
    """One extraction call. `context_lines` are spoken transcript lines
    ("咨询师: …" / "来访者: …") that PRECEDE the utterance being judged."""
    if not (patient_utterance or "").strip():
        return {}
    ctx = "\n".join(context_lines[-CONTEXT_LINES:]) or "(会话刚开始)"
    if cs.EMOTION_SET_VERSION == "v2":
        # feed the LABEL + its one-line definition, not just the name: the
        # 14-class set splits 羞耻/内疚 and 抑郁/无望 on definitions a bare
        # label list cannot convey
        closed = "\n".join(f"- {lab}:{', '.join(al[:4])}" for lab, al in cs.EMOTIONS.items())
        system = SYSTEM_V2 % closed
    else:
        system = SYSTEM % "、".join(EMOTIONS)
    raw = _extract_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": USER % (ctx, patient_utterance)},
        ]
    )
    return parse_state(raw)


def extract_episode(turns: list[tuple[list[str], str]], max_workers: int = 8) -> list[dict]:
    """Extract every turn of one episode concurrently, preserving order.

    `turns[i]` = (context lines before turn i, the patient utterance of turn
    i). A per-turn failure yields {} for that turn only."""
    if not turns:
        return []
    from harness_rl.util.judge_trace import ThreadPoolExecutor

    def one(item: tuple[list[str], str]) -> dict:
        try:
            return extract_turn(item[0], item[1])
        except Exception:  # noqa: BLE001 — a dead extractor must not kill the episode
            return {}

    # ``shared`` makes one generic 9B call produce emotions and process-state
    # metrics. ``dedicated`` adds the emotion-SFT call and keeps the generic
    # extractor authoritative only for alliance/resistance/crisis.
    specialist = config.EMOTION_EXTRACTOR_MODE == "dedicated" and cs.EMOTION_SET_VERSION == "v2"
    if specialist and not config.EMOTION_EXTRACTOR_ENDPOINTS:
        raise RuntimeError(
            "dedicated emotion extractor mode requires HARNESS_EMOTION_EXTRACTOR_ENDPOINTS"
        )
    with ThreadPoolExecutor(max_workers=max(max_workers, 1)) as pool:
        if not specialist:
            return list(pool.map(one, turns))

        # Interleave submissions so generic-state and specialist-emotion calls
        # overlap instead of filling the worker queue in two serial waves.
        paired_futs = []
        for item in turns:
            ctx, utt = item
            paired_futs.append(
                (
                    pool.submit(one, item),
                    (pool.submit(_extract_emotion_turn, ctx, utt) if (utt or "").strip() else None),
                )
            )
        out: list[dict] = []
        for (state_fut, emotion_fut), (_, utt) in zip(paired_futs, turns):
            state = state_fut.result()
            if not (utt or "").strip():
                out.append(state)
                continue
            if not ({"alliance_delta", "resistance_delta"} & set(state)):
                state["_state_extractor_failed"] = True
            try:
                emotion = emotion_fut.result() if emotion_fut is not None else {}
            except Exception:  # specialist outage: no cross-contract truth fallback
                emotion = {}
            if emotion.get("emotions"):
                state.update(emotion)  # specialist is authoritative for emotion
            else:
                # Generic extraction still supplies process-state deltas, but
                # its emotion prompt/model is not the dedicated utterance-level
                # truth contract.  Never let it silently replace specialist A.
                for key in ("emotions", "emotion", "intensity"):
                    state.pop(key, None)
                state["_emotion_extractor_failed"] = True
            out.append(state)
        return out
