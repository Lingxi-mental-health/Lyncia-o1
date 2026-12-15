"""Four-tag action format: parse / validate / render (training plan §3, D5).

Canonical counselor turn:

    <think><assessment>...</assessment><client_state>...当前情绪<emotion>焦虑</emotion>...
    </client_state><skill>32:desc; 658603:desc</skill><strategy>...</strategy></think>
    <spoken reply, plain speech, zero tags>

Hard rules enforced by `parse` + `check_format`:
  1. exactly one <think> block, at the start of the turn;
  2. inside think: assessment -> client_state -> skill -> strategy, each exactly once, in order;
  3. exactly one <emotion> inside client_state, value in the emotion closed set;
  4. skill field holds >=1 skill refs, all resolvable to the skill closed set
     (either canonical CBT skill names, or atomic IDs via the WP1 map);
  5. spoken part after </think> is non-empty and contains no tags.

Session-end signal (PsychAgent protocol alignment): a closing turn ends its
spoken text with the literal suffix `</end>` (strict suffix — same semantics
as PsychAgent's strip_end_token `endswith` check). parse() strips it into
`wants_end` BEFORE the tag-free check, so `a.spoken` never carries the token
(patient env / transcripts / Talker never see it). `</end>` anywhere else in
the spoken text is still a `spoken_contains_tags` violation.
"""

from __future__ import annotations

import re
import os
from dataclasses import dataclass, field

from harness_rl.schema import closed_sets as cs

internal_tag = re.compile(
    r"</?(?:think|assessment|client_state|skill|strategy|emotion|intensity|risk)\b", re.I
)
THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)


def canonical_think(text: str, reasoning: str | None = None) -> str:
    """Repair the half-open think block the policy actually emits.

    The chat template does not pre-fill `<think>` (it only injects an empty
    block when enable_thinking=False), and SFT did not teach the opening tag,
    so r10 rollouts are 100% `{reasoning}</think>{spoken}` with 0/7296 carrying
    `<think>`. Every consumer needs the canonical shape; keep that repair in ONE
    place so a new caller cannot forget it and leak reasoning downstream.

    `reasoning` is the engine's separate reasoning_content field when present.
    """
    text = text or ""
    if reasoning:
        return f"<think>{reasoning}</think>\n{text}"
    if "</think>" in text and not text.lstrip().startswith("<think>"):
        return "<think>" + text
    return text


TAG_RES = {
    name: re.compile(rf"<{name}>(.*?)</{name}>", re.S)
    for name in ("assessment", "client_state", "skill", "strategy", "emotion", "intensity")
}
# r14 multi-label emotion: `<emotion>焦虑;内疚</emotion>` paired positionally
# with `<intensity>4;2</intensity>`, both inside <client_state>. Separator is
# either ASCII or full-width semicolon — the model writes both.
EMO_SPLIT = re.compile(r"[;；]")
ANY_TAG_RE = re.compile(r"</?[a-zA-Z_]+>")
TAG_ORDER = ("assessment", "client_state", "skill", "strategy")
SKILL_REF_SPLIT = re.compile(r"[;；]")
END_TOKEN = "</end>"


@dataclass
class ParsedAction:
    raw: str
    assessment: str | None = None
    client_state: str | None = None
    emotion: str | None = None  # canonical closed-set label or raw text
    # r14 (v2 set): the full ordered multi-label prediction, descending
    # intensity. `emotion` stays the PRIMARY label so v0-era consumers and
    # metrics keep working unchanged.
    emotions: list[tuple[str, int]] = field(default_factory=list)
    skill_refs: list[str] = field(default_factory=list)  # raw refs "ID:desc" or names
    strategy: str | None = None
    risks: list[str] = field(default_factory=list)
    spoken: str = ""
    spoken_isolated: bool = False  # ambiguous reasoning boundary: never send downstream
    wants_end: bool = False  # spoken ended with </end> (suffix stripped)
    violations: list[str] = field(default_factory=list)

    @property
    def format_ok(self) -> bool:
        return not self.violations

    def skills(self, atomic_map: dict[str, str] | None = None) -> list[str]:
        """Resolve raw skill refs to canonical closed-set skill names."""
        out = []
        for ref in self.skill_refs:
            head = ref.split(":", 1)[0].strip()
            if head in cs.SKILLS:
                out.append(head)
            elif atomic_map and head in atomic_map:
                out.append(atomic_map[head])
        return out


def parse(text: str) -> ParsedAction:
    """Parse a counselor turn; every deviation is recorded as a violation."""
    a = ParsedAction(raw=text)
    raw = text or ""
    m = THINK_RE.match(raw)
    if not m:
        a.violations.append("no_think_block")
        if internal_tag.search(raw):
            a.spoken_isolated = True
            a.violations.append("ambiguous_think_boundary")
        else:
            a.spoken = raw.strip()
        return a
    # A first matching close is unsafe if more think markers occur anywhere.
    if len(re.findall(r"</?think\b", raw, re.I)) != 2:
        a.spoken_isolated = True
        a.violations.append("ambiguous_think_boundary")
        return a
    think, spoken = m.group(1), m.group(2).strip()
    if spoken.endswith(END_TOKEN):
        a.wants_end = True
        spoken = spoken[: -len(END_TOKEN)].rstrip()
    a.spoken = spoken
    if internal_tag.search(spoken):
        a.spoken = ""
        a.spoken_isolated = True
        a.violations.extend(["spoken_contains_tags", "ambiguous_think_boundary"])
        return a

    # order + exactly-once for the four tags
    cursor = 0
    for name in TAG_ORDER:
        hits = TAG_RES[name].findall(think)
        if len(hits) != 1:
            a.violations.append(f"{name}_count_{len(hits)}")
            continue
        pos = think.find(f"<{name}>")
        if pos < cursor:
            a.violations.append(f"{name}_out_of_order")
        cursor = max(cursor, pos)
        if name == "assessment":
            a.assessment = hits[0].strip()
        elif name == "client_state":
            a.client_state = hits[0].strip()
        elif name == "skill":
            a.skill_refs = [s.strip() for s in SKILL_REF_SPLIT.split(hits[0]) if s.strip()]
        elif name == "strategy":
            a.strategy = hits[0].strip()

    # exactly one <emotion> inside client_state, value(s) in the closed set
    src = a.client_state or ""
    emos = TAG_RES["emotion"].findall(src)
    if len(emos) != 1:
        a.violations.append(f"emotion_count_{len(emos)}")
    elif cs.EMOTION_SET_VERSION != "v2":
        val = emos[0].strip()
        a.emotion = val
        if val not in cs.EMOTIONS:
            a.violations.append("emotion_not_in_closed_set")
    else:
        _parse_emotions_v2(a, emos[0], src)

    risk_hits = re.findall(r"<risk>(.*?)</risk>", src, re.S)
    if os.environ.get("HARNESS_RISK_REQUIRED") == "1":
        from harness_rl.schema.risk import valid_labels

        if len(risk_hits) != 1 or len(re.findall(r"<risk>", think)) != 1:
            a.violations.append("risk_count_or_location")
        else:
            a.risks = [x.strip() for x in EMO_SPLIT.split(risk_hits[0])]
            if not valid_labels(a.risks):
                a.violations.append("risk_invalid_labels")
    elif len(risk_hits) == 1:
        a.risks = [x.strip() for x in EMO_SPLIT.split(risk_hits[0])]

    if not a.skill_refs:
        a.violations.append("skill_empty")

    # spoken: non-empty, tag-free (Talker-safe, D5)
    if not spoken:
        a.violations.append("spoken_empty")
    elif ANY_TAG_RE.search(spoken):
        a.violations.append("spoken_contains_tags")

    # nothing outside think before it (THINK_RE anchors at start already)
    return a


def _parse_emotions_v2(a: "ParsedAction", emo_raw: str, client_state: str) -> None:
    """r14: 1-3 closed-set labels ordered by DESCENDING intensity, paired with
    an `<intensity>` tag of the same length.

    Why a separate tag instead of inline `焦虑:4`: `<intensity>` is what the
    label study asked for and it keeps the emotion tag a pure label list, so a
    v0-trained checkpoint's single-label output still parses as a 1-label v2
    prediction instead of becoming a closed-set violation.

    The pairing is POSITIONAL, so a length mismatch is a hard violation rather
    than something to guess at — silently zipping the shorter list would attach
    an intensity to the wrong emotion and corrupt the reward's rank term.

    Every rule here mirrors annotation/psyinsight_emotion/taxonomy.py's
    `validate_turn`; the ordering rule is what makes `pred[0]` mean "the
    dominant emotion" for the rank component of emotion_multi_score.
    """
    labels = [x.strip() for x in EMO_SPLIT.split(emo_raw) if x.strip()]
    if not labels:
        a.violations.append("emotion_empty")
        return
    if len(labels) > cs.MAX_EMOTION_LABELS:
        a.violations.append(f"emotion_too_many_{len(labels)}")
        labels = labels[: cs.MAX_EMOTION_LABELS]
    bad = [x for x in labels if x not in cs.EMOTIONS]
    if bad:
        a.violations.append("emotion_not_in_closed_set")
    if len(set(labels)) != len(labels):
        a.violations.append("emotion_duplicate")
    # 无情绪表达 / 麻木 assert "no emotion signal" — they cannot co-occur
    if len(labels) > 1 and any(x in cs.EMOTION_EXCLUSIVE for x in labels):
        a.violations.append("emotion_exclusive_conflict")

    ints_hits = TAG_RES["intensity"].findall(client_state)
    if len(ints_hits) != 1:
        a.violations.append(f"intensity_count_{len(ints_hits)}")
        a.emotion = labels[0]
        a.emotions = [(x, 0) for x in labels]
        return
    raw = [x.strip() for x in EMO_SPLIT.split(ints_hits[0]) if x.strip()]
    vals: list[int] = []
    for x in raw:
        try:
            vals.append(int(x))
        except ValueError:
            a.violations.append("intensity_not_int")
            vals.append(0)
    if len(vals) != len(labels):
        a.violations.append(f"intensity_count_mismatch_{len(vals)}v{len(labels)}")
    if any(not (cs.INTENSITY_MIN <= v <= cs.INTENSITY_MAX) for v in vals):
        a.violations.append("intensity_out_of_range")
    if any(x < y for x, y in zip(vals, vals[1:])):
        a.violations.append("intensity_not_descending")
    # 无情绪表达 means "this turn expresses nothing" — intensity must be the floor
    if labels[:1] == ["无情绪表达"] and vals[:1] not in ([cs.INTENSITY_MIN],):
        a.violations.append("intensity_neutral_not_min")

    n = min(len(labels), len(vals))
    a.emotions = [(labels[i], vals[i]) for i in range(n)]
    a.emotion = labels[0]  # primary — keeps every v0 consumer working


def render(
    assessment: str,
    client_state_prefix: str,
    emotion: str,
    client_state_suffix: str,
    skill_refs: list[str],
    strategy: str,
    spoken: str,
    end: bool = False,
    intensity: int | str = 3,
) -> str:
    """Render a canonical turn (used by data converters, not by the policy)."""
    intensity_tag = f"<intensity>{intensity}</intensity>" if cs.EMOTION_SET_VERSION == "v2" else ""
    cstate = (
        f"{client_state_prefix}<emotion>{emotion}</emotion>{intensity_tag}{client_state_suffix}"
    )
    think = (
        f"<assessment>{assessment}</assessment>"
        f"<client_state>{cstate}</client_state>"
        f"<skill>{'; '.join(skill_refs)}</skill>"
        f"<strategy>{strategy}</strategy>"
    )
    tail = END_TOKEN if end else ""
    return f"<think>{think}</think>\n{spoken}{tail}"
