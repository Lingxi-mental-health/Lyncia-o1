"""Patient (来访者) prompt renderer — byte-parity with PsychAgent's client sim.

r13 decision 2 + 3: the training patient gets the SAME information the eval
patient gets. Before r13 it saw four fields (main_problem / topic /
growth_experiences / core_demands) and nothing about which session it was in;
the eval patient sees the full 10-field `static_traits`, the per-modality
theory profile, the session index, every prior session's abstract and the last
homework. That gap — not a missing termination skill — is the best explanation
for the 14.2-vs-32.6 turn split between training and eval (see the r13 readme
§0 and memory `train-eval-patient-gap`).

Parity contract, mirrored from PsychAgent
`src/sample/core/prompt_manager.py:render_client_dialogue` +
`src/sample/client/simulator.py:generate_client_utterance`:

  * template  = prompts/patient/dialogue.jinja2, a verbatim copy of the eval
                repo's prompts/client/dialogue.jinja2 (parity gate:
                tests/test_patient_prompt_parity.py);
  * rendering = the SAME jinja2 Environment the eval side builds
                (trim_blocks + lstrip_blocks + StrictUndefined, autoescape
                off) and the same trailing `.strip()`, so identical inputs
                give identical bytes — verified against the eval repo's own
                PromptManager on 20 cases (see tests);
  * messages  = [system(the fixed simulator preamble), user(rendered prompt)]
                and NOTHING else.

What "stateless" does and does not mean here — be precise, the short version
misleads. ACROSS sessions the eval patient has memory: session_index, every
prior session's abstract, and last session's homework are all rendered. WITHIN
a session it has none: the template's only in-session input is
【咨询师刚刚的话】 = the counselor's latest utterance. The eval runner does
accumulate a `client_transcript` and pass it as `prior_transcript`, but no
template references that variable, so it is dropped — verified by rendering a
3-exchange history through the eval repo's own PromptManager: only the last
counselor line survives. That asymmetry (counselor keeps full in-session
history, patient does not) looks like an eval-side oversight, but it is what
eval does, so `HARNESS_PATIENT_TRANSCRIPT=eval` (default) reproduces it.
`=full` gives the patient the in-session history back (pre-r13 behavior) for
ablation.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

# Fixed preamble, verbatim from ClientSimulator.generate_client_utterance with
# output_language="中文" (the value every ours/* runtime config sets).
SIMULATOR_SYSTEM = (
    "你是心理咨询来访者模拟器。"
    "请使用中文。"
    "只输出一段真实自然的来访者口语化回应，"
    "不要添加角色前缀、解释或额外格式。"
)

# Which client_info keys form the per-modality profile. Mirrors the eval
# loader's _MODALITY_HARD_FIELDS (src/sample/io/dataset_loader.py) — the
# PsychEval annotations keep these inline in `client_info` while the eval
# profile assets nest them under `theory[<modality>]`; `theory_info` below
# accepts either shape.
MODALITY_FIELDS: dict[str, tuple[str, ...]] = {
    "bt": ("target_behavior",),
    "cbt": ("core_beliefs", "special_situations"),
    "het": ("existentialism_topic", "contact_model"),
    "pdt": ("core_conflict", "object_relations", "behavioral_response_patterns"),
    "pmt": ("exception_events", "force_field"),
}

# The five public fields of the eval `intake_profile` (_PUBLIC_HARD_FIELDS).
_PUBLIC_FIELDS = ("static_traits", "main_problem", "topic", "core_demands", "growth_experiences")


@lru_cache(maxsize=None)
def _template(prompts_dir: str | None = None):
    """Compile with the SAME jinja2 environment the eval side uses.

    This is not cosmetic. PsychAgent's `PromptManager.__post_init__` builds
    `Environment(autoescape=False, undefined=StrictUndefined, trim_blocks=True,
    lstrip_blocks=True)`. A bare `jinja2.Template(...)` has trim_blocks and
    lstrip_blocks OFF, which leaves the `{% for %}`/`{% if %}` lines' newlines
    in place — measured 20-40 extra blank lines per prompt, so the rendered
    bytes differed from eval on all five modalities even though the template
    file is byte-identical.

    (The counselor template in orchestra/renderer.py legitimately uses a bare
    Template: `PsychAgentPromptManager` is a DIFFERENT class and compiles those
    that way. Two prompt families, two environments — don't unify them.)

    StrictUndefined is kept for the same reason: it makes a variable we forgot
    to pass fail loudly instead of rendering as an empty string."""
    from jinja2 import (
        Environment,
        FileSystemLoader,  # deferred: ops step
        StrictUndefined,
    )

    base = Path(prompts_dir) if prompts_dir else PROMPTS_DIR
    env = Environment(
        loader=FileSystemLoader(str(base)),
        autoescape=False,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("patient/dialogue.jinja2")


def intake_profile(client_info: dict) -> dict:
    """The eval ClientCase.intake_profile view of a raw profile dict.

    `render_client_dialogue` normalizes two things before rendering, and we
    reproduce both: a missing/ill-typed `static_traits` falls back to the whole
    basic_info dict, and a missing/ill-typed `growth_experiences` becomes []
    (the template's `{% if %}` then prints "- 未知")."""
    out = {k: client_info.get(k, "") for k in _PUBLIC_FIELDS if k in client_info}
    st = out.get("static_traits")
    if not isinstance(st, dict):
        out["static_traits"] = dict(client_info)
    if not isinstance(out.get("growth_experiences"), list):
        out["growth_experiences"] = []
    return out


def theory_info(raw: dict, client_info: dict, modality: str) -> dict:
    """Per-modality profile block. Eval profile assets nest it under
    `theory[<modality>]`; PsychEval annotations keep the same keys inline in
    `client_info`. Prefer the nested form when present so a selfplay episode
    over the profile pool renders exactly what eval renders."""
    nested = (raw or {}).get("theory")
    if isinstance(nested, dict) and isinstance(nested.get(modality), dict):
        out = dict(nested[modality])
    else:
        out = {k: client_info[k] for k in MODALITY_FIELDS.get(modality, ()) if k in client_info}
    return _normalize_theory(out, modality)


def _normalize_theory(theory: dict, modality: str) -> dict:
    """Mirror of the eval loader's `_normalize_theory_info`.

    The block is rendered as `json.dumps(theory_info, indent=2)`, so anything
    the loader adds shows up verbatim in the patient's prompt. cbt is the only
    modality it touches: each `special_situations` entry gets a default
    `progress: "待解决"` and `analysis: []`. Skipping this made 10 of 50 cbt
    prompts differ from eval — the same case, two different texts.

    The eval version also RAISES on malformed entries (a loader is allowed to
    reject its own dataset); here a bad entry is passed through untouched,
    because refusing to render would zero a rollout episode over a data defect
    the reward has no way to attribute."""
    if modality != "cbt":
        return theory
    situations = theory.get("special_situations")
    if not isinstance(situations, list):
        return theory
    fixed = []
    for item in situations:
        if not isinstance(item, dict):
            fixed.append(item)
            continue
        it = dict(item)
        if not isinstance(it.get("progress"), str) or not it["progress"].strip():
            it["progress"] = "待解决"
        analysis = it.get("analysis")
        it["analysis"] = (
            [str(e) for e in analysis if str(e).strip()] if isinstance(analysis, list) else []
        )
        fixed.append(it)
    out = dict(theory)
    out["special_situations"] = fixed
    return out


def session_recaps(history_list: list[dict], obtain_client_info: dict | None = None) -> list[dict]:
    """PublicMemory.session_recaps, mirrored from PsychAgent
    runner._build_public_memory. Only `summary` is read by the client
    template, but the other three keys are kept so the structure stays
    interchangeable with the eval side."""
    st = (obtain_client_info or {}).get("static_traits", {})
    return [
        {
            "session_index": i,
            "summary": h.get("session_summary_abstract", ""),
            "homework": h.get("homework", []),
            "static_traits": st if isinstance(st, dict) else {},
        }
        for i, h in enumerate(history_list or [], start=1)
        if isinstance(h, dict)
    ]


def render_patient_prompt(
    *,
    intake: dict,
    modality_profile: dict,
    session_index: int,
    recaps: list[dict],
    last_homework: list[str],
    last_counselor_message: str,
    modality: str = "",
    prompts_dir: str | None = None,
) -> str:
    """One rendered turn prompt. Argument names differ from the eval helper's
    (which takes a ClientCase) but the render kwargs below are exactly the
    ones `render_client_dialogue` passes."""
    # .strip() mirrors PromptManager.render_template, which strips every
    # rendered prompt. Without it the leading blank line that trim_blocks
    # leaves after the three `{% set %}` lines makes our bytes differ from
    # eval's by exactly one newline.
    return (
        _template(prompts_dir)
        .render(
            modality=modality,  # unused by the template; kept for kwarg parity
            session_index=session_index,
            intake_profile=intake,
            session_recaps=recaps,
            last_homework=last_homework,
            modality_profile_text=(
                json.dumps(modality_profile, ensure_ascii=False, indent=2)
                if modality_profile
                else "未知"
            ),
            last_counselor_message=last_counselor_message,
            client_state={},
            prior_transcript=[],
            output_language="中文",
        )
        .strip()
    )
