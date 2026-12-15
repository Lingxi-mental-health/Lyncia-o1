"""Relax agentic-rollout entrypoint (contract: docs/en/guide/agentic-rollout.md).

Relax launches this as an external process per episode with:
  RELAX_INPUT_JSON   — {"messages": [...], "metadata": {...}} (from --prompt-data)
  RELAX_BASE_URL     — OpenAI-compatible endpoint serving the CURRENT POLICY
  RELAX_SESSION_ID   — use as api_key; identifies the session (loss masking is
                       derived server-side: policy tokens=1, injected=0)
  RELAX_GROUP_ID     — GSPO group; we key harness-injection cache on it (§3.2)
  RELAX_OUTPUT_JSON  — we write {"reward": <float>, "metadata": {...}}

Launch (in the Relax run script):
  --use-agentic-rollout \
  --agent-cwd  /workspace/Lyncia-o1/training \
  --agent-command "python -m harness_rl.agent.relax_app"
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import sys
import math
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from harness_rl.agent.episode import diagnostic_metrics, run_episode
from harness_rl.data.persona_pool import get_persona


def _reported_output(out: dict) -> dict:
    """Keep quality diagnostics in local sinks, out of Relax/W&B aggregation."""
    if os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
        return out
    diagnostics = {"judge_failure_reward_gap_upper_bound"}
    return {
        **out,
        "metadata": {
            key: value
            for key, value in out["metadata"].items()
            if key not in diagnostics and not key.startswith(("skill_consistency_", "readability_"))
        },
    }


def _read_task() -> dict:
    """RELAX_INPUT_JSON is a PATH to a JSON file (see deepeyes example);
    tolerate inline JSON as a fallback for manual testing."""
    val = os.environ["RELAX_INPUT_JSON"]
    if os.path.isfile(val):
        with open(val, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(val)


def _maybe_save_transcript(res, group_id, mode) -> None:
    """Dump full dialogue for the first sample of each group (qualitative
    reward debugging; ~25% of episodes at group size 4)."""
    try:
        selection = os.environ.get("HARNESS_SAVE_TRANSCRIPTS", "sample")
        if selection in ("0", "off", "none"):
            return
        if selection == "sample":
            digest = hashlib.sha256(res.persona_id.encode("utf-8")).digest()
            if int.from_bytes(digest[:8], "big") % 4 != 0:
                return
        from harness_rl.agent.episode import save_episode

        tdir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "artifacts",
            "episodes",
            "transcripts",
        )
        os.makedirs(tdir, exist_ok=True)
        import uuid

        if os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
            tdir = os.environ.get("HARNESS_EPISODE_DIR", tdir)
            os.makedirs(tdir, exist_ok=True)
        from harness_rl.util.atomic_io import contained_path

        if not re.fullmatch(r"[A-Za-z0-9_-]+", mode):
            raise ValueError("invalid rollout mode path segment")
        identity = hashlib.sha256(f"{group_id}:{res.persona_id}".encode("utf-8")).hexdigest()[:16]
        path = contained_path(Path(tdir), f"{mode}_{identity}_{uuid.uuid4().hex}.json")
        save_episode(res, path, messages=getattr(res, "full_messages", None))
    except Exception as exc:
        logging.getLogger(__name__).warning("transcript unavailable: %s", type(exc).__name__)


def _assert_template_matches_emotion_set() -> None:
    from harness_rl.schema import closed_sets as cs

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    fp = os.path.join(root, "prompts", "counsel", "cbt", "system_ours.jinja2")
    try:
        with open(fp, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return  # template missing is a separate failure
    has_intensity = "<intensity>" in text
    wants_intensity = cs.EMOTION_SET_VERSION == "v2"
    if has_intensity != wants_intensity:
        raise RuntimeError(
            f"emotion-set/template mismatch: HARNESS_EMOTION_SET="
            f"{cs.EMOTION_SET_VERSION!r} but {fp} "
            f"{'has' if has_intensity else 'has no'} <intensity> tag. "
            f"Regenerate with HARNESS_EMOTION_SET="
            f"{cs.EMOTION_SET_VERSION} python bin/sync_ours_templates.py "
            f"--regenerate"
        )


@dataclass(frozen=True)
class EpisodeOutcome:
    """Completed score or explicitly invalid formal transport placeholder."""

    reward: float
    valid: bool
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        if not math.isfinite(self.reward):
            raise ValueError("episode reward must be finite")
        return {
            "reward": self.reward,
            "metadata": {**self.metadata, "episode_valid": int(self.valid)},
        }

    @classmethod
    def from_result(cls, result, metadata: dict[str, Any]) -> "EpisodeOutcome":
        if not math.isfinite(result.ret):
            raise ValueError("episode reward must be finite")
        metrics = {**metadata, **diagnostic_metrics(result)}
        if os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
            metrics["r16_valid"] = 1
            try:
                trace = dict(metrics.get("agentic_trace") or {})
                trace["harness_sessions"] = result.r16_timing.get("sessions", [result.r16_timing])
                json.dumps(trace, allow_nan=False)
                metrics["agentic_trace"] = trace
            except Exception as exc:
                metrics["diagnostic_timing_error"] = type(exc).__name__
        if os.environ.get("HARNESS_R19") == "1":
            if not result.r19_record:
                raise ValueError("R19 episode lacks group record")
            metrics.update(r19_pending=1, r19_record=result.r19_record, r16_valid=0)
            return cls(0.0, False, metrics)
        return cls(result.ret, True, metrics)


def _assert_patient_engine_matches_rows(meta: dict) -> None:
    """v2_tuned patients and selfplay_v2 rows only make sense together.

    The engine needs the library profile and course start state those rows resolve, and
    the default patient cannot render a library profile. C6+ rebuild session history
    across sessions, which the course start state would not follow."""
    from harness_rl.settings import read_setting

    v2_tuned = read_setting("HARNESS_PATIENT_ENGINE") == "v2_tuned"
    if v2_tuned != (meta.get("provenance") == "selfplay_v2"):
        raise ValueError("HARNESS_PATIENT_ENGINE=v2_tuned requires selfplay_v2 rows and vice versa")
    if v2_tuned and os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
        from harness_rl.reward.r16 import stage_number

        if stage_number() >= 6:
            raise ValueError("HARNESS_PATIENT_ENGINE=v2_tuned supports single-session C1-C5 only")


def _prepare_episode(meta: dict, mode: str) -> tuple:
    """Resolve row identity and native state before any policy request."""
    # v1 (session-slice) rows carry prompt_version + state_ref in metadata;
    # HARNESS_PROMPT_VERSION only acts as an override. v0 rows unchanged.
    prompt_version = meta.get("prompt_version") or os.environ.get("HARNESS_PROMPT_VERSION", "v0")
    termination = os.environ.get("HARNESS_TERMINATION", "0") == "1"
    # misconfig guard (audit L1): termination training needs the Closure gate,
    # so the rubric version must be one that ships it — v3 (r9/r10) or v4 (r11,
    # which appends CLOSURE_SCALE in rubrics.get_scales). Without it enders earn
    # 0 and cap earns −0.3 forever ("end anyhow, bonus never comes"). Fail
    # loudly at launch. Keep this list in sync with get_scales' Closure branches
    # — tests/test_rubrics_v4.py asserts v4 actually carries Closure.
    _CLOSURE_RUBRICS = ("v3", "v4")
    if (
        termination
        and os.environ.get("HARNESS_REWARD_MODE") in ("rank_rubric", "consistency_rubric")
        and os.environ.get("HARNESS_RUBRICS", "v1") not in _CLOSURE_RUBRICS
    ):
        raise RuntimeError(
            "HARNESS_TERMINATION=1 with rubric rewards requires HARNESS_RUBRICS in "
            f"{_CLOSURE_RUBRICS} (got {os.environ.get('HARNESS_RUBRICS', 'v1')!r})"
            " — the Closure gate would be permanently zero"
        )
    # misconfig guard (r14): the counselor template is a FILE
    # (prompts/counsel/<m>/system_ours.jinja2) with the emotion closed set baked
    # in by bin/sync_ours_templates.py, while the PARSER reads
    # HARNESS_EMOTION_SET. Mismatch the two and every turn fails the format gate
    # silently — a v0 parser meets a template telling the policy to emit
    # "焦虑;内疚" + <intensity>, or a v2 parser meets a template that never
    # mentions <intensity>. Fail at launch instead of burning a run.
    _assert_template_matches_emotion_set()
    _assert_patient_engine_matches_rows(meta)
    course_state = None
    if prompt_version == "v1":
        from harness_rl.data.course_states import load_annotated_case, load_state, persona_for_case

        if "task_request" in meta:
            from harness_rl import config
            from harness_rl.data.task_requests import load_requested_state

            course_state = load_requested_state(meta, config.REPO_ROOT / "artifacts")
        else:
            state_root = None
            if os.environ.get("HARNESS_R19") == "1":
                state_root = Path(os.environ["HARNESS_R19_STATE_ROOT"])
            course_state = load_state(meta["state_ref"], root=state_root)
        if meta.get("provenance", "annotation") == "annotation":
            # annotated PsychEval case: the PATIENT gets the ground-truth
            # client_info; the policy sees only the injected course state
            therapy, stem = course_state.case_id.split("_", 1)
            persona = persona_for_case(
                load_annotated_case(therapy, stem), therapy, course_state.case_id
            )
        elif meta["provenance"] == "selfplay_v2":
            # v2-tuned course slices: the patient profile comes from the persona library
            # and its start state from the course trace beside the state file.
            from harness_rl import config
            from harness_rl.env.patient_v2_tuned import persona_for_course
            from harness_rl.util.atomic_io import contained_path

            if course_state.provenance != "selfplay_v2":
                raise ValueError("selfplay_v2 row points at a state of another provenance")
            persona = persona_for_course(
                course_state,
                contained_path(config.REPO_ROOT / "artifacts", meta["state_ref"]),
                meta.get("split", "rft" if mode == "train" else "sample"),
            )
        else:  # selfplay slices over the profile pool
            persona = get_persona(
                meta["persona_id"],
                meta.get("split", "rft" if mode == "train" else "sample"),
                **({"therapy": meta["therapy"]} if meta.get("therapy") else {}),
            )
    else:
        persona = get_persona(
            meta["persona_id"],
            meta.get("split", "rft" if mode == "train" else "sample"),
            **({"therapy": meta["therapy"]} if meta.get("therapy") else {}),
        )

    # Configuration errors must fail before the generic episode-error fallback.
    if os.environ.get("HARNESS_REWARD_MODE") in ("consistency_rubric", "r16_v5"):
        if course_state is None:
            raise ValueError("consistency_rubric requires an original-skill course_state")
        from harness_rl.reward.skill_valid import SessionSkillValidator

        SessionSkillValidator(course_state.suggested_skills, course_state.modality)

    if os.environ.get("HARNESS_R18") == "1":
        from harness_rl.reward.r18 import turn_cap

        stage = os.environ["HARNESS_CURRICULUM"]
        from harness_rl.r19_curriculum import formal_turn_cap

        formal = os.environ.get("HARNESS_R19_FORMAL_TURNS") == "1"
        if formal and mode == "train" and stage in {"C4", "C5"}:
            # All siblings and refill waves use the same frozen optimizer-update index.
            update = meta["r19_difficulty"]["update"]
        else:
            if stage == "C4" and mode == "train":
                from harness_rl.r18_runtime import admitted_update

                meta["r18_completed_updates"] = admitted_update(os.environ["RELAX_SESSION_ID"])
            if stage == "C4" and "r18_completed_updates" not in meta:
                raise ValueError("R18 C4 requires admitted update metadata")
            update = meta.get("r18_completed_updates", 0)
        cap = formal_turn_cap(stage, update) if formal else turn_cap(stage, update)
        os.environ["HARNESS_MAX_TURNS"] = str(cap)
        if stage == "C6" or (stage == "C7" and os.environ.get("HARNESS_C7") == "1"):
            from harness_rl.r18_history import apply_frozen_history

            course_state = apply_frozen_history(course_state, meta)
        if os.environ.get("HARNESS_C7") == "1":
            from harness_rl.reward.c7 import load_context

            meta.update(load_context(course_state).metadata)
            meta["c7_group_id"] = os.environ.get("RELAX_GROUP_ID")

    return persona, course_state, termination


def _make_policy(mode: str) -> tuple:
    """Create a Relax policy client and preserve its exact history messages."""
    from openai import OpenAI
    import httpx

    policy_client = OpenAI(
        base_url=os.environ["RELAX_BASE_URL"],
        api_key=os.environ.get("RELAX_SESSION_ID", "EMPTY"),
        # prepare-gate semantics: Relax HOLDS the first chat call until the
        # group is admitted to a rollout step — the client must not time out
        # or retry (a retry would double-submit the IR)
        timeout=3600.0,
        http_client=httpx.Client(trust_env=False, timeout=3600.0),
        max_retries=0,
    )

    policy_touched = {"n": 0}

    # HARNESS_THINK_PREFILL=1 (r11, OFF by default): ask the serving template to
    # pre-fill "<think>\n" after the generation prompt, so prompt+completion is
    # a well-formed think block by construction instead of relying on the model
    # to emit the opening tag (r10: 0/7296 rollouts did). The completion itself
    # is unchanged, so `hist_msg` stays byte-exact and Relax token matching is
    # unaffected (invariant #5). Needs a real-GPU smoke test before enabling:
    # the flag only helps if the serving stack honors chat_template_kwargs.
    _prefill = os.environ.get("HARNESS_THINK_PREFILL", "0") == "1"
    _extra = {"chat_template_kwargs": {"think_prefill": True}} if _prefill else None
    from harness_rl.agent.r16_context import PolicyContext

    context = PolicyContext({"think_prefill": True} if _prefill else None)

    def policy(messages: list[dict]) -> str:
        if os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
            from harness_rl.agent.r16_context import check_context

            check_context(
                messages,
                int(os.environ.get("HARNESS_MAX_TOKENS", "512")),
                input_tokens=context.input_tokens(messages),
            )
        policy_touched["n"] += 1
        resp = policy_client.chat.completions.create(
            model=os.environ.get(
                "HARNESS_POLICY_MODEL", "model"
            ),  # "model": router ignores the name (deepeyes convention)
            messages=messages,
            temperature=1.0 if mode == "train" else 0.7,
            max_tokens=int(os.environ.get("HARNESS_MAX_TOKENS", "512")),
            **({"extra_body": _extra} if _extra else {}),
        )
        msg = resp.choices[0].message
        policy.last_generation = {
            "finish_reason": resp.choices[0].finish_reason,
            "completion_tokens": getattr(resp.usage, "completion_tokens", None),
            "max_tokens": int(os.environ.get("HARNESS_MAX_TOKENS", "512")),
        }
        # history gets the EXACT message object (protocol: mutations break
        # server-side response commit -> sample dropped at finalize)
        hist_msg = msg.model_dump(exclude_none=True, exclude={"function_call", "audio"})
        if os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
            context.record(messages, hist_msg, resp.usage)
        content = (msg.content or "").strip()
        # rollout engine (skip_special_tokens off for token alignment) leaves
        # the template's end token in the TEXT: "…再见。</end><|im_end|>".
        # Strip it from the PARSE VIEW only (hist_msg stays byte-exact), else
        # the strict `</end>` suffix check never fires and every proper
        # closing is misgraded as turn_cap (r9 C2 实测 55/60 轮如此).
        for _tok in ("<|im_end|>", "<|endoftext|>"):
            while content.endswith(_tok):
                content = content[: -len(_tok)].rstrip()
        reasoning = getattr(msg, "reasoning_content", None)
        # parse view: reassemble canonical <think> form from wherever the
        # template put the reasoning (separate field, or pre-filled tag)
        from harness_rl.schema.action import canonical_think

        parse_text = canonical_think(content, reasoning)
        return parse_text, hist_msg

    policy.context_tokens = context.input_tokens

    return policy, policy_touched, policy_client


def _write_outcome(outcome: EpisodeOutcome, group_id: str | None, mode: str) -> None:
    """Write mandatory protocol output, then best-effort local diagnostics."""
    from harness_rl.util.judge_trace import episode_id, event, enabled

    out = outcome.as_dict()
    if enabled():
        out["metadata"]["judge_trace_episode_id"] = episode_id()
        event("episode_result", reward=out["reward"], metadata=out["metadata"])
    out_path = os.environ.get("RELAX_OUTPUT_JSON")
    reported = _reported_output(out)
    if out_path:
        from harness_rl.util.atomic_io import atomic_write_json

        atomic_write_json(out_path, reported)
    else:
        print(json.dumps(reported, ensure_ascii=False))

    # Unique atomic shards avoid cross-process/NFS append interleaving.
    try:
        import uuid
        from harness_rl.util.atomic_io import atomic_write_json, contained_path

        if not re.fullmatch(r"[A-Za-z0-9_-]+", mode):
            raise ValueError("invalid rollout mode path segment")
        default_root = Path(__file__).resolve().parents[2] / "artifacts" / "episodes"
        sink_root = Path(os.environ.get("HARNESS_EPISODE_DIR", str(default_root)))
        path = contained_path(sink_root, f"metrics/{mode}/{uuid.uuid4().hex}.json")
        atomic_write_json(path, {"group": group_id, **out["metadata"], "reward": out["reward"]})
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "episode metrics sink unavailable: %s", type(exc).__name__
        )


def _is_discarded_session(e: Exception) -> bool:
    """Only a recognized Relax API response can silently discard an episode."""
    from openai import APIStatusError

    body = getattr(e, "body", None)
    error_message = body.get("message", "") if isinstance(body, dict) else ""
    return bool(
        isinstance(e, APIStatusError)
        and e.status_code in (400, 404, 410)
        and isinstance(error_message, str)
        and re.fullmatch(r"Unknown or discarded session(?:[ :]+[A-Za-z0-9_-]+)?[.]?", error_message)
    )


def _error_location(exc: Exception) -> dict[str, Any]:
    """Record the innermost Harness call site without arguments or exception text."""
    location: dict[str, Any] = {}
    frame = exc.__traceback__
    while frame is not None:
        module = frame.tb_frame.f_globals.get("__name__", "")
        if module == "__main__":
            # python -m harness_rl.agent.relax_app sets the module name to __main__.
            module = getattr(frame.tb_frame.f_globals.get("__spec__"), "name", "")
        if isinstance(module, str) and module.startswith("harness_rl."):
            location = {
                "module": module,
                "function": frame.tb_frame.f_code.co_name,
                "line": frame.tb_lineno,
            }
        frame = frame.tb_next
    return location


def _invalid_formal_outcome(e: Exception, meta: dict, group_id: str | None) -> EpisodeOutcome:
    """Formal transport zeros are invalid and excluded by the configured filter."""
    from harness_rl.util.judge_trace import episode_id

    msg = type(e).__name__
    outcome = EpisodeOutcome(0.0, False, {**meta, "episode_error": msg})
    out = outcome.as_dict()
    # Placeholder is transport-only: the configured group filter rejects ALL siblings.
    out["metadata"].update(r16_valid=0, r16_infra_error=1)
    if os.environ.get("HARNESS_R19") == "1":
        out["metadata"]["patient_observation"] = getattr(
            e,
            "r19_patient_observation",
            {"J": None, "J_missing": "episode_observation_unavailable"},
        )
    from harness_rl.agent.r16_context import ContextBudgetError

    out["metadata"]["r16_context_overflow"] = int(isinstance(e, ContextBudgetError))
    import uuid
    from pathlib import Path

    error_dir = Path(os.environ.get("HARNESS_EPISODE_DIR", "artifacts/episodes")) / "errors"
    try:
        from harness_rl.util.atomic_io import atomic_write_json

        atomic_write_json(
            error_dir / (uuid.uuid4().hex + ".json"),
            {
                "error_type": msg,
                "group": group_id,
                "judge_trace_episode_id": episode_id(),
                "location": _error_location(e),
            },
        )
    except Exception as exc:
        logging.getLogger(__name__).warning("error diagnostic unavailable: %s", type(exc).__name__)
    return EpisodeOutcome(0.0, False, out["metadata"])


def _set_validation_protocol(metadata: dict[str, Any], mode: str) -> None:
    if os.environ.get("HARNESS_R19") != "1" or "r19_eval" not in metadata:
        return
    from harness_rl.reward.r19_group import FIXED_EVAL

    if mode != "eval" or metadata["r19_eval"] != FIXED_EVAL:
        raise ValueError("unexpected fixed validation protocol")
    # Agent commands run in per-episode processes. All ordinary checkpoints
    # use C1 prompts and turn limits; the C6 cohort requires frozen history.
    if metadata.get("r19_c5_recovery"):
        from harness_rl.r19_train import C6_PILOT_OUTPUT

        root = Path(C6_PILOT_OUTPUT)
        if os.environ.get("HARNESS_EPISODE_DIR") != str(root / "C6/episodes"):
            raise ValueError("unexpected C5 recovery output")
        os.environ.update(
            HARNESS_CURRICULUM="C5",
            HARNESS_EPISODE_DIR=str(root / "C5-revalidation/episodes"),
            HARNESS_R19_LEDGER=str(root / "C5-revalidation/restricted-judge"),
        )
    if os.environ["HARNESS_CURRICULUM"] != "C6":
        os.environ.update(HARNESS_CURRICULUM="C1", HARNESS_READABILITY_WEIGHT="0")


def main() -> int:
    from harness_rl.settings import read_settings

    settings = read_settings()
    settings.validate_episode()
    from harness_rl.env.factory import resolve_factory

    resolve_factory()  # source/config identity must fail before any policy requests
    from harness_rl.reward.readability import weight_from_env

    weight_from_env()  # reject invalid configuration before reward fallback
    task = _read_task()
    meta = task.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("task metadata must be an object")
    meta = dict(meta)
    from harness_rl.util.judge_trace import episode_id, event, enabled, new_episode

    new_episode()
    if enabled():
        meta = {**meta, "judge_trace_episode_id": episode_id()}
    group_id = os.environ.get("RELAX_GROUP_ID")
    mode = os.environ.get("RELAX_ROLLOUT_MODE", "train")

    if mode == "train" and "r19_attempt" in meta and os.environ.get("HARNESS_R19") == "1":
        from uuid import UUID

        attempt = UUID(meta["r19_attempt"]).hex
        update = int(meta["r19_difficulty"]["update"])
        os.environ["HARNESS_R19_WAVE_GATE"] = str(
            Path(os.environ["HARNESS_R19_JOURNAL"]) / f"updates/{update}/wave-gates/{attempt}"
        )
    _set_validation_protocol(meta, mode)

    if "r19_input_files" in meta:
        from harness_rl.r19_recovery import verify_inputs

        verify_inputs(meta["r19_input_files"])
    persona, course_state, termination = _prepare_episode(meta, mode)
    # R18 admission can derive the effective turn cap from this row/update.
    # Snapshot after preparation so provenance and tracing match the runner.
    meta["harness_settings"] = read_settings().snapshot()
    if enabled():
        event("episode_start", metadata=meta)
    policy, policy_touched, policy_client = _make_policy(mode)

    try:
        runner = run_episode
        if os.environ.get("HARNESS_REWARD_MODE") == "r16_v5":
            from harness_rl.reward.r16 import stage_number

            if stage_number() >= 6 and os.environ.get("HARNESS_R18") != "1":
                from harness_rl.agent.r16_course import run_course

                runner = run_course
        res = runner(
            policy,
            persona,
            max_turns=int(os.environ.get("HARNESS_MAX_TURNS", "8")),
            group_id=group_id,
            **(
                {"r19_update": meta["r19_difficulty"]["update"]}
                if mode == "train" and os.environ.get("HARNESS_R19_DR_TULU") == "after-100"
                else {}
            ),
            reward_mode=os.environ.get("HARNESS_REWARD_MODE", "legacy"),
            judge_workers=int(os.environ.get("HARNESS_JUDGE_WORKERS", "8")),
            termination=termination,
            course_state=course_state,
            **(
                {"fixed_protocol": True, "fixed_eval_update": meta.get("r19_eval_update")}
                if "r19_eval" in meta and os.environ.get("HARNESS_R19") == "1"
                else {}
            ),
            **(
                {
                    "patient_context": {
                        **(
                            {
                                "difficulty_override": meta["r19_difficulty"]["difficulty"],
                                "audit_scope": [
                                    mode,
                                    meta.get("eval_dataset"),
                                    meta["r19_difficulty"],
                                ],
                            }
                            if "r19_difficulty" in meta
                            else {}
                        ),
                        "state_ref": meta["state_ref"],
                        "state_root": os.environ.get("HARNESS_R19_STATE_ROOT")
                        or str(Path(__file__).resolve().parents[2] / "artifacts"),
                    }
                }
                if os.environ.get("HARNESS_PATIENT_FACTORY") and "state_ref" in meta
                else {}
            ),
        )
        outcome = EpisodeOutcome.from_result(res, meta)
        try:
            _maybe_save_transcript(res, group_id, mode)
        except Exception as exc:
            logging.getLogger(__name__).warning("transcript unavailable: %s", type(exc).__name__)
    except Exception as e:
        discarded = _is_discarded_session(e)
        if discarded:
            # rollout quota filled — Relax dropped this session; expected,
            # exit quietly and keep it out of the metrics sink
            return 0
        # Legacy launchers have no verified group filter: fail the process so
        # an infrastructure outage cannot become a valid policy reward.
        if os.environ.get("HARNESS_REWARD_MODE") != "r16_v5":
            raise
        outcome = _invalid_formal_outcome(e, meta, group_id)
        if policy_touched["n"] == 0:
            # Relax panics ("completed before producing a chat IR") if a
            # session exits with zero policy calls — e.g. patient-env reset
            # failed before the counselor's first turn. Touch the endpoint
            # once so the session has an IR, then finish normally.
            try:
                policy(
                    [
                        {"role": "system", "content": "占位"},
                        {"role": "user", "content": "(会话初始化失败,输出一个字。)"},
                    ]
                )
            except Exception:
                pass
    finally:
        policy_client.close()

    _write_outcome(outcome, group_id, mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
