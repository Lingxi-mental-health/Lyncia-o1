#!/usr/bin/env python3
"""Quick5x10 rollout using the unchanged RL episode loop.

Only course orchestration lives here.  One session is always executed by
``harness_rl.agent.episode.run_episode``; provider-specific behavior is
isolated in ``harness_rl.eval.policy_adapters``.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import dataclasses
import json
import os
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# These must be fixed before importing config/patient_env (their knobs are
# intentionally resolved once at module import in training too).
os.environ.setdefault("HARNESS_EMOTION_SET", "v2")
os.environ.setdefault("HARNESS_PATIENT_PROMPT", "psychagent")
os.environ.setdefault("HARNESS_PATIENT_BACKEND", "qianfan")
os.environ.setdefault("HARNESS_USE_LOCAL_PATIENT", "0")

from harness_rl import config  # noqa: E402
from harness_rl.agent.episode import run_episode  # noqa: E402
from harness_rl.data.persona_pool import Persona  # noqa: E402
from harness_rl.eval.policy_adapters import RecordingPolicy  # noqa: E402
from harness_rl.orchestra import roles  # noqa: E402
from harness_rl.orchestra.schemas import (  # noqa: E402
    CourseState, DEFAULT_SESSION_FOCUS, INITIAL_STAGE, STAGE_TO_MACRO,
)

CASES = {
    "bt": (1, 8, 36, 41, 42),
    "cbt": (412, 426, 447, 455, 466),
    "het": (831, 836, 849, 851, 856),
    "pdt": (1237, 1238, 1242, 1249, 1253),
    "pmt": (1648, 1653, 1655, 1660, 1661),
}
DEFAULT_PERSONA_ROOT = Path("/workspace/datasets/psycheval")
DEFAULT_OUTPUT = Path(
    "/workspace/Counsel-o1/"
    "counselor_agent_harness_rl/artifacts/emotion_eval/quick5x10")
_STAGE_INDEX = {"conceptualization": 1, "intervention": 2,
                "consolidation": 3}
_THREAD_LOCAL = threading.local()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _load_secrets_env(path: Path | None) -> None:
    """Load only the two explicitly required keys; never source shell text."""
    if path is None:
        return
    allowed = {"BAIDU_API_KEY", "DEEPINFRA_KEY", "OPENAI_API_KEY"}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in allowed and not os.environ.get(key):
            os.environ[key] = value.strip().strip('"').strip("'")


def _profile_file(root: Path, modality: str, case: int) -> Path:
    bases = (root / modality / "sample", root / modality)
    for base in bases:
        direct = base / f"{case}.json"
        if direct.is_file():
            return direct
    for base in bases:
        for path in sorted(base.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            identifiers = {path.stem, str(data.get("user_id", "")),
                           str(data.get("case_id", "")), str(data.get("id", ""))}
            if str(case) in identifiers:
                return path
    raise FileNotFoundError(f"profile not found: {modality}/{case} under {root}")


def load_persona(root: Path, modality: str, case: int) -> Persona:
    path = _profile_file(root, modality, case)
    data = json.loads(path.read_text(encoding="utf-8"))
    basic = data.get("basic_info") or data.get("client_info") or {}
    return Persona(
        persona_id=str(case), therapy=modality, split="sample",
        main_problem=str(basic.get("main_problem", "")),
        topic=str(basic.get("topic", "")),
        core_demands=str(basic.get("core_demands", "")),
        growth_experiences=str(basic.get("growth_experiences", "")),
        raw=data, client_info=basic,
    )


class _SkillRetriever:
    """Thin owner of PsychAgent's existing session-static retrieval component."""

    def __init__(self, args):
        root = args.psychagent_root.resolve()
        sys.path.insert(0, str(root))
        from src.sample.main import load_baseline_config, load_runtime_config
        from src.sample.runner import PsychAgentRunner
        import src.sample.backends.openai_api as psych_openai
        _disable_qianfan_thinking(psych_openai)
        baseline = load_baseline_config(str(args.skill_baseline))
        runtime = load_runtime_config(str(args.skill_runtime))
        runtime = dataclasses.replace(
            runtime, psychagent_skill_base_dir=str(
                REPO / "artifacts" / "skills" / "sect"))
        self.runner = PsychAgentRunner(
            baseline_config=baseline, runtime_config=runtime,
            prompt_root=root / "prompts")
        self.loop = asyncio.new_event_loop()
        self.loop.run_until_complete(self.runner._skill_manager.load_library())

    def retrieve(self, modality: str, stage: str, focus: list[str],
                 case: int, session: int) -> list[dict]:
        goals = {"stage_title": "stage", "objective": focus}
        stage_idx = _STAGE_INDEX.get(STAGE_TO_MACRO.get(stage, ""), 1)
        candidates = self.loop.run_until_complete(
            self.runner._build_candidate_skills(
                modality, goals, stage_idx, str(case)))
        transcript = [
            {"role": "system", "content": ""},
            {"role": "user", "content": f"这是第{session}次会话"},
        ]
        selected, _ = self.loop.run_until_complete(
            self.runner._retrieve_skill(
                modality=modality, transcript=transcript,
                session_goals=goals, stage=stage,
                candidate_skills=candidates, case_id=str(case)))
        return selected


def _disable_qianfan_thinking(backend_module) -> None:
    """Auxiliary JSON/retrieval calls need final content, not hidden reasoning."""
    cls = backend_module.OpenAIStyleBackend
    if getattr(cls, "_emotion_eval_qianfan_patch", False):
        return
    original = cls._async_post_chat

    async def post(self, *, model, messages, temperature, max_tokens,
                   timeout_sec):
        host = (urlparse(self._settings.base_url or "").hostname or "").lower()
        if host != "qianfan.baidubce.com" and not host.endswith(
                ".qianfan.baidubce.com"):
            return await original(
                self, model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, timeout_sec=timeout_sec)
        return await self.client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
            max_tokens=max_tokens, timeout=timeout_sec,
            extra_body={"thinking": {"type": "disabled"}})

    cls._async_post_chat = post
    cls._emotion_eval_qianfan_patch = True


def _skills(args, modality: str, stage: str, focus: list[str],
            case: int, session: int) -> list[dict]:
    retriever = getattr(_THREAD_LOCAL, "skill_retriever", None)
    if retriever is None:
        retriever = _THREAD_LOCAL.skill_retriever = _SkillRetriever(args)
    skills = retriever.retrieve(modality, stage, focus, case, session)
    if not skills:
        raise RuntimeError(f"empty skill retrieval: {modality}/{case}/s{session}")
    return skills


def _client(args):
    if args.model_kind == "c1":
        import httpx
        from openai import OpenAI
        return OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout,
                      http_client=httpx.Client(trust_env=False, timeout=args.timeout))
    return config.qianfan_client(timeout=args.timeout)


def _extra_body(kind: str) -> dict | None:
    if kind == "c1":
        # Match the Thinking-model protocol used by the training rollout
        # endpoint.  SGLang then returns the action tags through
        # reasoning_content when launched with the qwen3-thinking parser.
        return {"chat_template_kwargs": {"enable_thinking": True}}
    if kind == "deepseek":
        return {"thinking": {"type": "disabled"}}
    if kind == "qwen35_27b":
        return {"thinking": {"type": "low"}}
    if kind == "glm53_flash":
        # Qianfan rejects disabled thinking for GLM-5.3-Flash.  Keep its
        # mandatory reasoning at the lowest supported effort so the shared
        # completion budget still leaves room for the scored action.
        return {"thinking": {"type": "low"}}
    return None


def _summary_chat(messages: list[dict]) -> str:
    return config.qianfan_chat(
        messages, model="deepseek-v4-flash", temperature=0.0,
        max_tokens=4096, disable_thinking=True, max_retries=16, backoff=False)


def _session_payload(args, modality: str, case: int, session: int,
                     state: CourseState, result, responses,
                     next_state: CourseState) -> dict:
    transcript = [
        {"role": "system", "content": result.full_messages[0]["content"]},
        {"role": "user", "content": f"这是第{session}次会话"},
    ]
    for turn, response in zip(result.turns, responses):
        record = response.provider
        transcript.append({
            "role": "assistant", "content": response.scoring_view,
            "provider_response": record.message,
            "provider_usage": record.usage,
            "execution_view": turn.counselor_raw,
        })
        if turn.patient_utterance:
            transcript.append({"role": "user", "content": turn.patient_utterance})
    return {
        "model": args.model_name, "model_kind": args.model_kind,
        "therapy": modality, "case": case, "session": session,
        "protocol": "rl_run_episode_policy_response_v1",
        "state": state.to_dict(), "next_state": next_state.to_dict(),
        "transcript": transcript, "metrics": result.metrics(),
        "ended_by": result.ended_by,
    }


def _initial_state(args, modality: str, case: int) -> CourseState:
    return CourseState(
        case_id=str(case), modality=modality, session_index=1,
        stage=INITIAL_STAGE, session_focus=list(DEFAULT_SESSION_FOCUS),
        suggested_skills=_skills(
            args, modality, INITIAL_STAGE, list(DEFAULT_SESSION_FOCUS), case, 1),
        provenance="emotion_eval_rollout")


def _next_state(args, state: CourseState, result) -> CourseState:
    turns = [(t.counselor_raw, t.patient_utterance) for t in result.turns]
    summary = roles.summarize_session(
        turns, modality=state.modality, stage=state.stage,
        client_info=state.obtain_client_info, session_focus=state.session_focus,
        history_list=state.history_list, chat=_summary_chat)
    profile = roles.update_profile(
        turns, modality=state.modality, client_info=state.obtain_client_info,
        chat=_summary_chat)
    plan = summary.get("next_session_plan") or {}
    stage = str(plan.get("next_session_stage") or state.stage)
    return CourseState(
        case_id=state.case_id, modality=state.modality,
        session_index=state.session_index + 1, stage=stage,
        session_focus=list(plan.get("next_session_focus") or state.session_focus),
        history_list=state.history_list + [summary], obtain_client_info=profile,
        homework_assigned=list(summary.get("homework") or []),
        suggested_skills=_skills(
            args, state.modality, stage,
            list(plan.get("next_session_focus") or state.session_focus),
            int(state.case_id), state.session_index + 1),
        provenance="emotion_eval_rollout").validate()


def run_case(args, modality: str, case: int) -> dict:
    persona = load_persona(args.persona_root, modality, case)
    case_dir = args.output / args.model_name / modality / str(case)
    state = _initial_state(args, modality, case)
    client = _client(args)
    completed = 0
    for session in range(1, args.max_sessions + 1):
        path = case_dir / f"session_{session}.json"
        if args.resume and path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            state = CourseState.from_dict(saved["next_state"])
            completed += 1
            continue
        policy = RecordingPolicy(
            client, model=args.model, model_kind=args.model_kind,
            temperature=args.temperature, max_tokens=args.max_tokens,
            extra_body=_extra_body(args.model_kind),
            history_mode=args.history_mode)
        result = run_episode(
            policy, persona, max_turns=args.max_turns, session_index=session,
            patient_client=config.patient_client(), reward_mode="legacy",
            termination=True, course_state=state,
            extract_deferred_state=False)
        if len(policy.responses) != len(result.turns):
            raise RuntimeError("provider record/turn count mismatch")
        nxt = _next_state(args, state, result)
        _atomic_json(path, _session_payload(
            args, modality, case, session, state, result, policy.responses, nxt))
        state = nxt
        completed += 1
    return {"therapy": modality, "case": case, "sessions": completed}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True,
                    choices=("c1", "deepseek", "qwen35_27b", "glm53_flash"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--base-url", default="https://qianfan.baidubce.com/v2")
    ap.add_argument("--persona-root", type=Path, default=DEFAULT_PERSONA_ROOT)
    ap.add_argument("--psychagent-root", type=Path, required=True)
    ap.add_argument("--skill-baseline", type=Path, required=True)
    ap.add_argument("--skill-runtime", type=Path, required=True)
    ap.add_argument("--secrets-env", type=Path,
                    help="dotenv read as data; only BAIDU_API_KEY, "
                         "DEEPINFRA_KEY and OPENAI_API_KEY are loaded")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--max-sessions", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--history-mode", choices=("messages", "system_spoken"),
                    default="messages")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--limit-cases", type=int)
    ap.add_argument(
        "--cases",
        help="comma-separated therapy:case pairs, e.g. bt:1,cbt:412; "
             "defaults to the full quick5x10 set",
    )
    ap.add_argument(
        "--manifest-name", default="manifest.json",
        help="manifest filename under the model output directory",
    )
    ap.add_argument("--resume", action="store_true")
    return ap


def main() -> int:
    args = _parser().parse_args()
    _load_secrets_env(args.secrets_env)
    selected = [(m, c) for m, cases in CASES.items() for c in cases]
    if args.cases:
        requested = []
        for item in args.cases.split(","):
            try:
                modality, raw_case = item.strip().split(":", 1)
                pair = (modality, int(raw_case))
            except ValueError as exc:
                raise SystemExit(f"invalid --cases item: {item!r}") from exc
            if pair not in selected:
                raise SystemExit(f"case is outside quick5x10 set: {item!r}")
            if pair not in requested:
                requested.append(pair)
        selected = requested
    if args.limit_cases is not None:
        selected = selected[:args.limit_cases]
    manifest = {
        "model": args.model, "model_name": args.model_name,
        "model_kind": args.model_kind, "cases": selected,
        "max_sessions": args.max_sessions, "max_turns": args.max_turns,
        "temperature": args.temperature, "history_mode": args.history_mode,
    }
    _atomic_json(args.output / args.model_name / args.manifest_name, manifest)
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(args.concurrency, 1)) as pool:
        futures = {pool.submit(run_case, args, m, c): (m, c) for m, c in selected}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
