"""Build per-(case, session_index) course-state files for session-slice RL.

Mode `annotations` (default): project the REAL PsychEval annotations
(../PsychEval/data/{bt,cbt,het,pdt,pmt}/*.json) into eval-shaped CourseState
files — zero LLM/embedding calls:

  artifacts/course_states/annotations/<therapy>_<stem>/s<k>.json   (injection)
  artifacts/course_states/annotations/<therapy>_<stem>/truth.json  (reward ONLY)

  k=1   : empty profile + DEFAULT_SESSION_FOCUS (eval parity — the v0 leak of
          persona.main_problem into goals is gone by construction)
  k>1   : history_list  <- sessions[0..k-2].session_summary projected to the
                          eval SessionSummary shape (+ session_stage stamped,
                          annotation next_session_plan converted)
          profile       <- sessions[k-2].session_summary.client_info_merge
                          (scrubbed: user_id / language_features)
          stage,focus   <- sessions[k-1].session_goals (annotation truth)
          homework      <- sessions[k-2].session_summary.homework
  skills: sessions[k-1].suggest_skills micro_skills, all original candidates
          (annotated cases ship when_to_use/trigger — no embedding needed).

Split discipline: annotated cases whose (therapy, stem) collides with the
PsychAgent eval `sample` profile split are EXCLUDED by default (bt has 5 true
persona collisions); collisions with the `rft` split are fine (rft is the
training-side pool by design).

Mode `selfplay` (Phase 8, 980-profile pool / k beyond annotations): roll
sessions 1..max_k-1 with a SERVED checkpoint as counselor (the same loop as
eval, built from harness parts — patient env + orchestra summary/profile
roles + session-static shortlist skills), writing s1..s{max_k}.json states:

  python bin/build_course_states.py --mode selfplay \
      --ckpt-url http://<sglang>/v1 --max-k 8 --limit-cases 200 \
      [--therapies cbt,bt] [--split rft]

Split discipline: selfplay only over the `rft` pool. Refresh per training
round (or every ~50 steps) with the latest checkpoint so injected histories
track policy competence. Transcripts are kept beside the states for audit and
are NEVER injected.

Usage (annotations):
  python bin/build_course_states.py [--therapies cbt,bt] [--limit-cases N]
      [--skills-per-session 0] [--keep-eval-sample-collisions]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl import config
from harness_rl.orchestra.schemas import (CourseState, DEFAULT_SESSION_FOCUS,
                                          INITIAL_STAGE, scrub_profile)

THERAPIES = ("bt", "cbt", "het", "pdt", "pmt")
from harness_rl.data.external_reference import psychagent_root

_reference = psychagent_root(required=False)
EVAL_PROFILES = _reference / "assets/profiles" if _reference is not None else None


def _project_summary(sess: dict) -> dict:
    """sessions[i] annotation -> eval-shaped history_list entry."""
    ss = sess.get("session_summary", {})
    nsp = ss.get("next_session_plan", {}) or {}
    focus = (nsp.get("session_focus") or {})
    ga_raw = ss.get("goal_assessment")
    if isinstance(ga_raw, list):  # variant format: one entry per objective
        items = [g for g in ga_raw if isinstance(g, dict)]
        ga = {
            "objective_recap": "\n".join(
                str(g.get("objective_recap", "")) for g in items),
            "completion_status": ";".join(
                str(g.get("completion_status", "")) for g in items),
            "evidence_and_analysis": "\n".join(
                str(g.get("evidence_and_analysis", "")) for g in items),
        }
    else:
        ga = dict(ga_raw or {})
    for key in ("objective_recap", "completion_status", "evidence_and_analysis"):
        ga.setdefault(key, "")
    out = {
        "session_summary_abstract": ss.get("session_summary_abstract", ""),
        "session_stage": (sess.get("session_goals", {}) or {}).get(
            "overall_stage", ""),
        "homework": list(ss.get("homework") or []),
        "goal_assessment": ga,
        "client_state_analysis": ss.get("client_state_analysis"),
        "next_session_plan": {
            "next_session_stage": str(nsp.get("overall_stage", "")),
            "next_session_focus": list(focus.get("objective") or []),
        },
    }
    if out["client_state_analysis"] is None:
        out.pop("client_state_analysis")
    return out


def _suggested_skills(sess: dict, n: int, therapy: str) -> list[dict]:
    from harness_rl.data.atomic_skills import session_candidates
    if n:
        raise ValueError("Atomic protocol requires all original candidates; use --skills-per-session 0")
    return session_candidates(sess, therapy)


def build_case(case: dict, therapy: str, case_id: str,
               skills_n: int) -> tuple[list[CourseState], dict]:
    sessions = case.get("sessions") or []
    states: list[CourseState] = []
    for k in range(1, len(sessions) + 1):
        goals = sessions[k - 1].get("session_goals", {}) or {}
        focus = (goals.get("session_focus") or {})
        if k == 1:
            st = CourseState(
                case_id=case_id, modality=therapy, session_index=1,
                stage=INITIAL_STAGE,
                session_focus=list(DEFAULT_SESSION_FOCUS),
                suggested_skills=_suggested_skills(sessions[0], skills_n, therapy),
            )
        else:
            prev = sessions[k - 2].get("session_summary", {}) or {}
            st = CourseState(
                case_id=case_id, modality=therapy, session_index=k,
                stage=str(goals.get("overall_stage", "")),
                session_focus=list(focus.get("objective") or []),
                history_list=[_project_summary(s) for s in sessions[:k - 1]],
                obtain_client_info=scrub_profile(
                    prev.get("client_info_merge") or {}),
                homework_assigned=list(prev.get("homework") or []),
                suggested_skills=_suggested_skills(sessions[k - 1], skills_n, therapy),
            )
        states.append(st.validate())
    truth = {
        "global_plan": case.get("global_plan"),
        "stage_by_session": {
            str(i + 1): (s.get("session_goals", {}) or {}).get("overall_stage", "")
            for i, s in enumerate(sessions)
        },
        "suggest_skills_by_session": {
            str(i + 1): s.get("suggest_skills")
            for i, s in enumerate(sessions)
        },
    }
    return states, truth


def _eval_sample_stems(therapy: str) -> set[str]:
    if EVAL_PROFILES is None:
        raise FileNotFoundError("Set HARNESS_PSYCHAGENT_ROOT before checking held-out eval profiles")
    d = EVAL_PROFILES / therapy / "sample"
    stems = {p.stem for p in d.glob("*.json")}
    if not stems:
        raise FileNotFoundError(f"Held-out eval split is missing or empty: {d}")
    return stems


# ---------------------------------------------------------------------------
# selfplay mode
# ---------------------------------------------------------------------------

_MACRO_TO_STAGE_IDX = {"conceptualization": 1, "intervention": 2,
                       "consolidation": 3}


def _shortlist_skills(modality: str, stage: str, n: int) -> list[dict]:
    from harness_rl.orchestra.schemas import STAGE_TO_MACRO
    idx = _MACRO_TO_STAGE_IDX.get(STAGE_TO_MACRO.get(stage, ""), 1)
    fp = (config.REPO_ROOT / "artifacts" / "skill_shortlists" / modality
          / f"stage{idx}.json")
    if not fp.is_file():
        return []
    rows = json.loads(fp.read_text(encoding="utf-8"))
    return [{k: r.get(k, "") for k in ("skill_name", "skill_description",
                                       "when_to_use", "trigger")}
            for r in rows[:n]]


def _make_policy(ckpt_url: str, model: str, max_tokens: int):
    """Counselor policy against a served checkpoint; parse-view reconstruction
    mirrors relax_app.py (reasoning_content vs inline <think>)."""
    import httpx
    from openai import OpenAI
    client = OpenAI(base_url=ckpt_url, api_key="EMPTY", timeout=300.0,
                    http_client=httpx.Client(trust_env=False, timeout=300.0))

    def policy(messages: list[dict]) -> str:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0.7,
            max_tokens=max_tokens)
        msg = resp.choices[0].message
        content = (msg.content or "").strip()
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning:
            return f"<think>{reasoning}</think>\n{content}"
        if "</think>" in content and not content.startswith("<think>"):
            return "<think>" + content
        return content
    return policy


def run_selfplay(args) -> int:
    from harness_rl.agent.episode import run_episode
    from harness_rl.data.persona_pool import load_pool
    from harness_rl.orchestra import roles
    from harness_rl.orchestra.schemas import (CourseState,
                                              DEFAULT_SESSION_FOCUS,
                                              INITIAL_STAGE)

    policy = _make_policy(args.ckpt_url, args.ckpt_model, args.max_tokens)
    pool = [p for p in load_pool(args.split)
            if p.therapy in args.therapies.split(",")]
    if args.limit_cases:
        pool = pool[:args.limit_cases]

    n_cases = n_states = 0
    for persona in pool:
        case_id = f"pool_{persona.therapy}_{persona.persona_id}"
        out_dir = args.out / "selfplay" / case_id
        if (out_dir / f"s{args.max_k}.json").is_file():
            continue    # resumable per case
        out_dir.mkdir(parents=True, exist_ok=True)
        state = CourseState(
            case_id=case_id, modality=persona.therapy, session_index=1,
            stage=INITIAL_STAGE, session_focus=list(DEFAULT_SESSION_FOCUS),
            suggested_skills=_shortlist_skills(persona.therapy, INITIAL_STAGE,
                                               args.skills_per_session),
            provenance="selfplay")
        try:
            for k in range(1, args.max_k + 1):
                (out_dir / f"s{k}.json").write_text(
                    json.dumps(state.to_dict(), ensure_ascii=False,
                               sort_keys=True, indent=1), encoding="utf-8")
                n_states += 1
                if k == args.max_k:
                    break
                # roll session k with the served counselor (same loop as eval)
                res = run_episode(policy, persona,
                                  max_turns=args.session_turns,
                                  reward_mode="legacy", termination=True,
                                  course_state=state)
                turns = [(t.counselor_raw, t.patient_utterance)
                         for t in res.turns]
                (out_dir / f"transcript_s{k}.json").write_text(
                    json.dumps({"ended_by": res.ended_by, "turns": turns},
                               ensure_ascii=False, indent=1),
                    encoding="utf-8")   # audit only, never injected
                summary = roles.summarize_session(
                    turns, modality=persona.therapy, stage=state.stage,
                    client_info=state.obtain_client_info,
                    session_focus=state.session_focus,
                    history_list=state.history_list)
                profile = roles.update_profile(
                    turns, modality=persona.therapy,
                    client_info=state.obtain_client_info)
                nsp = summary.get("next_session_plan", {})
                next_stage = str(nsp.get("next_session_stage") or state.stage)
                state = CourseState(
                    case_id=case_id, modality=persona.therapy,
                    session_index=k + 1, stage=next_stage,
                    session_focus=list(nsp.get("next_session_focus") or []),
                    history_list=state.history_list + [summary],
                    obtain_client_info=profile,
                    homework_assigned=list(summary.get("homework") or []),
                    suggested_skills=_shortlist_skills(
                        persona.therapy, next_stage, args.skills_per_session),
                    provenance="selfplay").validate()
            n_cases += 1
            print(f"[selfplay] {case_id}: s1..s{args.max_k} done", flush=True)
        except Exception as e:  # noqa: BLE001 — skip broken cases, keep going
            print(f"[selfplay] SKIP {case_id}: {type(e).__name__}: {e}",
                  flush=True)
    print(f"selfplay cases={n_cases} states={n_states}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("annotations", "selfplay"),
                    default="annotations")
    ap.add_argument("--data-dir", type=Path, default=config.PSYCHEVAL_DATA_DIR)
    ap.add_argument("--out", type=Path,
                    default=config.REPO_ROOT / "artifacts" / "course_states")
    ap.add_argument("--therapies", default=",".join(THERAPIES))
    ap.add_argument("--limit-cases", type=int, default=0)
    ap.add_argument("--skills-per-session", type=int, default=0)
    ap.add_argument("--keep-eval-sample-collisions", action="store_true",
                    help="do NOT exclude cases colliding with the PsychAgent "
                         "eval `sample` profile split (contamination risk)")
    # selfplay-only knobs
    ap.add_argument("--ckpt-url", default="",
                    help="OpenAI-compatible endpoint serving the counselor ckpt")
    ap.add_argument("--ckpt-model", default="model")
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--split", default="rft",
                    help="persona pool split (selfplay MUST stay on rft)")
    ap.add_argument("--session-turns", type=int, default=24,
                    help="per-session turn cap during selfplay rollouts")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    if args.mode == "selfplay":
        if not args.ckpt_url:
            raise SystemExit("selfplay needs --ckpt-url")
        if args.split != "rft":
            raise SystemExit("split discipline: selfplay only on the rft pool")
        return run_selfplay(args)

    eval_stems = ({therapy: _eval_sample_stems(therapy)
                   for therapy in args.therapies.split(",")}
                  if not args.keep_eval_sample_collisions else {})
    n_states = n_cases = n_excluded = 0
    for therapy in args.therapies.split(","):
        src = args.data_dir / therapy
        if not src.is_dir():
            print(f"skip {therapy}: {src} not found")
            continue
        excluded = set() if args.keep_eval_sample_collisions \
            else eval_stems[therapy]
        files = sorted(src.glob("*.json"),
                       key=lambda p: (len(p.stem), p.stem))
        if args.limit_cases:
            files = files[:args.limit_cases]
        for fp in files:
            if fp.stem in excluded:
                n_excluded += 1
                continue
            case = json.loads(fp.read_text(encoding="utf-8"))
            case_id = f"{therapy}_{fp.stem}"
            try:
                states, truth = build_case(case, therapy, case_id,
                                           args.skills_per_session)
            except Exception as e:  # noqa: BLE001 — skip malformed cases, keep going
                print(f"SKIP {case_id}: {type(e).__name__}: {e}")
                continue
            out_dir = args.out / "annotations" / case_id
            out_dir.mkdir(parents=True, exist_ok=True)
            for st in states:
                (out_dir / f"s{st.session_index}.json").write_text(
                    json.dumps(st.to_dict(), ensure_ascii=False,
                               sort_keys=True, indent=1),
                    encoding="utf-8")
            (out_dir / "truth.json").write_text(
                json.dumps(truth, ensure_ascii=False, sort_keys=True, indent=1),
                encoding="utf-8")
            n_cases += 1
            n_states += len(states)
    print(f"cases={n_cases} states={n_states} "
          f"excluded_eval_sample_collisions={n_excluded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
