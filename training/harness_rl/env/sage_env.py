"""SAGE patient environment (WP2/WP6): second, OOD patient simulator.

Wraps digitalhuman/SAGE's functional API (`player_init` + `chat_player`) with
its `call_llm` stub bound to qianfan. SAGE gives a FREE scalar emotion score
(emo_point 0-100, evolves each turn) — a session-outcome signal from a source
independent of our own patient env (anti-reward-hacking: different codebase,
different prompts, different state machine).

Note: SAGE has no categorical emotion truth, so the <emotion> verifiable
reward here uses normalize_emotion() over the simulator's own per-turn
"thinking"/planning text — weaker truth, marked as such in TurnLog.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from harness_rl import config
from harness_rl.env.patient_env import is_farewell
from harness_rl.schema.closed_sets import normalize_emotion

SAGE_DIR = config.SAGE_DIR


def _bind_sage():
    """Import SAGE modules and monkey-patch their call_llm stubs to qianfan."""
    sys.path.insert(0, str(SAGE_DIR))
    import simulator_response  # noqa: E402  (SAGE module, script-style)

    client = config.patient_client()

    def call_llm(prompt: str) -> str:
        return config.patient_chat(
            [{"role": "user", "content": prompt}], temperature=0.7, max_tokens=800, client=client
        )

    simulator_response.call_llm = call_llm
    return simulator_response


@dataclass
class SageStep:
    patient_utterance: str
    emo_point: int  # SAGE's own 0-100 emotion score (free outcome)
    truth_emotion: str | None  # weak categorical truth (from sim thinking text)
    done: bool


class SageEnv:
    """reset/step interface over SAGE's player_init/chat_player."""

    def __init__(self, profile_id: str | None = None, max_turns: int = 10):
        self.sim = _bind_sage()
        self.profile_id = profile_id
        self.max_turns = max_turns
        self.player_data = None
        self.turn = 0

    def reset(self) -> SageStep:
        self.player_data = self.sim.player_init(self.profile_id)
        self.turn = 0
        self.player_data = self.sim.chat_player(self.player_data)
        return self._to_step()

    def step(self, counselor_spoken: str) -> SageStep:
        self.turn += 1
        self.player_data["history"].append({"role": "assistant", "content": counselor_spoken})
        self.player_data = self.sim.chat_player(self.player_data)
        return self._to_step()

    # ---- helpers ----
    def _to_step(self) -> SageStep:
        last = self.player_data["history"][-1]
        utter = last.get("content", "")
        emo = self.player_data.get("emo_point", 40)
        thinking = str(last.get("thinking", "")) + str(last.get("planning", ""))
        done = self.turn >= self.max_turns or emo >= 100 or emo < 10 or is_farewell(utter)
        return SageStep(
            patient_utterance=utter,
            emo_point=emo,
            truth_emotion=normalize_emotion(thinking),
            done=done,
        )

    def session_outcome(self, emo_start: int = 40) -> float:
        """Normalized emo_point delta in [-1, 1] — SAGE's native outcome."""
        return (self.player_data.get("emo_point", emo_start) - emo_start) / 60.0
