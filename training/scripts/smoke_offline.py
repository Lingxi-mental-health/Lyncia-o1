"""Run the real legacy episode loop with synthetic transports, no keys/network."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from harness_rl.agent.episode import run_episode
from harness_rl.data.persona_pool import Persona
from harness_rl.env.outer_harness import OuterHarness
from harness_rl.schema.action import render


def main() -> int:
    """Check complete loop, reward, history and hidden-truth isolation offline."""
    secret = "PRIVATE_TRUTH_CANARY_7c9a"
    persona = Persona("synthetic", "cbt", "rft", "工作压力", "工作", secret, "", {})
    calls: list[list[dict]] = []

    def policy(messages: list[dict]) -> str:
        calls.append(list(messages))
        assert secret not in json.dumps(messages, ensure_ascii=False)
        return render(
            assessment="核对",
            client_state_prefix="情绪",
            emotion="焦虑",
            client_state_suffix="",
            skill_refs=["empathic_validation"],
            strategy="理解",
            spoken="听起来这件事让你担心。",
        )

    reply = json.dumps(
        {"reply": "最近工作压力很大。", "emotion": "焦虑", "intensity": 3, "crisis": None},
        ensure_ascii=False,
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HARNESS_", "RELAX_", "BAIDU_"))
    }
    with (
        tempfile.TemporaryDirectory() as temporary,
        patch.dict(os.environ, environment, clear=True),
    ):

        class LocalHarness(OuterHarness):
            def __init__(self):
                super().__init__(Path(temporary))

        with (
            patch(
                "socket.socket.connect",
                side_effect=AssertionError("offline smoke attempted network"),
            ),
            patch(
                "socket.create_connection",
                side_effect=AssertionError("offline smoke attempted network"),
            ),
            patch("harness_rl.config.patient_chat", return_value=reply),
            patch(
                "harness_rl.agent.episode.OuterHarness",
                LocalHarness,
            ),
        ):
            result = run_episode(policy, persona, patient_client=object(), max_turns=2)
    assert len(calls) == 2 and len(result.turns) == 2
    assert result.session_reward is not None and not result.session_reward.veto
    assert all(turn.reward.format_ok for turn in result.turns)
    print(
        json.dumps(
            {
                "status": "passed",
                "level": "L1",
                "turns": len(result.turns),
                "reward": result.ret,
                "network": False,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
