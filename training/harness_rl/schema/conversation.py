"""Allowlisted policy input view: hidden patient state has no message method."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyView:
    """Only public speech crosses this boundary; no patient state serialization."""

    utterance: str

    def message(self) -> dict[str, str]:
        return {"role": "user", "content": self.utterance}
