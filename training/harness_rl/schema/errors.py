"""Shared failure contract independent of any scoring implementation."""

from __future__ import annotations


class ScoringInfrastructureError(RuntimeError):
    """Required scoring could not complete; never a valid policy reward."""

    def __init__(
        self, message: str, attempts: list | None = None, request_payload: dict | None = None
    ) -> None:
        super().__init__(message)
        self.attempts = attempts or []
        self.request_payload = request_payload
