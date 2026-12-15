"""Shared HTTP authorization and bounded ASGI input for both service surfaces."""

from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 4 * 1024 * 1024


def authorize(authorization: str = Header(default="")) -> None:
    """Reject missing configuration and compare UTF-8 credentials safely."""
    secret = os.environ.get("HARNESS_PRODUCT_SECRET", "")
    if not secret:
        raise HTTPException(503, "Service authentication is not configured")
    if not isinstance(authorization, str) or not hmac.compare_digest(
        authorization.encode("utf-8"), ("Bearer " + secret).encode("utf-8")
    ):
        raise HTTPException(401, "Service authentication required")


class ServiceBoundary:
    """Authenticate before reading, then bound declared and streamed payloads.

    Buffers at most MAX_BODY_BYTES after authentication; uses only public ASGI
    messages, including for chunked input. All HTTP routes share this boundary.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers", [])
        credentials = [value for key, value in headers if key.lower() == b"authorization"]
        try:
            authorize(
                credentials[0].decode("utf-8", errors="replace") if len(credentials) == 1 else ""
            )
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, status_code=exc.status_code)(
                scope, receive, send
            )
            return
        lengths = [value for key, value in headers if key.lower() == b"content-length"]
        try:
            if len(lengths) > 1 or (lengths and (not lengths[0].isdigit())):
                raise ValueError("Invalid Content-Length")
            declared = int(lengths[0]) if lengths else 0
        except ValueError:
            await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(
                scope, receive, send
            )
            return
        if declared > MAX_BODY_BYTES:
            await JSONResponse({"detail": "Input too large"}, status_code=413)(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                await JSONResponse({"detail": "Input too large"}, status_code=413)(
                    scope, receive, send
                )
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
