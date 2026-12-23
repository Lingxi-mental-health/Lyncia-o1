"""Minimal standard-library HTTP/SSE client for `.adaptor` processes.

Adapters talk to native services (legacy practice API, platform platform, model
endpoints) with JSON requests and server-sent event streams. Only ``http.client``
is used so an adapter runs under any interpreter. A dropped connection while a
stream is open raises ``StreamDropped``: the caller must treat the turn as
unknown and reconcile against the service, never resend blindly.
"""
from __future__ import annotations

import http.client
import json
import socket
import ssl
from typing import Any, Dict, Iterable, Optional, Tuple
from urllib.parse import urlsplit

JsonObject = Dict[str, Any]


class HttpError(Exception):
    def __init__(self, status: int, body: str, url: str):
        super().__init__(f"HTTP {status} from {url}: {body[:300]}")
        self.status, self.body, self.url = status, body, url

    def detail_code(self) -> Optional[str]:
        try:
            data = json.loads(self.body)
        except ValueError:
            return None
        detail = data.get("detail") if isinstance(data, dict) else None
        if isinstance(detail, dict):
            return detail.get("code")
        if isinstance(data, dict):
            return data.get("code") or data.get("error", {}).get("code") if isinstance(data.get("error"), dict) else data.get("code")
        return None


class StreamDropped(Exception):
    """The server closed or timed out mid-stream; state on the native side is uncertain."""


class NativeHttp:
    def __init__(self, base_url: str, *, timeout_s: float = 30.0, headers: Optional[Dict[str, str]] = None):
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError(f"base_url must be http(s)://host[:port], got {base_url!r}")
        self.scheme, self.host, self.port = parts.scheme, parts.hostname, parts.port
        self.prefix = parts.path.rstrip("/")
        self.timeout_s = timeout_s
        self.headers = dict(headers or {})
        self.cookies: Dict[str, str] = {}

    def _connection(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        timeout = timeout or self.timeout_s
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=ssl.create_default_context())
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _headers(self, extra: Optional[Dict[str, str]] = None, *, json_body: bool = False) -> Dict[str, str]:
        headers = {"Accept": "application/json", **self.headers, **(extra or {})}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.cookies:
            headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in self.cookies.items())
        return headers

    def _absorb_cookies(self, response: http.client.HTTPResponse) -> None:
        for value in response.msg.get_all("Set-Cookie") or []:
            pair = value.split(";", 1)[0]
            name, _, cookie = pair.partition("=")
            if name.strip():
                self.cookies[name.strip()] = cookie.strip()

    def request_json(self, method: str, path: str, body: Optional[JsonObject] = None,
                     headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
        connection = self._connection()
        url = f"{self.scheme}://{self.host}:{self.port or ''}{self.prefix}{path}"
        try:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            connection.request(method, self.prefix + path, body=payload, headers=self._headers(headers, json_body=body is not None))
            response = connection.getresponse()
            self._absorb_cookies(response)
            text = response.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as exc:
            raise HttpError(0, f"{type(exc).__name__}: {exc}", url) from exc
        finally:
            connection.close()
        if response.status >= 400:
            raise HttpError(response.status, text, url)
        try:
            return response.status, (json.loads(text) if text.strip() else None)
        except ValueError as exc:
            raise HttpError(response.status, f"non-JSON body: {text[:200]}", url) from exc

    def stream_lines(self, method: str, path: str, body: Optional[JsonObject], *, headers: Optional[Dict[str, str]] = None,
                     read_timeout_s: Optional[float] = None) -> Iterable[str]:
        """Yield decoded lines of a streaming response; the caller stops iterating at its terminal frame."""
        connection = self._connection(read_timeout_s)
        url = f"{self.scheme}://{self.host}:{self.port or ''}{self.prefix}{path}"
        try:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            extra = {"Accept": "text/event-stream", **(headers or {})}
            connection.request(method, self.prefix + path, body=payload, headers=self._headers(extra, json_body=body is not None))
            response = connection.getresponse()
            self._absorb_cookies(response)
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            raise HttpError(0, f"{type(exc).__name__}: {exc}", url) from exc
        if response.status >= 400:
            text = response.read().decode("utf-8", errors="replace")
            connection.close()
            raise HttpError(response.status, text, url)
        try:
            buffer = b""
            while True:
                try:
                    chunk = response.read1(4096) if hasattr(response, "read1") else response.read(4096)
                except (socket.timeout, OSError, http.client.IncompleteRead) as exc:
                    raise StreamDropped(f"{type(exc).__name__}: {exc}") from exc
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace")
            if buffer:
                yield buffer.decode("utf-8", errors="replace")
        finally:
            connection.close()
