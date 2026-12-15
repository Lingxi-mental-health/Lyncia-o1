"""Shared scaffolding for `.adaptor/<id>/entry.py` processes (architecture v0.2 §4.4).

An adapter imports this module from the workspace root (``COUNSELOR_WORKSPACE_ROOT``,
exported by the process adapter; standard library only, so any Python >= 3.9 works),
registers one handler per declared operation and lets ``run_entry`` parse the request,
dispatch, map exceptions to ``failed``/``unknown`` and write the response atomically.
No stdout/stderr text is ever part of the protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional

JsonObject = Dict[str, Any]
REQUEST_SCHEMA = "counselor.adapter-request/v1"
RESPONSE_SCHEMA = "counselor.adapter-response/v1"


class AdapterFailure(Exception):
    """A deterministic failure the adapter can explain; ``retryable`` is an honest hint only."""

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


class AdapterUnknown(AdapterFailure):
    """The native side may have acted; the caller must reconcile instead of retrying."""


def write_response(path: Path, status: str, payload: Optional[JsonObject] = None, error: Optional[JsonObject] = None) -> None:
    body = {"schema_version": RESPONSE_SCHEMA, "status": status, "payload": payload or {}, "error": error}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def env_value(reference: Any, where: str) -> str:
    """Secrets are passed as ``{"env": NAME}`` references; the value is read here, never logged."""
    if isinstance(reference, dict) and set(reference) == {"env"}:
        name = reference["env"]
        value = os.environ.get(name)
        if not value:
            raise AdapterFailure("missing_credential", f"{where}: environment variable {name} is not set")
        return value
    if isinstance(reference, str) and reference:
        return reference
    raise AdapterFailure("missing_credential", f"{where}: expected an env reference")


def run_entry(handlers: Dict[str, Callable[[JsonObject, JsonObject, JsonObject], JsonObject]], argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        write_response(args.response, "failed", error={"code": "bad_request", "message": str(exc), "retryable": False})
        return 0
    if request.get("schema_version") != REQUEST_SCHEMA:
        write_response(args.response, "failed", error={"code": "bad_request", "message": "unsupported request schema", "retryable": False})
        return 0
    operation = request.get("operation")
    handler = handlers.get(operation)
    if handler is None:
        write_response(args.response, "failed", error={"code": "unsupported_operation", "message": str(operation), "retryable": False})
        return 0
    payload, context = request.get("payload") or {}, request.get("context") or {}
    try:
        result = handler(payload, context, request)
        write_response(args.response, "succeeded", result)
    except AdapterUnknown as exc:
        write_response(args.response, "unknown", error={"code": exc.code, "message": exc.message, "retryable": False})
    except AdapterFailure as exc:
        write_response(args.response, "failed", error={"code": exc.code, "message": exc.message, "retryable": exc.retryable})
    except Exception as exc:  # noqa: BLE001 - the protocol needs a response for any failure
        print(traceback.format_exc(), file=sys.stderr)
        write_response(args.response, "failed", error={"code": "adapter_exception", "message": f"{type(exc).__name__}: {exc}", "retryable": False})
    return 0
