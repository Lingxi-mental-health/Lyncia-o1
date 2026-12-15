"""The `.adaptor` process protocol (architecture v0.2 §4.4).

Every adapter call is ``{python} {adaptor}/entry.py --request R --response S`` run with
cwd in the native project, argv only (never a shell), a bounded timeout and request
and response JSON files under the attempt directory. A call succeeds only when the
process exits 0, the response exists, its schema is valid and every artifact it
reports is readable with a matching hash. Exit 0 without a response fails; a timeout
is ``unknown`` and is never retried here.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from runner.ports.jobs import ArtifactRef, JsonObject, PortError, RunContext
from registry.contracts import ADAPTER_REQUEST_SCHEMA, ADAPTER_RESPONSE_SCHEMA, ComponentSpec, RegistryError

CALL_STATUSES = ("succeeded", "failed", "unknown")


class AdapterCallError(RuntimeError):
    """The call could not even be issued (undeclared operation, bad runtime)."""


@dataclass
class CallResult:
    status: str
    operation: str
    request_id: str
    payload: JsonObject = field(default_factory=dict)
    error: Optional[JsonObject] = None
    exit_code: Optional[int] = None
    duration_s: float = 0.0
    request_path: str = ""
    response_path: str = ""
    artifacts: List[ArtifactRef] = field(default_factory=list)

    def to_json(self) -> JsonObject:
        data = asdict(self)
        data["artifacts"] = [a.to_json() for a in self.artifacts]
        return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_artifacts(items: Any, run_dir: Path, run_id: str) -> List[ArtifactRef]:
    """Artifacts must be readable below the run directory with the declared hash and visibility."""
    if not isinstance(items, list):
        raise PortError("artifacts: expected list")
    run_dir = Path(run_dir).resolve()
    verified = []
    for index, item in enumerate(items):
        ref = ArtifactRef.from_json(item, f"artifacts[{index}]")
        candidate = Path(ref.uri)
        if not candidate.is_absolute():
            candidate = run_dir / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(run_dir):
            raise PortError(f"{ref.artifact_id}: artifact {ref.uri} lies outside the run directory")
        if not resolved.is_file():
            raise PortError(f"{ref.artifact_id}: artifact file is missing: {ref.uri}")
        actual = sha256_file(resolved)
        if actual != ref.sha256:
            raise PortError(f"{ref.artifact_id}: artifact hash mismatch ({actual[:12]} != {ref.sha256[:12]})")
        if ref.producer_run_id != run_id:
            raise PortError(f"{ref.artifact_id}: producer_run_id must be this run")
        if ref.visibility not in resolved.relative_to(run_dir).parts:
            raise PortError(f"{ref.artifact_id}: artifact is not stored under its declared visibility {ref.visibility}")
        verified.append(ref)
    return verified


class ProcessAdapter:
    def __init__(self, spec: ComponentSpec, runtime: Dict[str, str], workspace: Path, *, timeout_s: int = 600,
                 event_log: Any = None, environment: Optional[Dict[str, str]] = None):
        self.spec = spec
        self.workspace = Path(workspace).resolve()
        self.python = Path(runtime["python"])
        self.cwd = (self.workspace / runtime["cwd"]).resolve()
        if not self.python.is_absolute() or not os.access(self.python, os.X_OK):
            raise AdapterCallError(f"{spec.id}: runtime interpreter is not an executable absolute path")
        if not self.cwd.is_dir() or not self.cwd.is_relative_to(self.workspace):
            raise AdapterCallError(f"{spec.id}: runtime cwd must exist inside the workspace")
        self.timeout_s = timeout_s
        self.event_log = event_log
        self.environment = environment

    def argv(self) -> List[str]:
        adaptor = str((self.workspace / self.spec.adaptor_root).resolve())
        return [argument.replace("{python}", str(self.python)).replace("{adaptor}", adaptor)
                for argument in self.spec.entrypoint]

    def call(self, operation: str, payload: JsonObject, context: RunContext, *, request_id: Optional[str] = None,
             timeout_s: Optional[int] = None) -> CallResult:
        if operation not in self.spec.operations:
            raise AdapterCallError(f"{self.spec.id}: operation {operation!r} is not declared")
        if not self.spec.configured:
            raise AdapterCallError(f"{self.spec.id}: component is not configured")
        library_root = Path(__file__).resolve().parents[2]
        verify_role_library_assets(self.spec, self.workspace, library_root)
        calls = Path(context.run_dir) / "attempts" / f"{context.attempt:04d}" / "calls"
        calls.mkdir(parents=True, exist_ok=True)
        seq = len([p for p in calls.iterdir() if p.name.endswith(".request.json")])
        request_id = request_id or f"{context.run_id}:{context.attempt}:{operation}:{seq:04d}"
        stem = f"{seq:04d}-{operation}"
        request_path, response_path = calls / f"{stem}.request.json", calls / f"{stem}.response.json"
        write_json_atomic(request_path, {"schema_version": ADAPTER_REQUEST_SCHEMA, "operation": operation,
                                         "request_id": request_id, "component_id": self.spec.id,
                                         "payload": payload, "context": context.to_json()})
        argv = self.argv() + ["--request", str(request_path), "--response", str(response_path)]
        result = CallResult(status="unknown", operation=operation, request_id=request_id,
                            request_path=str(request_path), response_path=str(response_path))
        if self.event_log is not None:
            self.event_log.append("operation_started", component=self.spec.id, operation=operation,
                                  request_id=request_id, argv=[Path(argv[0]).name, *argv[1:]])
        started = time.monotonic()
        environment = dict(self.environment if self.environment is not None else os.environ)
        environment["COUNSELOR_WORKSPACE_ROOT"] = str(self.workspace)
        environment["COUNSELOR_ADAPTOR_ROOT"] = str((self.workspace / self.spec.adaptor_root).resolve())
        # The standard-library ports package the adapter imports; the workspace root may be a fixture.
        environment["COUNSELOR_LIB_ROOT"] = str(library_root)
        try:
            process = subprocess.run(argv, cwd=str(self.cwd), capture_output=True, text=True,
                                     timeout=timeout_s or self.timeout_s, env=environment)
        except subprocess.TimeoutExpired as exc:
            result.duration_s = round(time.monotonic() - started, 3)
            self._diagnostics(calls, stem, exc.stdout, exc.stderr)
            result.error = {"code": "timeout", "message": f"no response within {timeout_s or self.timeout_s}s; the native side may have acted",
                            "retryable": False}
            self._log("operation_unknown", result)
            return result
        result.duration_s = round(time.monotonic() - started, 3)
        result.exit_code = process.returncode
        self._diagnostics(calls, stem, process.stdout, process.stderr)
        if not response_path.is_file() or response_path.stat().st_size == 0:
            result.status = "failed"
            result.error = {"code": "missing_response", "message": f"exit {process.returncode} without a response file",
                            "retryable": False}
            self._log("operation_failed", result)
            return result
        try:
            response = json.loads(response_path.read_text(encoding="utf-8"))
            self._validate_response(response)
        except (ValueError, PortError) as exc:
            result.status = "failed"
            result.error = {"code": "invalid_response", "message": str(exc), "retryable": False}
            self._log("operation_failed", result)
            return result
        result.status, result.payload, result.error = response["status"], response["payload"], response["error"]
        if process.returncode != 0 and result.status == "succeeded":
            result.status = "failed"
            result.error = {"code": "nonzero_exit", "message": f"exit {process.returncode} contradicts a succeeded response",
                            "retryable": False}
        if result.status == "succeeded":
            try:
                result.artifacts = verify_artifacts(result.payload.get("artifacts", []), Path(context.run_dir), context.run_id)
            except PortError as exc:
                result.status, result.error = "failed", {"code": "artifact_verification", "message": str(exc), "retryable": False}
        self._log({"succeeded": "operation_succeeded", "failed": "operation_failed"}.get(result.status, "operation_unknown"), result)
        return result

    @staticmethod
    def _validate_response(response: Any) -> None:
        if not isinstance(response, dict) or response.get("schema_version") != ADAPTER_RESPONSE_SCHEMA:
            raise PortError("response: unsupported schema_version")
        if set(response) != {"schema_version", "status", "payload", "error"}:
            raise PortError("response: expected exactly schema_version/status/payload/error")
        if response["status"] not in CALL_STATUSES:
            raise PortError("response.status: expected succeeded|failed|unknown")
        if not isinstance(response["payload"], dict):
            raise PortError("response.payload: expected object")
        error = response["error"]
        if error is not None:
            if not isinstance(error, dict) or set(error) != {"code", "message", "retryable"} or not isinstance(error["retryable"], bool):
                raise PortError("response.error: expected null or {code, message, retryable}")
        if response["status"] != "succeeded" and error is None:
            raise PortError("response: failed/unknown responses must carry an error")

    @staticmethod
    def _diagnostics(calls: Path, stem: str, stdout: Any, stderr: Any) -> None:
        for name, content in (("stdout", stdout), ("stderr", stderr)):
            if content:
                text = content if isinstance(content, str) else content.decode("utf-8", errors="replace")
                (calls / f"{stem}.{name}.log").write_text(text, encoding="utf-8")

    def _log(self, event: str, result: CallResult) -> None:
        if self.event_log is not None:
            self.event_log.append(event, component=self.spec.id, operation=result.operation, request_id=result.request_id,
                                  status=result.status, exit_code=result.exit_code, duration_s=result.duration_s,
                                  error=result.error)


def verify_role_library_assets(spec: ComponentSpec, workspace: Path, library_root: Path) -> None:
    """Refuse an installed facade that differs from the source identity being frozen.

    Adapter imports prefer COUNSELOR_LIB_ROOT. A restored bundle may therefore run
    a wheel copy of a role asset; it must be byte-identical to the declared asset.
    Check before every call, including when a previously selected bundle is edited.
    """
    from runner.runtime.locking import hash_directory

    if workspace.resolve() == library_root.resolve():
        return
    for asset in spec.assets:
        if asset not in {"assistant/__init__.py", "user/__init__.py", "runner/ports/roles.py"} and not asset.startswith(
                ("assistant/providers", "user/providers")):
            continue
        expected, executed = workspace / asset, library_root / asset
        if expected.is_dir() and executed.is_dir():
            same = hash_directory(expected, skip_dirs={"__pycache__"}) == hash_directory(executed, skip_dirs={"__pycache__"})
        elif expected.is_file() and executed.is_file():
            same = sha256_file(expected) == sha256_file(executed)
        else:
            same = False
        if not same:
            raise AdapterCallError(f"{spec.id}: installed role asset differs from workspace: {asset}; install the matching wheel")


def build_adapter(spec: ComponentSpec, runtime_map: JsonObject, workspace: Path, **kwargs: Any) -> ProcessAdapter:
    runtimes = runtime_map.get("runtimes", {}) if isinstance(runtime_map, dict) else {}
    runtime = runtimes.get(spec.runtime_ref)
    if not runtime:
        raise AdapterCallError(f"{spec.id}: runtime {spec.runtime_ref!r} is not in the local runtime map")
    try:
        return ProcessAdapter(spec, runtime, workspace, **kwargs)
    except RegistryError as exc:
        raise AdapterCallError(str(exc)) from exc
