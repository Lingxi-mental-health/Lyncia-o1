"""relax_train: Harness task builder and the real Relax launcher behind the workspace TrainingBackend port.

Runs with cwd = this repository (or ``RELAX_HARNESS_ROOT``) in its own environment.

``prepare`` partitions the public bundles, hands every train session to the native
builder ``harness_rl.data.task_requests`` (state verified by hash and ``state_as_of``)
and writes the Relax prompt-data JSONL from the native rows verbatim; the training-job
record binds the six training identities (policy, patient, trainer, engine, harness,
reward), the launcher hash and every gap that would make a launch dishonest.
``submit`` runs the unmodified native launcher once, after recording a pending
submission; the Ray submission id is the native job id. A timeout or a launcher that
exits without printing an id leaves the submission ``pending`` and the attempt
``unknown``; ``reconcile`` then asks the Ray dashboard which job carries this run's
marker and adopts it, so a run is never submitted twice. ``collect`` only reads: the
job status of this job, the latest Megatron/LoRA checkpoint with per-shard hashes and
the episode sink attributed to this task set. ``export_model`` runs the harness's own
converter and emits ``counselor.model-export/v1``, which is not a service manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from harness_rl.workspace import relax_harness, relax_reward
from harness_rl.workspace.port import BackendFailure, BackendUnknown, Handler, WorkspacePort

COMPONENT_ID = "relax_train"
BACKEND = "relax"
JOB_ID = re.compile(r"raysubmit_[A-Za-z0-9]+")
JOB_LINE = re.compile(r"Job '([^']+)' submitted")
RAY_STATUS = {
    "PENDING": "pending",
    "RUNNING": "running",
    "SUCCEEDED": "succeeded",
    "FAILED": "failed",
    "STOPPED": "stopped",
}
SETTING_KEYS = (
    "launcher",
    "launcher_prompt_data",
    "environment",
    "exp_root",
    "dashboard",
    "launch_timeout_s",
    "query_timeout_s",
    "episode_sink",
    "acknowledged_gaps",
    "export",
    "export_timeout_s",
)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
)
KNOWN_EXPORTS = {
    "relax_lora_to_peft": ("relax-lora", "hf-peft-lora", ["bin/convert_relax_lora_to_peft.py"])
}
SUPPORTED_LAUNCHERS = ("run_gspo_qwen35_9B.sh", "run_gspo_qwen3omni_30B_A3B.sh")
OPERATIONS = ("prepare", "submit", "collect", "reconcile", "export_model")
# Bound roles whose frozen component configuration becomes agent settings.
ROLES = ("patient", "reward", "training_harness")
AGENT_ENV_KEY = re.compile(r"HARNESS_[A-Z0-9_]+")
# Gap codes no acknowledgement can waive: the launch would not be what the run records.
BINDING_GAPS = ("source_binding_", "role_binding_")


# --- environment ---------------------------------------------------------------------------


def harness_root() -> Path:
    root = Path(os.environ.get("RELAX_HARNESS_ROOT") or os.getcwd()).resolve()
    for required in ("harness_rl/agent/relax_app.py", "harness_rl/data/task_requests.py"):
        if not (root / required).is_file():
            raise BackendFailure(
                "native_root",
                f"relax_train: cwd (or RELAX_HARNESS_ROOT) must be the harness repository; missing {required}",
            )
    return root


def _workspace(payload: Dict[str, Any]) -> Path:
    return Path(
        payload.get("workspace") or os.environ.get("COUNSELOR_WORKSPACE_ROOT", ".")
    ).resolve()


def _settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    settings = dict(payload.get("component_config") or {})
    run_config = payload.get("config") or {}
    for key in SETTING_KEYS:
        if key in run_config:
            settings[key] = run_config[key]
    return settings


def _dirs(context: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    run_dir = Path(context["run_dir"])
    attempt_dir = run_dir / "attempts" / f"{int(context['attempt']):04d}"
    cache = run_dir / "native-cache" / "relax-train"
    cache.mkdir(parents=True, exist_ok=True)
    return run_dir, attempt_dir, cache


def _resolve(path_text: str, *bases: Path) -> Path:
    candidate = Path(path_text[len("file://") :] if path_text.startswith("file://") else path_text)
    if candidate.is_absolute():
        return candidate
    for base in bases:
        if (base / candidate).exists():
            return (base / candidate).resolve()
    return (bases[-1] / candidate).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(path: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True, stderr=subprocess.PIPE
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        return ""


def _write_artifact(
    path: Path,
    payload: Any,
    run_dir: Path,
    run_id: str,
    identifier: str,
    schema: str,
    visibility: str,
) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "artifact_id": identifier,
        "uri": str(path.relative_to(run_dir)),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "schema_version": schema,
        "producer_run_id": run_id,
        "visibility": visibility,
    }


def _file_artifact(
    path: Path, run_dir: Path, run_id: str, identifier: str, schema: str, visibility: str
) -> Dict[str, Any]:
    return {
        "artifact_id": identifier,
        "uri": str(path.relative_to(run_dir)),
        "sha256": _sha256(path),
        "schema_version": schema,
        "producer_run_id": run_id,
        "visibility": visibility,
    }


def _listing(root: Path) -> List[Dict[str, Any]]:
    entries = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        entries.append(
            {
                "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return entries


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _log(attempt_dir: Path, stem: str, stdout: Any, stderr: Any) -> None:
    for name, content in (("stdout", stdout), ("stderr", stderr)):
        if content:
            text = (
                content if isinstance(content, str) else content.decode("utf-8", errors="replace")
            )
            path = attempt_dir / "internal" / f"{stem}.{name}.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def _save_submissions(cache: Path, records: List[Dict[str, Any]]) -> None:
    path = cache / "submissions.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            {"schema_version": "counselor.training-submissions/v1", "records": records},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


# --- launcher --------------------------------------------------------------------------------

_LAUNCHER_TEXT: Dict[str, str] = {}


def launcher_text_cache(path: str) -> str:
    if path not in _LAUNCHER_TEXT:
        _LAUNCHER_TEXT[path] = Path(path).read_text(encoding="utf-8", errors="replace")
    return _LAUNCHER_TEXT[path]


def launcher_facts(harness: Path, settings: Dict[str, Any], workspace: Path) -> Dict[str, Any]:
    launcher_text = settings.get("launcher")
    if not isinstance(launcher_text, str) or not launcher_text:
        raise BackendFailure(
            "missing_config", "relax_train: config.launcher (native launcher script) is required"
        )
    launcher = _resolve(launcher_text, harness, workspace)
    if not launcher.is_file():
        raise BackendFailure(
            "missing_launcher", f"relax_train: launcher not found: {launcher_text}"
        )
    text = launcher.read_text(encoding="utf-8", errors="replace")
    agent_env: List[str] = []
    capture = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--agent-env"):
            capture = True
            continue
        if capture:
            if stripped.startswith("--") or stripped.startswith(")"):
                capture = False
                continue
            if stripped and not stripped.startswith("#"):
                agent_env.append(stripped.strip('"'))
    inside = launcher.is_relative_to(harness)
    return {
        "path": str(launcher),
        "relative": str(launcher.relative_to(harness)) if inside else None,
        "sha256": _sha256(launcher),
        "inside_harness": inside,
        "supports_prompt_data_env": "${PROMPT_DATA" in text,
        "supports_episode_dir": "HARNESS_EPISODE_DIR" in text,
        "supports_no_wait": "RAY_NO_WAIT" in text,
        "supports_submit_address": "RAY_SUBMIT_ADDRESS" in text,
        "supports_role_env": "counselor_agent_args" in text,
        "agent_env": agent_env,
        "env_references": sorted(set(re.findall(r"\$\{([A-Z_][A-Z0-9_]*)", text))),
    }


def role_config(payload: Dict[str, Any], role: str) -> Optional[Dict[str, Any]]:
    """Frozen component configuration of a bound role, or None when it was not given.

    The component configuration is the only authority: a legacy ``config.<role>`` section may
    repeat its values but never change or extend them.
    """
    ref = (payload.get("bindings") or {}).get(role)
    configs = payload.get("component_configs") or {}
    if not isinstance(ref, dict) or ref.get("id") not in configs:
        return None
    config = dict(configs[ref["id"]] or {})
    legacy = (payload.get("config") or {}).get(role) or {}
    conflicts = sorted(
        key for key, value in legacy.items() if key not in config or config[key] != value
    )
    if conflicts:
        raise BackendFailure(
            "role_config_conflict",
            f"relax_train: config.{role} differs from the frozen {ref['id']} configuration at "
            f"{conflicts}; put role settings in the component override",
        )
    return config


def prompt_versions_of(prompt_data: Path) -> set:
    """``metadata.prompt_version`` of every row in prepared prompt data (None when a row has none)."""
    rows = [
        json.loads(line)
        for line in prompt_data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {(row.get("metadata") or {}).get("prompt_version") for row in rows}


def check_prompt_version(role_env: Dict[str, str], prompt_versions: Any) -> None:
    """A bound harness prompt version must be the one the task rows run.

    ``relax_app`` uses ``metadata.prompt_version`` and falls back to ``HARNESS_PROMPT_VERSION``
    only when a row carries none, so forwarding the setting alone does not realize it.
    """
    bound = role_env.get("HARNESS_PROMPT_VERSION")
    if bound is None:
        return
    realized = sorted({str(version) if version else bound for version in prompt_versions})
    if realized != [bound]:
        raise BackendFailure(
            "role_binding_unrealized",
            f"relax_train: the bound harness prompt_version {bound!r} is not what the task rows "
            f"run: relax_app prefers their metadata.prompt_version, giving {realized}",
        )


def agent_environment(role_env: Dict[str, str]) -> Dict[str, str]:
    """Process settings that make a supporting launcher forward ``role_env`` on its single ``--agent-env``."""
    return {**role_env, "COUNSELOR_AGENT_ENV": " ".join(sorted(role_env))} if role_env else {}


def _dashboard(settings: Dict[str, Any]) -> str:
    dashboard = settings.get("dashboard")
    if not isinstance(dashboard, str) or not dashboard.startswith(("http://", "https://")):
        raise BackendFailure(
            "missing_config",
            "relax_train: config.dashboard must be the Ray dashboard URL used by the launcher (RAY_SUBMIT_ADDRESS)",
        )
    return dashboard.rstrip("/")


def job_id_from_output(stdout: str) -> Optional[str]:
    match = JOB_LINE.search(stdout)
    if match:
        return match.group(1)
    match = JOB_ID.search(stdout)
    return match.group(0) if match else None


# --- Ray dashboard and native outputs --------------------------------------------------------


def _query(url: str, timeout: float) -> Tuple[int, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - dashboard URL from configuration
            return response.status, json.loads(response.read().decode("utf-8") or "null")
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise BackendUnknown(
            "dashboard_unreachable", f"relax_train: Ray dashboard {url} unreachable: {exc}"
        ) from exc


def _job_info(dashboard: str, job_id: str, timeout: float) -> Dict[str, Any]:
    status, info = _query(f"{dashboard}/api/jobs/{job_id}", timeout)
    if status == 404 or info is None:
        raise BackendUnknown(
            "job_not_found",
            f"relax_train: Ray no longer reports job {job_id}; confirm its outcome manually",
        )
    if not isinstance(info, dict):
        raise BackendUnknown(
            "bad_dashboard_response", f"relax_train: unexpected job payload for {job_id}"
        )
    return info


def detect_format(root: Path) -> Tuple[str, Optional[str]]:
    for candidate in sorted(root.rglob("adapter_model.safetensors")):
        if (candidate.parent / "adapter_config.json").is_file():
            relative = candidate.parent.relative_to(root)
            return "relax-lora", (str(relative) if str(relative) != "." else None)
    names = {p.name for p in root.rglob("*") if p.is_file()}
    if (
        any(n.endswith(".distcp") for n in names)
        or {"common.pt", "metadata.json"} <= names
        or "latest_checkpointed_iteration.txt" in names
    ):
        return "megatron-dist", None
    if "config.json" in names and any(n.endswith(".safetensors") for n in names):
        return "hf-safetensors", None
    return "unknown", None


def summarize_episodes(sink: Path, job: Dict[str, Any], attribution: str) -> Dict[str, Any]:
    summary = {
        "sink": str(sink),
        "attribution": attribution,
        "present": sink.is_file(),
        "rows": 0,
        "unparsable": 0,
        "attributed": 0,
        "invalid": 0,
        "finite_rewards": 0,
        "reward_mean": None,
        "states_seen": 0,
        "states_expected": len(job["tasks"]["state_hashes"]),
    }
    if not sink.is_file():
        return summary
    expected = set(job["tasks"]["state_hashes"])
    split_hash = job["tasks"]["split_manifest_hash"]
    total = 0.0
    seen = set()
    with sink.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            summary["rows"] += 1
            try:
                row = json.loads(line)
            except ValueError:
                summary["unparsable"] += 1
                continue
            task_request = (
                row.get("task_request") if isinstance(row.get("task_request"), dict) else None
            )
            if task_request is None or task_request.get("split_manifest_hash") != split_hash:
                continue
            summary["attributed"] += 1
            if task_request.get("state_hash") in expected:
                seen.add(task_request["state_hash"])
            invalid = bool(row.get("episode_error")) or row.get("r16_valid") == 0
            summary["invalid"] += invalid
            reward = row.get("reward")
            if (
                isinstance(reward, (int, float))
                and not isinstance(reward, bool)
                and reward == reward
                and abs(reward) != float("inf")
            ):
                summary["finite_rewards"] += 1
                if not invalid:
                    total += float(reward)
            else:
                summary["invalid"] += 0 if invalid else 1
    valid = summary["attributed"] - summary["invalid"]
    summary["reward_mean"] = round(total / valid, 6) if valid > 0 else None
    summary["states_seen"] = len(seen)
    return summary


class RelaxTrainBackend:
    """The five TrainingBackend operations over this repository, bound to one workspace port."""

    def __init__(self, port: WorkspacePort):
        self.port = port
        self.training = port.require_training(COMPONENT_ID)

    def operations(self) -> Dict[str, Handler]:
        return {name: getattr(self, name) for name in OPERATIONS}

    # --- submissions (run level; one honest record per launch) ------------------------------

    def _submissions(self, cache: Path) -> List[Dict[str, Any]]:
        path = cache / "submissions.json"
        if not path.is_file():
            return []
        records = json.loads(path.read_text(encoding="utf-8")).get("records", [])
        return [self.training.validate_submission(r) for r in records]

    # --- training job record ----------------------------------------------------------------

    def _find_job(self, run_dir: Path, attempt_dir: Path) -> Tuple[Path, Dict[str, Any]]:
        candidates = [attempt_dir] + sorted(
            (p for p in (run_dir / "attempts").iterdir() if p.is_dir() and p != attempt_dir),
            reverse=True,
        )
        for directory in candidates:
            path = directory / "internal" / "relax-training-job.json"
            if path.is_file():
                try:
                    return path, self.training.validate_training_job(
                        json.loads(path.read_text(encoding="utf-8"))
                    )
                except (ValueError, self.training.TrainingError) as exc:
                    raise BackendFailure("bad_job_record", f"relax_train: {path}: {exc}") from exc
        raise BackendFailure(
            "not_prepared",
            "relax_train: no training-job record exists for this run; run prepare first",
        )

    def _identities(self, bindings: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        identities, gaps = {}, []
        for role in self.training.TRAINING_ROLES:
            ref = bindings.get(role)
            if not isinstance(ref, dict) or not ref.get("id"):
                raise BackendFailure(
                    "missing_binding", f"relax_train: training role {role} is not bound"
                )
            identities[role] = {
                key: ref.get(key)
                for key in (
                    "id",
                    "version",
                    "source_revision",
                    "source_tree_hash",
                    "adaptor_hash",
                    "config_hash",
                    "assets_hash",
                    "environment_hash",
                    "dirty",
                )
            }
            if ref.get("incomplete_reasons"):
                gaps.append(
                    f"identity_incomplete: {role} ({ref['id']}): {'; '.join(ref['incomplete_reasons'])}"
                )
        return identities, gaps

    def _environment(self, settings: Dict[str, Any]) -> Dict[str, str]:
        environment = dict(os.environ)
        for key, value in (settings.get("environment") or {}).items():
            environment[str(key)] = (
                self.port.env_value(value, f"relax_train.environment.{key}")
                if isinstance(value, dict)
                else str(value)
            )
        # Which HARNESS_* a bound launcher may accept is decided here, never inherited from the caller.
        environment["COUNSELOR_AGENT_ENV"] = ""
        environment["COUNSELOR_TRAINER_ENV"] = " ".join(
            sorted(
                str(k) for k in (settings.get("environment") or {}) if str(k).startswith("HARNESS_")
            )
        )
        return environment

    def _bound_environment(
        self,
        payload: Dict[str, Any],
        harness: Path,
        launcher: Path,
        policy: Dict[str, Any],
        prompt_data: Path,
        exp_home: Path,
        environment: Dict[str, str],
    ) -> Dict[str, str]:
        """Verify the source actually selected by supported launchers before a live launch."""
        if (payload.get("run_spec") or {}).get("mode", "live") == "replay":
            return {}  # Fixture launches are test evidence only.
        workspace = _workspace(payload)
        supported = {harness / "scripts" / name for name in SUPPORTED_LAUNCHERS}
        if launcher not in supported or "COUNSELOR_LAUNCH_PROBE" not in launcher.read_text(
            encoding="utf-8"
        ):
            raise BackendFailure(
                "source_binding_unavailable",
                "relax_train: this launcher has no supported workspace source-binding contract",
            )
        if self.port.source_identity is None:
            raise BackendFailure(
                "source_binding_unavailable",
                "relax_train: the workspace port provides no source identity",
            )
        try:
            for role in ("engine", "trainer", "training_harness"):
                ref = payload["bindings"][role]
                source = self.port.source_identity(workspace, ref["id"])
                if (
                    source["dirty"]
                    or source["revision"] != ref["source_revision"]
                    or source["tree_hash"] != ref["source_tree_hash"]
                ):
                    raise BackendFailure(
                        "source_binding_mismatch",
                        f"relax_train: {role} source differs from the frozen clean binding",
                    )
                if role == "engine":
                    engine_root = source["source_root"]
                elif source["source_root"] != harness:
                    raise BackendFailure(
                        "source_binding_mismatch",
                        f"relax_train: {role} does not resolve to the active harness",
                    )
        except (LookupError, TypeError) as exc:
            raise BackendFailure(
                "source_binding_mismatch",
                f"relax_train: cannot establish frozen source identity: {exc}",
            ) from exc
        expected = {
            "engine_root": str(engine_root),
            "harness_root": str(harness),
            "hf_checkpoint": str(Path(str(policy.get("hf_checkpoint") or "")).resolve()),
            "load": str(Path(str(policy.get("load") or "")).resolve()),
            "prompt_data": str(prompt_data.resolve()),
            "exp_home": str(exp_home.resolve()),
            "agent_env": {
                key: environment[key]
                for key in set(
                    environment.get("COUNSELOR_AGENT_ENV", "").split()
                    + environment.get("COUNSELOR_TRAINER_ENV", "").split()
                )
            },
        }
        names = (
            "COUNSELOR_ENGINE_ROOT",
            "COUNSELOR_HARNESS_ROOT",
            "COUNSELOR_HF_CHECKPOINT",
            "COUNSELOR_LOAD_CHECKPOINT",
            "COUNSELOR_PROMPT_DATA",
            "COUNSELOR_EXP_HOME",
        )
        binding = dict(zip(names, expected.values()))
        binding.update(RELAX_DIR=str(engine_root), HARNESS_DIR=str(harness))
        process = subprocess.run(
            ["bash", str(launcher)],
            cwd=str(harness),
            env={
                **environment,
                **binding,
                "COUNSELOR_LAUNCH_PROBE": "1",
                "COUNSELOR_PROBE_PYTHON": sys.executable,
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        try:
            actual = json.loads(process.stdout) if process.returncode == 0 else None
        except ValueError:
            actual = None
        unowned = actual.pop("unowned", None) if isinstance(actual, dict) else None
        if unowned:
            raise BackendFailure(
                "role_binding_unowned",
                f"relax_train: the launch would read HARNESS_* settings no role or trainer record owns: "
                f"{unowned}; bind them through a role or record them in relax_train.environment",
            )
        if actual != expected:
            raise BackendFailure(
                "source_binding_mismatch",
                "relax_train: launcher probe did not resolve the frozen source and input paths",
            )
        return {**binding, "COUNSELOR_LAUNCH_PROBE": "0"}

    def _role_environment(
        self, payload: Dict[str, Any], context: Dict[str, Any]
    ) -> Tuple[Dict[str, str], Dict[str, Any]]:
        """Agent settings realized from the bound patient, reward and harness configurations.

        The patient's own ``init_environment`` supplies its settings; reward and harness
        settings come from this package. Two roles may name the same setting only with the
        same value. Roles whose configuration was not given contribute nothing and are listed.
        """
        contributions, unbound = [], []
        for role in ROLES:
            config = role_config(payload, role)
            if config is None:
                unbound.append(role)
            elif role == "patient":
                if self.port.resolve_role is None:
                    raise BackendFailure(
                        "role_binding_unsupported",
                        "relax_train: the workspace port cannot resolve the bound patient",
                    )
                result = self.port.resolve_role(payload, role, "init_environment", context)
                contributions.append((role, result.get("environment") or {}))
            elif role == "reward":
                contributions.append((role, relax_reward.environment(config)))
            else:
                contributions.append((role, relax_harness.environment(config)))
        values: Dict[str, str] = {}
        sources: Dict[str, str] = {}
        for role, env in contributions:
            for key, value in env.items():
                if not AGENT_ENV_KEY.fullmatch(str(key)):
                    raise BackendFailure(
                        "role_binding_unsupported",
                        f"relax_train: {role} emits {key}, which is not a HARNESS_* agent setting",
                    )
                if key in values and values[key] != str(value):
                    raise BackendFailure(
                        "role_conflict",
                        f"relax_train: {role} sets {key}={value!r} but {sources[key]} sets {values[key]!r}",
                    )
                values[str(key)], sources[str(key)] = str(value), role
        return values, {"values": values, "sources": sources, "unbound_roles": unbound}

    @staticmethod
    def _role_conflicts(values: Dict[str, str], settings: Dict[str, Any]) -> None:
        """A bound role setting never silently loses to, or overrides, a trainer or ambient value."""
        explicit = settings.get("environment") or {}
        for key, value in values.items():
            if key in explicit and (isinstance(explicit[key], dict) or str(explicit[key]) != value):
                raise BackendFailure(
                    "role_conflict",
                    f"relax_train: relax_train.environment sets {key}, which the bound roles set to {value!r}",
                )
            ambient = os.environ.get(key)
            if ambient is not None and ambient != value:
                raise BackendFailure(
                    "role_conflict",
                    f"relax_train: the ambient environment sets {key}={ambient!r}, "
                    f"but the bound roles set {value!r}",
                )

    # --- prepare ----------------------------------------------------------------------------

    def prepare(
        self, payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
    ) -> Dict[str, Any]:
        training, fingerprint = self.training, self.port.fingerprint
        harness = harness_root()
        workspace = _workspace(payload)
        settings = _settings(payload)
        run_dir, attempt_dir, cache = _dirs(context)
        run_id, attempt = context["run_id"], int(context["attempt"])
        config = payload.get("config") or {}
        tasks_config = config.get("tasks")
        if (
            not isinstance(tasks_config, dict)
            or not isinstance(tasks_config.get("states"), dict)
            or not tasks_config.get("state_root")
        ):
            raise BackendFailure(
                "missing_config",
                "relax_train: config.tasks needs state_root and states (native pre-session states by key)",
            )
        inputs = [
            i
            for i in (payload.get("inputs") or [])
            if i.get("schema_version") == "counselor.public/v1"
        ]
        if not inputs:
            raise BackendFailure(
                "missing_input",
                "relax_train: at least one counselor.public/v1 bundle input is required",
            )
        bundle_paths = []
        for item in inputs:
            path = _resolve(str(item["uri"]), run_dir, workspace)
            if not path.is_file():
                raise BackendFailure(
                    "missing_input", f"relax_train: input not found: {item['uri']}"
                )
            if _sha256(path) != item.get("sha256"):
                raise BackendFailure(
                    "input_hash_mismatch",
                    f"relax_train: {item['artifact_id']} changed since it was referenced",
                )
            bundle_paths.append(path)
        state_root = _resolve(str(tasks_config["state_root"]), workspace)
        runtime_map = (
            payload.get("runtime_map") if isinstance(payload.get("runtime_map"), dict) else {}
        )
        runtimes = dict(runtime_map.get("runtimes") or {})
        if "relax_train" not in runtimes:  # this process is the relax_train runtime
            runtimes["relax_train"] = {
                "python": sys.executable,
                "cwd": str(harness.relative_to(workspace))
                if harness.is_relative_to(workspace)
                else ".",
            }
        output_dir = cache / "tasks"
        if output_dir.exists():
            manifest_path = output_dir / "tasks.json"
            if not manifest_path.is_file():
                raise BackendFailure(
                    "tasks_changed",
                    "relax_train: a partial native task directory exists; start a new run",
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for task in manifest["tasks"]:
                if (
                    fingerprint(json.loads(Path(task["request"]).read_text(encoding="utf-8")))
                    != task["request_sha256"]
                ):
                    raise BackendFailure(
                        "tasks_changed", f"relax_train: native task request changed: {task['key']}"
                    )
                if (
                    task.get("native")
                    and fingerprint(
                        json.loads(Path(task["native"]["path"]).read_text(encoding="utf-8"))
                    )
                    != task["native"]["sha256"]
                ):
                    raise BackendFailure(
                        "tasks_changed", f"relax_train: native task row changed: {task['key']}"
                    )
            reused = True
        else:
            try:
                manifest = self.port.prepare_training_tasks(
                    workspace,
                    {"schema_version": "counselor.runtime-map/v1", "runtimes": runtimes},
                    bundle_paths,
                    backend="harness",
                    state_root=state_root,
                    states=tasks_config["states"],
                    output_dir=output_dir,
                    seed=str(tasks_config.get("seed", "counselor-v1")),
                    validation=float(tasks_config.get("validation", 0.1)),
                    test=float(tasks_config.get("test", 0.1)),
                    run_native=True,
                )
            except self.port.synthesis_error as exc:
                raise BackendFailure("native_builder", f"relax_train: {exc}") from exc
            reused = False
        if not manifest["tasks"]:
            raise BackendFailure(
                "no_train_tasks",
                f"relax_train: no train sessions after the visitor split (held out {len(manifest['held_out'])}, "
                f"missing states {manifest['missing_states']})",
            )
        if manifest["missing_states"]:
            raise BackendFailure(
                "missing_states",
                f"relax_train: train sessions without native state: {manifest['missing_states']}",
            )
        rows = []
        prompt_versions = set()
        for task in manifest["tasks"]:
            row = json.loads(Path(task["native"]["path"]).read_text(encoding="utf-8"))
            if "messages" not in row or "metadata" not in row:
                raise BackendFailure(
                    "native_builder",
                    f"relax_train: native row for {task['key']} lacks messages/metadata",
                )
            prompt_versions.add(row["metadata"].get("prompt_version"))
            rows.append(json.dumps(row, ensure_ascii=False))
        prompt_text = "\n".join(rows) + "\n"
        canonical = cache / "prompts_rft.jsonl"
        if canonical.exists() and canonical.read_text(encoding="utf-8") != prompt_text:
            raise BackendFailure(
                "tasks_changed",
                "relax_train: the run-level prompt data differs from the current native rows; start a new run",
            )
        canonical.write_text(prompt_text, encoding="utf-8")
        prompts_path = attempt_dir / "internal" / "relax-prompts.jsonl"
        prompts_path.parent.mkdir(parents=True, exist_ok=True)
        prompts_path.write_text(prompt_text, encoding="utf-8")
        tasks_copy = attempt_dir / "internal" / "relax-tasks.json"
        tasks_copy.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        identities, gaps = self._identities(payload.get("bindings") or {})
        launcher = launcher_facts(harness, settings, workspace)
        role_env, role_record = self._role_environment(payload, context)
        self._role_conflicts(role_env, settings)
        check_prompt_version(role_env, prompt_versions)
        if role_env and not launcher["supports_role_env"]:
            gaps.append(
                f"role_binding_unrealized: the launcher does not forward the bound role settings {sorted(role_env)} "
                "(it must pass AGENTIC_ARGS through counselor_agent_args)"
            )
        if (
            role_record["unbound_roles"]
            and (payload.get("run_spec") or {}).get("mode", "live") != "replay"
        ):
            gaps.append(
                f"role_binding_missing: no effective configuration was given for {role_record['unbound_roles']}"
            )
        native_artifacts = harness / "artifacts"
        if state_root != native_artifacts.resolve():
            gaps.append(
                f"foreign_state_root: states live under {state_root}, but harness_rl.agent.relax_app resolves state_ref under {native_artifacts}"
            )
        if not launcher["inside_harness"]:
            gaps.append(
                f"launcher_outside_harness: {launcher['path']} is not a script of trainer/rl-relax"
            )
        if not launcher["supports_prompt_data_env"] and not settings.get("launcher_prompt_data"):
            gaps.append(
                "prompt_data_hardcoded: the launcher does not read ${PROMPT_DATA}; set launcher_prompt_data to the file it trains on"
            )
        policy_id = identities["policy_model"]["id"]
        policy_config = (payload.get("component_configs") or {}).get(policy_id) or {}
        policy = {
            "id": policy_id,
            "hf_checkpoint": policy_config.get("hf_checkpoint"),
            "load": policy_config.get("load"),
        }
        for key in ("hf_checkpoint", "load"):
            value = policy.get(key)
            if not isinstance(value, str) or not value:
                gaps.append(
                    f"policy_unspecified: policy component {policy_id} has no {key} path in its configuration"
                )
                continue
            policy[f"{key}_reachable"] = Path(value).is_dir()
            if not policy[f"{key}_reachable"]:
                gaps.append(f"policy_unreachable: {key} {value} is not a directory on this host")
            if "COUNSELOR_LAUNCH_PROBE" not in launcher_text_cache(
                launcher["path"]
            ) and value.rstrip("/") not in launcher_text_cache(launcher["path"]):
                gaps.append(
                    f"launcher_policy_mismatch: the launcher text does not reference the bound {key} {value}"
                )
        dirty = _git(harness, "status", "--porcelain", "--ignore-submodules=none")
        if dirty:
            gaps.append("harness_dirty: trainer/rl-relax has uncommitted changes")
        if (payload.get("run_spec") or {}).get("mode", "live") != "replay":
            environment = {**self._environment(settings), **agent_environment(role_env)}
            try:
                self._bound_environment(
                    payload,
                    harness,
                    Path(launcher["path"]),
                    policy,
                    canonical,
                    _resolve(str(settings.get("exp_root") or "exp"), workspace) / run_id,
                    environment,
                )
            except BackendFailure as exc:
                gaps.append(f"{exc.code}: {exc.message}")
        acknowledged = set(settings.get("acknowledged_gaps") or [])
        codes = [gap.split(":", 1)[0] for gap in gaps]
        submittable = all(
            code in acknowledged and not code.startswith(BINDING_GAPS) for code in codes
        )
        job = {
            "schema_version": training.TRAINING_JOB_SCHEMA,
            "backend": BACKEND,
            "prompt_data": {
                "uri": str(prompts_path.relative_to(run_dir)),
                "sha256": _sha256(prompts_path),
                "rows": len(rows),
            },
            "tasks": {
                "uri": str(tasks_copy.relative_to(run_dir)),
                "sha256": _sha256(tasks_copy),
                "split_manifest_hash": manifest["split_manifest_hash"],
                "count": len(manifest["tasks"]),
                "state_hashes": [t["state_hash"] for t in manifest["tasks"]],
            },
            "identities": identities,
            "policy": policy,
            "native": {
                "harness_root": str(harness),
                "harness_revision": _git(harness, "rev-parse", "HEAD") or "unknown",
                "harness_dirty": bool(dirty),
                "builder": "harness_rl.data.task_requests",
                "agent_entry": "harness_rl.agent.relax_app",
                "prompt_versions": sorted(str(v) for v in prompt_versions),
                "state_root": str(state_root),
                "native_state_root": str(native_artifacts),
                "canonical_prompt_data": str(canonical),
                "launcher": launcher,
                "role_environment": role_record,
                "environment": {
                    k: v
                    for k, v in (settings.get("environment") or {}).items()
                    if not (isinstance(v, dict) and set(v) == {"env"})
                },
                "secret_environment": sorted(
                    k
                    for k, v in (settings.get("environment") or {}).items()
                    if isinstance(v, dict) and set(v) == {"env"}
                ),
                "tasks_reused": reused,
                "split": {
                    "seed": manifest["seed"],
                    "validation": manifest["validation"],
                    "test": manifest["test"],
                },
                "held_out": len(manifest["held_out"]),
                "quality": manifest["quality"],
            },
            "gaps": gaps,
            "submittable": submittable,
        }
        try:
            training.validate_training_job(job)
        except training.TrainingError as exc:
            raise BackendFailure("job_record", f"relax_train: {exc}") from exc
        artifacts = [
            _write_artifact(
                attempt_dir / "internal" / "relax-training-job.json",
                job,
                run_dir,
                run_id,
                f"relax-training-job-{run_id}-{attempt:04d}",
                training.TRAINING_JOB_SCHEMA,
                "internal",
            ),
            _file_artifact(
                prompts_path,
                run_dir,
                run_id,
                f"relax-prompts-{run_id}-{attempt:04d}",
                "counselor.relax-prompt-data/v1",
                "internal",
            ),
            _file_artifact(
                tasks_copy,
                run_dir,
                run_id,
                f"relax-tasks-{run_id}-{attempt:04d}",
                "counselor.training-tasks/v1",
                "internal",
            ),
        ]
        return {
            "artifacts": artifacts,
            "tasks": len(manifest["tasks"]),
            "held_out": len(manifest["held_out"]),
            "gaps": gaps,
            "submittable": submittable,
            "prompt_versions": job["native"]["prompt_versions"],
            "tasks_reused": reused,
        }

    # --- submit -----------------------------------------------------------------------------

    def submit(
        self, payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
    ) -> Dict[str, Any]:
        harness = harness_root()
        workspace = _workspace(payload)
        settings = _settings(payload)
        run_dir, attempt_dir, cache = _dirs(context)
        run_id, attempt = context["run_id"], int(context["attempt"])
        _, job = self._find_job(run_dir, attempt_dir)
        if not job["submittable"]:
            raise BackendFailure(
                "not_submittable",
                "relax_train: the training job has unacknowledged gaps; fix them or list their codes in "
                f"acknowledged_gaps: {job['gaps']}",
            )
        records = self._submissions(cache)
        for record in records:
            if record["state"] == "pending":
                raise BackendFailure(
                    "submission_pending",
                    f"relax_train: submission {record['request_id']} of attempt {record['attempt']} has not been "
                    "reconciled; reconcile before submitting again",
                )
            if record["state"] == "submitted":
                raise BackendFailure(
                    "already_submitted",
                    f"relax_train: this run already submitted native job {record['job_id']}; collect it instead",
                )
        launcher = Path(job["native"]["launcher"]["path"])
        if not launcher.is_file() or _sha256(launcher) != job["native"]["launcher"]["sha256"]:
            raise BackendFailure(
                "launcher_changed",
                "relax_train: the launcher changed since prepare; prepare again in a new run",
            )
        exp_root_text = settings.get("exp_root")
        if not isinstance(exp_root_text, str) or not exp_root_text:
            raise BackendFailure(
                "missing_config",
                "relax_train: config.exp_root (where EXP_HOME/<run_id> is created) is required",
            )
        exp_home = _resolve(exp_root_text, workspace) / run_id
        exp_home.mkdir(parents=True, exist_ok=True)
        prompt_data = Path(job["native"]["canonical_prompt_data"])
        if not prompt_data.is_file() or _sha256(prompt_data) != job["prompt_data"]["sha256"]:
            raise BackendFailure(
                "prompt_data_changed",
                "relax_train: the prepared prompt data changed; prepare again",
            )
        if not job["native"]["launcher"]["supports_prompt_data_env"]:
            fixed = _resolve(str(settings.get("launcher_prompt_data")), harness, workspace)
            if not fixed.is_file() or _sha256(fixed) != job["prompt_data"]["sha256"]:
                raise BackendFailure(
                    "prompt_data_mismatch",
                    f"relax_train: the launcher trains on {fixed}, which is not the prepared prompt data",
                )
        dashboard = _dashboard(settings)
        role_env, _ = self._role_environment(payload, context)
        if role_env != (job["native"].get("role_environment") or {}).get("values", {}):
            raise BackendFailure(
                "role_binding_changed",
                "relax_train: the bound role settings changed since prepare; prepare again in a new run",
            )
        check_prompt_version(
            role_env, prompt_versions_of(prompt_data)
        )  # the hash-verified rows this launch trains on
        self._role_conflicts(role_env, settings)
        environment = {**self._environment(settings), **agent_environment(role_env)}
        environment.update(
            {
                "EXP_HOME": str(exp_home),
                "EXP_DIR": str(exp_home),
                "PROMPT_DATA": str(prompt_data),
                "RAY_NO_WAIT": "1",
                "RAY_SUBMIT_ADDRESS": dashboard,
                "HARNESS_EPISODE_DIR": str(exp_home / "episodes"),
                "COUNSELOR_RUN_ID": run_id,
            }
        )
        environment.update(
            self._bound_environment(
                payload, harness, launcher, job["policy"], prompt_data, exp_home, environment
            )
        )
        marker = f"{exp_home}/checkpoints"
        record = {
            "schema_version": self.training.SUBMISSION_SCHEMA,
            "backend": BACKEND,
            "run_id": run_id,
            "attempt": attempt,
            "request_id": request.get("request_id", ""),
            "state": "pending",
            "launcher": job["native"]["launcher"]["sha256"],
            "exp_home": str(exp_home),
            "dashboard": dashboard,
            "marker": marker,
            "started_at": _now(),
        }
        records.append(record)
        _save_submissions(cache, records)
        timeout = settings.get("launch_timeout_s", 600)
        try:
            process = subprocess.run(
                ["bash", str(launcher)],
                cwd=str(harness),
                env=environment,
                capture_output=True,
                text=True,
                timeout=float(timeout) if isinstance(timeout, (int, float)) else 600.0,
            )
        except subprocess.TimeoutExpired as exc:
            _log(attempt_dir, "relax-launch", exc.stdout, exc.stderr)
            raise BackendUnknown(
                "launch_timeout",
                f"relax_train: the launcher did not return within {timeout}s; Ray may hold the job. "
                "Reconcile before any new submission.",
            )
        except OSError as exc:
            record.update(
                state="not_submitted",
                resolved_at=_now(),
                resolution=f"launcher could not start: {exc}",
            )
            _save_submissions(cache, records)
            raise BackendFailure(
                "launch_failed", f"relax_train: launcher could not start: {exc}"
            ) from exc
        _log(attempt_dir, "relax-launch", process.stdout, process.stderr)
        job_id = job_id_from_output(process.stdout or "")
        if job_id is None:
            raise BackendUnknown(
                "no_job_id",
                f"relax_train: the launcher exited {process.returncode} without a Ray submission id; "
                "acceptance is unknown, reconcile against the dashboard before any retry",
            )
        record.update(
            state="submitted",
            job_id=job_id,
            resolved_at=_now(),
            resolution="launcher printed the submission id",
        )
        _save_submissions(cache, records)
        native_job = {
            "backend": BACKEND,
            "job_id": job_id,
            "exp_home": str(exp_home),
            "dashboard": dashboard,
            "marker": marker,
            "launcher_sha256": job["native"]["launcher"]["sha256"],
            "submitted_at": record["resolved_at"],
            "launcher_exit": process.returncode,
        }
        if process.returncode != 0:
            raise BackendUnknown(
                "launcher_exit_after_submit",
                f"relax_train: job {job_id} was submitted but the launcher exited {process.returncode}; "
                "collect the job before deciding anything",
            )
        return {"job_id": job_id, "native_job": native_job}

    # --- collect / reconcile ----------------------------------------------------------------

    def _checkpoint(
        self, exp_home: Path, job_id: str
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        base = exp_home / "checkpoints"
        iterations = []
        if base.is_dir():
            for path in sorted(base.iterdir()):
                match = re.fullmatch(r"iter_(\d+)", path.name)
                if match and path.is_dir():
                    iterations.append({"global_step": int(match.group(1)), "path": str(path)})
        latest_file = base / "latest_checkpointed_iteration.txt"
        latest = None
        if latest_file.is_file():
            text = latest_file.read_text(encoding="utf-8").strip()
            if text.isdigit():
                latest = int(text)
        if latest is None and iterations:
            latest = iterations[-1]["global_step"]
        if latest is None:
            return None, iterations
        directory = base / f"iter_{latest:07d}"
        if not directory.is_dir():
            candidates = [i for i in iterations if i["global_step"] == latest]
            if not candidates:
                return None, iterations
            directory = Path(candidates[0]["path"])
        shards = _listing(directory)
        if not shards:
            return None, iterations
        fmt, weights_dir = detect_format(directory)
        record = {
            "schema_version": self.training.CHECKPOINT_SCHEMA,
            "backend": BACKEND,
            "job_id": job_id,
            "global_step": latest,
            "format": fmt,
            "path": str(directory),
            "shards": shards,
            "shards_hash": self.port.fingerprint([[s["path"], s["sha256"]] for s in shards]),
            "policy_revision": f"{job_id}@step{latest}",
            "produced_at": time.strftime(
                "%Y-%m-%dT%H:%M:%S%z", time.localtime(directory.stat().st_mtime)
            ),
        }
        if weights_dir:
            record["weights_dir"] = weights_dir
        return record, iterations

    def _collect(
        self, payload: Dict[str, Any], context: Dict[str, Any], record: Dict[str, Any]
    ) -> Dict[str, Any]:
        training = self.training
        settings = _settings(payload)
        harness = harness_root()
        run_dir, attempt_dir, _ = _dirs(context)
        run_id, attempt = context["run_id"], int(context["attempt"])
        _, job = self._find_job(run_dir, attempt_dir)
        job_id = record["job_id"]
        dashboard = record.get("dashboard") or _dashboard(settings)
        timeout = float(settings.get("query_timeout_s", 30))
        info = _job_info(dashboard, job_id, timeout)
        entrypoint = str(info.get("entrypoint") or "")
        if record.get("marker") and record["marker"] not in entrypoint:
            raise BackendFailure(
                "job_mismatch",
                f"relax_train: Ray job {job_id} does not carry this run's marker {record['marker']}; refusing to adopt it",
            )
        native_status = str(info.get("status") or "").upper()
        job_status = RAY_STATUS.get(native_status, "unknown")
        exp_home = Path(record["exp_home"])
        checkpoint, iterations = self._checkpoint(exp_home, job_id)
        launcher = job["native"]["launcher"]
        if launcher.get("supports_episode_dir"):
            sink, attribution = exp_home / "episodes" / "train.jsonl", "run_episode_dir"
        else:
            sink, attribution = (
                harness / "artifacts" / "episodes" / "train.jsonl",
                "shared_sink_filtered_by_task_set",
            )
        if settings.get("episode_sink"):
            sink, attribution = (
                _resolve(str(settings["episode_sink"]), harness, _workspace(payload)),
                "configured_sink",
            )
        episodes = summarize_episodes(sink, job, attribution)
        artifacts = []
        if checkpoint is not None:
            try:
                training.validate_checkpoint(checkpoint)
            except training.TrainingError as exc:
                raise BackendFailure("checkpoint_record", f"relax_train: {exc}") from exc
            artifacts.append(
                _write_artifact(
                    attempt_dir
                    / "internal"
                    / f"relax-checkpoint-{checkpoint['global_step']:07d}.json",
                    checkpoint,
                    run_dir,
                    run_id,
                    f"relax-checkpoint-{run_id}-step{checkpoint['global_step']}",
                    training.CHECKPOINT_SCHEMA,
                    "internal",
                )
            )
        progress = {
            "schema_version": training.PROGRESS_SCHEMA,
            "backend": BACKEND,
            "job_id": job_id,
            "job_status": job_status,
            "native_status": native_status,
            "global_step": checkpoint["global_step"] if checkpoint else None,
            "checkpoints": iterations,
            "episodes": episodes,
            "queried_at": _now(),
            "message": str(info.get("message") or ""),
            "exp_home": str(exp_home),
        }
        if job_status == "succeeded" and checkpoint is None:
            job_status = "failed"
            progress["message"] = (
                "native job succeeded but left no checkpoint under EXP_HOME/checkpoints; "
                + progress["message"]
            )
            progress["job_status"] = job_status
        artifacts.append(
            _write_artifact(
                attempt_dir / "internal" / "relax-progress.json",
                progress,
                run_dir,
                run_id,
                f"relax-progress-{run_id}-{attempt:04d}",
                training.PROGRESS_SCHEMA,
                "internal",
            )
        )
        return {
            "job_id": job_id,
            "job_status": job_status,
            "native_status": native_status,
            "message": progress["message"],
            "artifacts": artifacts,
            "global_step": progress["global_step"],
            "episodes": episodes,
            "native_job": {
                "backend": BACKEND,
                "job_id": job_id,
                "exp_home": str(exp_home),
                "dashboard": dashboard,
                "marker": record.get("marker"),
            },
        }

    def collect(
        self, payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
    ) -> Dict[str, Any]:
        _, _, cache = _dirs(context)
        job_id = payload.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise BackendFailure("missing_config", "relax_train: collect needs job_id")
        record = next(
            (
                r
                for r in self._submissions(cache)
                if r.get("job_id") == job_id and r["state"] == "submitted"
            ),
            None,
        )
        if record is None:
            raise BackendFailure(
                "unknown_job",
                f"relax_train: job {job_id} was not submitted by run {context['run_id']}; only this run's job is queried",
            )
        return self._collect(payload, context, record)

    def reconcile(
        self, payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
    ) -> Dict[str, Any]:
        settings = _settings(payload)
        _, _, cache = _dirs(context)
        records = self._submissions(cache)
        if not records:
            raise BackendFailure(
                "nothing_to_reconcile",
                "relax_train: this run never recorded a submission; re-execute instead",
            )
        submitted = [r for r in records if r["state"] == "submitted"]
        if submitted:
            return self._collect(payload, context, submitted[-1])
        pending = [r for r in records if r["state"] == "pending"]
        if not pending:
            raise BackendFailure(
                "not_submitted",
                "relax_train: every recorded launch was resolved as not submitted; a new attempt may submit",
                retryable=True,
            )
        record = pending[-1]
        dashboard = record.get("dashboard") or _dashboard(settings)
        status, listing = _query(
            f"{dashboard}/api/jobs/", float(settings.get("query_timeout_s", 30))
        )
        if status != 200 or not isinstance(listing, list):
            raise BackendUnknown(
                "bad_dashboard_response",
                f"relax_train: Ray dashboard job listing returned {status}",
            )
        matches = [
            j
            for j in listing
            if isinstance(j, dict)
            and record.get("marker")
            and record["marker"] in str(j.get("entrypoint") or "")
        ]
        if len(matches) > 1:
            raise BackendFailure(
                "ambiguous_jobs",
                f"relax_train: {len(matches)} Ray jobs carry marker {record['marker']}: "
                f"{[j.get('submission_id') or j.get('job_id') for j in matches]}; confirm manually",
            )
        if not matches:
            raise BackendUnknown(
                "submission_unconfirmed",
                "relax_train: no matching Ray job is visible yet; a delayed launcher may still submit. "
                "The pending record is retained; confirm the launcher and cluster state before starting a new run",
            )
        job_id = matches[0].get("submission_id") or matches[0].get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise BackendUnknown(
                "bad_dashboard_response", "relax_train: the matching Ray job has no submission id"
            )
        record.update(
            state="submitted",
            job_id=job_id,
            resolved_at=_now(),
            resolution="adopted from the dashboard by run marker",
        )
        _save_submissions(cache, records)
        return self._collect(payload, context, record)

    # --- export -----------------------------------------------------------------------------

    def export_model(
        self, payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
    ) -> Dict[str, Any]:
        training, fingerprint = self.training, self.port.fingerprint
        harness = harness_root()
        workspace = _workspace(payload)
        settings = _settings(payload)
        run_dir, attempt_dir, _ = _dirs(context)
        run_id, attempt = context["run_id"], int(context["attempt"])
        checkpoint_ref = payload.get("checkpoint")
        if (
            not isinstance(checkpoint_ref, dict)
            or checkpoint_ref.get("schema_version") != training.CHECKPOINT_SCHEMA
        ):
            raise BackendFailure(
                "bad_input",
                f"relax_train: export_model needs a {training.CHECKPOINT_SCHEMA} artifact reference",
            )
        manifest_path = _resolve(str(checkpoint_ref.get("uri", "")), run_dir)
        if not manifest_path.is_file() or not manifest_path.resolve().is_relative_to(
            run_dir.resolve()
        ):
            raise BackendFailure(
                "bad_input", "relax_train: checkpoint manifest must be a file of this run"
            )
        if _sha256(manifest_path) != checkpoint_ref.get("sha256"):
            raise BackendFailure(
                "input_hash_mismatch",
                "relax_train: checkpoint manifest changed since it was referenced",
            )
        try:
            checkpoint = training.validate_checkpoint(
                json.loads(manifest_path.read_text(encoding="utf-8"))
            )
        except (ValueError, training.TrainingError) as exc:
            raise BackendFailure("bad_input", f"relax_train: {exc}") from exc
        source_root = Path(checkpoint["path"])
        if not source_root.is_dir():
            raise BackendFailure(
                "checkpoint_missing", f"relax_train: checkpoint directory is gone: {source_root}"
            )
        current = _listing(source_root)
        if fingerprint([[s["path"], s["sha256"]] for s in current]) != checkpoint["shards_hash"]:
            raise BackendFailure(
                "checkpoint_changed",
                "relax_train: checkpoint shards differ from the recorded hashes; refusing to export altered weights",
            )
        export = settings.get("export")
        if not isinstance(export, dict):
            raise BackendFailure(
                "missing_config",
                "relax_train: config.export {command, destination, base_model} is required",
            )
        command = export.get("command")
        if command not in KNOWN_EXPORTS:
            raise BackendFailure(
                "unsupported_command",
                f"relax_train: export command {command!r} is not a native harness exporter; known: {sorted(KNOWN_EXPORTS)}",
            )
        required_format, output_format, argv_tail = KNOWN_EXPORTS[command]
        if checkpoint["format"] != required_format:
            if checkpoint["format"] == "megatron-dist":
                raise BackendFailure(
                    "unsupported_format",
                    "relax_train: Megatron distributed checkpoints are converted by the Relax engine's own tool in "
                    "trainer/Relax; the designated Relax source is not imported here, so no converter is claimed",
                )
            raise BackendFailure(
                "unsupported_format",
                f"relax_train: {command} converts {required_format} checkpoints, this one is {checkpoint['format']}",
            )
        destination_text = export.get("destination")
        if not isinstance(destination_text, str) or not destination_text:
            raise BackendFailure(
                "missing_config", "relax_train: config.export.destination is required"
            )
        destination = _resolve(destination_text, workspace)
        if destination.exists():
            raise BackendFailure(
                "destination_exists",
                f"relax_train: export destination already exists: {destination}; exports never overwrite",
            )
        base_text = export.get("base_model")
        if not isinstance(base_text, str) or not base_text:
            raise BackendFailure(
                "missing_config",
                "relax_train: config.export.base_model (HF directory with tokenizer and template) is required",
            )
        base = _resolve(base_text, workspace)
        if not base.is_dir():
            raise BackendFailure(
                "base_model_unreachable", f"relax_train: base model directory not found: {base}"
            )
        tokenizer_files = [
            (name, _sha256(base / name)) for name in TOKENIZER_FILES if (base / name).is_file()
        ]
        if not any(
            name in {"tokenizer.json", "tokenizer_config.json"} for name, _ in tokenizer_files
        ):
            raise BackendFailure(
                "base_model_incomplete",
                f"relax_train: {base} has no tokenizer.json/tokenizer_config.json",
            )
        template_hash = None
        if (base / "chat_template.json").is_file():
            template_hash = _sha256(base / "chat_template.json")
        elif (base / "tokenizer_config.json").is_file():
            template = json.loads((base / "tokenizer_config.json").read_text(encoding="utf-8")).get(
                "chat_template"
            )
            if isinstance(template, str) and template:
                template_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()
        if template_hash is None:
            raise BackendFailure(
                "template_missing",
                f"relax_train: {base} carries no chat template (chat_template.json or tokenizer_config.chat_template)",
            )
        base_files = tokenizer_files + (
            [("config.json", _sha256(base / "config.json"))]
            if (base / "config.json").is_file()
            else []
        )
        source = (
            source_root / checkpoint["weights_dir"]
            if checkpoint.get("weights_dir")
            else source_root
        )
        argv = [sys.executable, *argv_tail, str(source), str(destination)]
        for script in argv_tail:
            if not (harness / script).is_file():
                raise BackendFailure(
                    "native_tool_missing", f"relax_train: native exporter missing: {script}"
                )
        timeout = float(settings.get("export_timeout_s", 3600))
        try:
            process = subprocess.run(
                argv, cwd=str(harness), capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired as exc:
            _log(attempt_dir, "relax-export", exc.stdout, exc.stderr)
            raise BackendUnknown(
                "export_timeout",
                f"relax_train: native exporter did not finish within {timeout}s; inspect {destination}",
            )
        _log(attempt_dir, "relax-export", process.stdout, process.stderr)
        if process.returncode != 0:
            raise BackendFailure(
                "native_export_failed",
                f"relax_train: {argv_tail[0]} exited {process.returncode}: {(process.stderr or '').strip()[-800:]}",
            )
        if not destination.is_dir():
            raise BackendFailure(
                "native_export_failed",
                f"relax_train: exporter exited 0 but produced no directory at {destination}",
            )
        weights = _listing(destination)
        if not weights:
            raise BackendFailure(
                "native_export_failed",
                f"relax_train: exporter produced an empty directory at {destination}",
            )
        native_output: Any = None
        try:
            native_output = json.loads((process.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            native_output = (process.stdout or "").strip()[-400:] or None
        bindings = payload.get("bindings") or {}
        engine = (
            bindings.get("engine")
            if isinstance(bindings.get("engine"), dict)
            else {"id": None, "note": "engine not bound in this run"}
        )
        config_refs = {
            role: {
                k: (bindings.get(role) or {}).get(k)
                for k in (
                    "id",
                    "version",
                    "source_revision",
                    "adaptor_hash",
                    "config_hash",
                    "assets_hash",
                )
            }
            for role in ("trainer", "training_harness", "reward", "patient", "policy_model")
            if isinstance(bindings.get(role), dict)
        }
        harness_revision = _git(harness, "rev-parse", "HEAD") or "unknown"
        relative_argv = ["{python}", *argv_tail, str(source), str(destination)]
        record = {
            "schema_version": training.MODEL_EXPORT_SCHEMA,
            "export_id": f"relax-export-{run_id}-{attempt:04d}",
            "backend": BACKEND,
            "checkpoint": checkpoint_ref,
            "global_step": checkpoint["global_step"],
            "format": output_format,
            "destination": str(destination),
            "weights": weights,
            "export_revision": fingerprint(
                {
                    "command": relative_argv,
                    "checkpoint_sha256": checkpoint_ref["sha256"],
                    "weights": [[w["path"], w["sha256"]] for w in weights],
                    "harness_revision": harness_revision,
                }
            ),
            "tokenizer_revision": fingerprint(tokenizer_files),
            "template_hash": template_hash,
            "base_model": {
                "path": str(base),
                "files_hash": fingerprint(base_files),
                "files": base_files,
            },
            "engine": engine,
            "config_refs": config_refs,
            "native_command": relative_argv,
            "native_output": native_output,
            "exported_at": _now(),
            "note": "model export only: no endpoint, no service check; a deployment must verify a candidate service before counselor.model/v1 exists",
        }
        try:
            training.validate_model_export(record)
        except training.TrainingError as exc:
            raise BackendFailure("export_record", f"relax_train: {exc}") from exc
        artifact = _write_artifact(
            attempt_dir / "internal" / "relax-model-export.json",
            record,
            run_dir,
            run_id,
            record["export_id"],
            training.MODEL_EXPORT_SCHEMA,
            "internal",
        )
        return {
            "artifacts": [artifact],
            "format": output_format,
            "destination": str(destination),
            "weights": len(weights),
            "global_step": checkpoint["global_step"],
        }


def operations(port: WorkspacePort) -> Dict[str, Handler]:
    """``relax_train`` handlers by operation name, for the workspace adaptor's dispatcher."""
    return RelaxTrainBackend(port).operations()
