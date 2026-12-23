"""Typed deployment settings and a machine-readable registry.

Loading is explicit: importing contracts never validates a host's deployment.
Only registered non-secret options are exposed in reproducibility snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from types import MappingProxyType
from typing import Any, Mapping
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Setting:
    name: str
    kind: str
    default: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()

    def parse(self, raw: str) -> Any:
        """Parse and validate one value; errors name the option, never its value."""
        try:
            if self.kind == "bool":
                if raw not in ("0", "1"):
                    raise ValueError("expected 0 or 1")
                return raw == "1"
            if self.kind == "urls":
                urls = tuple(part.strip().rstrip("/") for part in raw.split(",") if part.strip())
                for url in urls:
                    parsed = urlsplit(url)
                    if (
                        parsed.scheme not in ("http", "https")
                        or not parsed.hostname
                        or parsed.username
                        or parsed.password
                        or parsed.query
                        or parsed.fragment
                    ):
                        raise ValueError(
                            "expected HTTP(S) base endpoints without credentials, query or fragment"
                        )
                return urls
            value: Any
            if self.kind in ("int", "float"):
                try:
                    value = int(raw) if self.kind == "int" else float(raw)
                except (ValueError, TypeError) as exc:
                    expected = "an integer" if self.kind == "int" else "a finite number"
                    raise ValueError(f"expected {expected}") from exc
            else:
                value = raw
            if isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise ValueError("expected a finite number")
                if self.minimum is not None and value < self.minimum:
                    raise ValueError(f"must be >= {self.minimum}")
                if self.maximum is not None and value > self.maximum:
                    raise ValueError(f"must be <= {self.maximum}")
            if self.choices and value not in self.choices:
                raise ValueError("unsupported choice")
            return value
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


REGISTRY = (
    Setting(
        "HARNESS_REWARD_MODE",
        "str",
        "legacy",
        choices=("legacy", "rank_rubric", "consistency_rubric", "r16_v5"),
    ),
    Setting("HARNESS_RUBRICS", "str", "v1", choices=("v1", "v2", "v3", "v4")),
    Setting("HARNESS_RISK_REQUIRED", "bool", "0"),
    Setting("HARNESS_R18", "bool", "0"),
    Setting("HARNESS_R19", "bool", "0"),
    Setting("HARNESS_R19_FORMAL_TURNS", "bool", "0"),
    Setting("HARNESS_R19_DIFFICULTY", "bool", "0"),
    Setting("HARNESS_R19_JOURNAL", "str", ""),
    Setting("HARNESS_R19_CONFIG", "str", ""),
    Setting("HARNESS_R19_RESUME_UPDATE", "str", ""),
    Setting("HARNESS_R19_INITIAL_STEP", "str", ""),
    Setting("HARNESS_R16_RUBRICS", "str", "v5", choices=("v5", "v6", "v7")),
    Setting("HARNESS_R19_PROFILE", "str", ""),
    Setting("HARNESS_R19_STATE_ROOT", "str", ""),
    Setting("HARNESS_R19_LEDGER", "str", ""),
    Setting("HARNESS_C7", "bool", "0"),
    Setting("HARNESS_JUDGE_JSON_POLICY", "str", "single", choices=("single", "regenerate-v1")),
    Setting("HARNESS_JUDGE_JSON_REGENERATIONS", "int", "3", 0, 3),
    Setting("HARNESS_TERMINATION", "bool", "0"),
    Setting("HARNESS_MAX_TURNS", "int", "8", 1),
    Setting("HARNESS_MAX_TOKENS", "int", "512", 1),
    Setting("HARNESS_JUDGE_WORKERS", "int", "8", 1),
    Setting("HARNESS_CONTEXT_LIMIT", "int", "65536", 1),
    Setting("HARNESS_TERM_BONUS", "float", "0.5", 0),
    Setting("HARNESS_TERM_CAP_PENALTY", "float", "0.3", 0),
    Setting("HARNESS_TERM_TIME_START", "float", "35", 0),
    Setting("HARNESS_TERM_TIME_LAMBDA", "float", "0.5", 0, 1),
    Setting("HARNESS_PATIENT_TIMEOUT", "float", "180", 0.001),
    Setting("HARNESS_PATIENT_MAX_RETRIES", "int", "16", 0),
    Setting("HARNESS_PATIENT_RETRY_SLEEP", "float", "1", 0),
    Setting("HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS", "int", "384", 1),
    Setting("HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES", "int", "0", 0),
    Setting("HARNESS_EMOTION_EXTRACTOR_MODE", "str", "shared", choices=("shared", "dedicated")),
    Setting("HARNESS_PATIENT_ENDPOINTS", "urls", ""),
    Setting("HARNESS_PATIENT_FACTORY", "str", ""),
    Setting("HARNESS_PATIENT_SOURCE_ROOT", "str", ""),
    Setting("HARNESS_PATIENT_SOURCE_SHA256", "str", ""),
    Setting("HARNESS_PATIENT_CONFIG", "str", "{}"),
    Setting("HARNESS_PATIENT_ENGINE", "str", "default", choices=("default", "v2_tuned")),
    Setting("HARNESS_V2_PROFILE_LIBRARY", "str", ""),
    Setting("HARNESS_JUDGE_ENDPOINTS", "urls", ""),
    Setting("HARNESS_EMOTION_EXTRACTOR_ENDPOINTS", "urls", ""),
)
_BY_NAME = {item.name: item for item in REGISTRY}


def read_setting(name: str, environ: Mapping[str, str] | None = None) -> Any:
    """Read one setting without validating unrelated optional integrations."""
    source = os.environ if environ is None else environ
    item = _BY_NAME[name]
    return item.parse(source.get(name, item.default))


@dataclass(frozen=True)
class Settings:
    values: Mapping[str, Any]

    def get(self, name: str) -> Any:
        return self.values[name]

    def snapshot(self) -> dict[str, Any]:
        """Return only the public registered options, never arbitrary environment."""
        return dict(self.values)

    def validate_episode(self) -> None:
        """Reject unsupported combinations before patient or policy side effects."""
        mode = self.get("HARNESS_REWARD_MODE")
        if (self.get("HARNESS_R16_RUBRICS") == "v7") != self.get("HARNESS_R19"):
            raise ValueError("R19 and v7 must be enabled together")
        if self.get("HARNESS_R19"):
            if not self.get("HARNESS_R18") or self.get("HARNESS_C7"):
                raise ValueError("R19 requires R18 state routing and excludes C7")
            if not self.get("HARNESS_R19_PROFILE") or not self.get("HARNESS_R19_LEDGER"):
                raise ValueError("R19 requires explicit profile and restricted ledger paths")
        if self.get("HARNESS_C7") and not self.get("HARNESS_R18"):
            raise ValueError("HARNESS_C7=1 requires HARNESS_R18=1")
        if self.get("HARNESS_R18") and mode != "r16_v5":
            raise ValueError("HARNESS_R18=1 requires HARNESS_REWARD_MODE=r16_v5")
        if self.get("HARNESS_PATIENT_ENGINE") == "v2_tuned" and not self.get(
            "HARNESS_V2_PROFILE_LIBRARY"
        ):
            raise ValueError("HARNESS_PATIENT_ENGINE=v2_tuned requires HARNESS_V2_PROFILE_LIBRARY")
        if mode == "r16_v5" and not self.get("HARNESS_RISK_REQUIRED"):
            raise ValueError("HARNESS_RISK_REQUIRED=1 is required by r16_v5")
        if (
            self.get("HARNESS_TERMINATION")
            and mode in ("rank_rubric", "consistency_rubric")
            and self.get("HARNESS_RUBRICS") not in ("v3", "v4")
        ):
            raise ValueError("HARNESS_TERMINATION requires HARNESS_RUBRICS=v3 or v4")


def read_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Snapshot registered options once at a run boundary."""
    return Settings(
        MappingProxyType({item.name: read_setting(item.name, environ) for item in REGISTRY})
    )
