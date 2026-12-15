"""Deterministic validation of session-scoped PsychEval ID:name declarations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SkillValidation:
    valid: float
    resolved: list[dict[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class SessionSkillValidator:
    """Compile once per session. Broken candidate data is a configuration error.

    Names are exact after trimming outer whitespace. ID alone is never enough.
    Repeated equivalent entries under different meta groups are harmless.
    """

    def __init__(self, candidates: list[dict], modality: str):
        if not candidates or not modality:
            raise ValueError("session skills require nonempty candidates and modality")
        self.index: dict[tuple[str, str], dict[str, str]] = {}
        for c in candidates:
            values = {
                k: str(c.get(k) or "").strip()
                for k in ("skill_id", "skill_name", "sect", "skill_description")
            }
            if not all(values.values()) or not re.fullmatch(r"[0-9]+", values["skill_id"]):
                raise ValueError("session skill candidate lacks ID/name/sect/description")
            if values["sect"] != modality:
                raise ValueError("session skill candidate sect differs from modality")
            key = (values["skill_id"], values["skill_name"])
            if key in self.index and any(self.index[key][k] != v for k, v in values.items()):
                raise ValueError(f"ambiguous session skill ID:name: {key!r}")
            if key in self.index:
                continue
            values.update(
                {k: str(c[k]) for k in ("when_to_use", "trigger", "meta_skill") if c.get(k)}
            )
            self.index[key] = values

    def validate(self, refs: list[str]) -> SkillValidation:
        errors: list[str] = []
        resolved: list[dict[str, str]] = []
        if not 1 <= len(refs) <= 2:
            errors.append("skill_count_outside_1_2")
        seen: set[tuple[str, str]] = set()
        for i, ref in enumerate(refs):
            match = re.fullmatch(r"\s*([0-9]+)\s*[:：]\s*(\S.*?)\s*", ref, re.S)
            if not match:
                errors.append(f"skill_{i}:expected_id_name")
                continue
            key = (match[1], match[2].strip())
            if key in seen:
                errors.append(f"skill_{i}:duplicate")
                continue
            seen.add(key)
            candidate = self.index.get(key)
            if candidate is None:
                errors.append(f"skill_{i}:id_name_not_in_session")
                continue
            resolved.append(dict(candidate))
        # Identity failures contribute zero per declared item. Structural
        # violations invalidate the whole declaration, preventing stacking.
        structural_error = not 1 <= len(refs) <= 2 or any(
            error.endswith(":duplicate") for error in errors
        )
        valid = 0.0 if structural_error else len(resolved) / len(refs)
        return SkillValidation(valid=valid, resolved=resolved, errors=errors)
