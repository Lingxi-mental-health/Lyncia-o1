"""Original, session-scoped PsychEval skills; no global CBT mapping."""

import re


class SkillRepairError(ValueError):
    pass


def session_candidates(session, therapy):
    out, seen = [], set()
    for group in session.get("suggest_skills", []):
        for item in group.get("micro_skills", group.get("atomic_skills", [])):
            row = {
                k: str(item.get(k, "")).strip()
                for k in ("skill_id", "skill_name", "skill_description", "when_to_use", "trigger")
            }
            row.update(
                sect=str(item.get("sect", group.get("sect", therapy))),
                meta_skill=str(group.get("meta_skill", "")),
            )
            if not row["skill_id"] or not row["skill_description"] or not row["meta_skill"]:
                raise SkillRepairError("incomplete_candidate")
            key = tuple(row.items())
            if key not in seen:
                out.append(row)
                seen.add(key)
    if not out:
        raise SkillRepairError("empty_candidates")
    return out


def canonical_skill(raw, candidates):
    """Resolve only exact original IDs or exact names/descriptions, never fuzzy.

    Caller checks that raw came from the aligned source turn. Descriptions
    attached to valid IDs can be abbreviated in source dialogues; normalize
    those to the full candidate description. Ambiguous IDs are quarantined.
    """
    refs = re.split(r"[;；]\s*(?=\d+\s*[:：])", raw.strip())
    if not re.match(r"^\d+\s*[:：]", raw.strip()):
        refs = re.split(r"[;；]", raw.strip())
    resolved = []
    for ref in refs:
        ref = ref.strip()
        match = re.fullmatch(r"(\d+)\s*[:：](.+)", ref, re.S)
        if match:
            sid, desc = match.groups()
            options = [c for c in candidates if c["skill_id"] == sid]
            # An exact description of a different ID contradicts the ID.
            other = [
                c
                for c in candidates
                if desc.strip() in (c["skill_name"], c["skill_description"])
                and c["skill_id"] != sid
            ]
            if other and not any(
                desc.strip() in (c["skill_name"], c["skill_description"]) for c in options
            ):
                raise SkillRepairError("id_description_conflict")
        elif ref.isdigit():
            options = [c for c in candidates if c["skill_id"] == ref]
        else:
            options = [c for c in candidates if ref in (c["skill_name"], c["skill_description"])]
        identities = {(c["sect"], c["skill_id"], c["skill_description"]) for c in options}
        if not identities:
            raise SkillRepairError("skill_not_in_session_candidates")
        if len(identities) != 1:
            raise SkillRepairError("ambiguous_candidate_identity")
        _, sid, desc = next(iter(identities))
        value = f"{sid}:{desc}"
        if value not in resolved:
            resolved.append(value)
    if not 1 <= len(resolved) <= 2:
        raise SkillRepairError("skill_count_outside_1_2")
    return "; ".join(resolved)
