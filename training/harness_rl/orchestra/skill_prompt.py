"""Compact original candidates and ID:name output contract, identical to S3."""

from harness_rl.orchestra.schemas import SchemaError


def require_unique_anchor(system: str, anchor: str) -> int:
    """Locate one required template anchor; reject silent or repeated patches."""
    count = system.count(anchor)
    if count != 1:
        raise SchemaError(f"template anchor {anchor!r} must occur once; found {count}")
    return system.index(anchor)


def compact_skill_system(system: str, candidates: list[dict]) -> str:
    section = (
        "【参考技能列表】\n以下为本场全部原始候选技能（ID｜流派｜名称）。"
        "数字 ID 仅在所属流派与本场候选内解释。\n"
        + "\n".join(f"- {c['skill_id']}｜{c['sect']}｜{c['skill_name']}" for c in candidates)
        + "\n---\n\n"
    )
    a = require_unique_anchor(system, "【参考技能列表】")
    b = require_unique_anchor(system, "【会话结束规则】")
    if b <= a:
        raise SchemaError("template anchors must place skill list before ending rules")
    result = system[:a] + section + system[b:]
    # Optional legacy wording aliases: current ID:name templates already omit
    # these phrases. Only structural section anchors are required and unique.
    for old, new in [
        ("skill_id:skill_description", "skill_id:skill_name"),
        ("完整技能描述", "技能名称"),
        ("完整描述", "技能名称"),
        ("ID 与描述", "ID 与名称"),
        ("skill 描述", "skill 名称"),
        ("本场流派、meta-skill 和当前对话", "本场流派和当前对话"),
    ]:
        result = result.replace(old, new)
    return result
