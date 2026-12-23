"""Offline C6 input preparation and fail-closed deployment verification."""

import hashlib
import json
from pathlib import Path

from harness_rl import config
from harness_rl.data.course_states import load_state
from harness_rl.r18_history import VERSION, apply_frozen_history, digest, prepare_history


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def input_contract(tokenizer_path, input_limit):
    root = config.REPO_ROOT
    names = [
        "harness_rl/r18_inputs.py",
        "harness_rl/schema/risk.py",
        "harness_rl/schema/curriculum.py",
        "harness_rl/schema/assets.py",
        "harness_rl/orchestra/renderer.py",
        "harness_rl/orchestra/skill_prompt.py",
        "harness_rl/agent/episode.py",
        "harness_rl/env/outer_harness.py",
        "harness_rl/reward/r16_judge.py",
        "harness_rl/reward/r16.py",
    ]
    files = {name: sha(root / name) for name in names}
    files.update(
        {
            str(p.relative_to(root)): sha(p)
            for p in sorted((root / "prompts/counsel").rglob("*"))
            if p.is_file()
        }
    )
    tok = Path(tokenizer_path)
    tokenizer_files = {
        p.name: sha(p)
        for p in tok.iterdir()
        if p.is_file()
        and (
            p.name.startswith(("tokenizer", "chat_template", "special_tokens", "added_tokens"))
            or p.name in ("vocab.json", "merges.txt")
        )
    }
    if not tokenizer_files:
        raise ValueError("Missing tokenizer files for C6 input audit")
    return dict(
        version=VERSION,
        files=files,
        tokenizer_files=tokenizer_files,
        input_limit=int(input_limit),
        context_limit=65536,
        max_turns=45,
        generation_budget=20480,
        risk_required=True,
        reward_mode="r16_v5",
        stage="C6",
    )


def prepare(input_path, output, tokenizer_path, input_limit=32768):
    # Exact C6 system + opener, including all history, profile, goals and skills.
    from transformers import AutoTokenizer
    from harness_rl.orchestra.renderer import RenderOptions, render_counselor_system
    from harness_rl.orchestra.skill_prompt import compact_skill_system
    from harness_rl.env.outer_harness import OuterHarness, HarnessBlockV1
    from harness_rl.agent.r16_context import token_length

    render_options = RenderOptions(risk_required=True, reward_mode="r16_v5", curriculum_stage=6)
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path), trust_remote_code=True, local_files_only=True
    )
    if not tokenizer.chat_template:
        tokenizer.chat_template = json.loads(
            (Path(tokenizer_path) / "chat_template.json").read_text()
        )["chat_template"]
    contract = input_contract(tokenizer_path, input_limit)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    prepared, cached, excluded, cases = [], {}, 0, set()
    for row in rows(input_path):
        ref = row["metadata"]["state_ref"]
        state = load_state(ref)
        if state.session_index == 1:
            if state.history_list:
                raise ValueError("First session has unexpected history")
            excluded += 1
            continue
        if ref not in cached:
            snapshot = prepare_history(state)
            path = output / (hashlib.sha256(ref.encode()).hexdigest() + ".json")
            path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
            system = compact_skill_system(
                render_counselor_system(state, max_turns=45, options=render_options),
                state.suggested_skills,
            )
            messages = OuterHarness.system_messages_v1(
                HarnessBlockV1(state=state, system_text=system)
            )
            messages.append({"role": "user", "content": f"这是第{state.session_index}次会话"})
            size = token_length(
                tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            )
            if (
                size >= input_limit
                or size + contract["generation_budget"] >= contract["context_limit"]
            ):
                raise ValueError(f"C6 full initial input too long: {ref}: {size}")
            cached[ref] = dict(
                path=str(path),
                sha256=sha(path),
                source_sha256=sha(config.REPO_ROOT / "artifacts" / ref),
                input_tokens=size,
                messages_sha256=digest(messages),
            )
        info = cached[ref]
        cases.add(state.case_id)
        prepared.append(
            {
                **row,
                "metadata": {
                    **row["metadata"],
                    "r18_history_ref": info["path"],
                    "r18_history_sha256": info["sha256"],
                },
            }
        )
    if not prepared:
        raise ValueError("No eligible C6 inputs")
    target = output / "prompts.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prepared))
    sizes = sorted(v["input_tokens"] for v in cached.values())
    manifest = dict(
        version=VERSION,
        input_sha256=sha(input_path),
        prompts_sha256=sha(target),
        rows=len(prepared),
        unique_states=len(cached),
        excluded_first_session=excluded,
        case_ids=sorted(cases),
        source_repeats_preserved=True,
        model_calls=0,
        input_contract=contract,
        states=cached,
        input_tokens=dict(
            min=min(sizes),
            max=max(sizes),
            mean=sum(sizes) / len(sizes),
            p95=sizes[int(0.95 * (len(sizes) - 1))],
        ),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {k: v for k, v in manifest.items() if k not in ("states", "input_contract", "case_ids")}


def validate(input_path, prepared_path, tokenizer_path, input_limit=32768):
    target = Path(prepared_path)
    manifest = json.loads((target.parent / "manifest.json").read_text())
    if (
        manifest["version"] != VERSION
        or manifest["input_sha256"] != sha(input_path)
        or manifest["prompts_sha256"] != sha(target)
    ):
        raise ValueError("C6 manifest/input hash mismatch")
    if manifest["input_contract"] != input_contract(tokenizer_path, input_limit):
        raise ValueError("C6 input rendering/tokenizer contract changed; rebuild snapshots")
    original = rows(input_path)
    actual = rows(target)
    expected, states, cases = [], {}, set()
    for row in original:
        ref = row["metadata"]["state_ref"]
        if ref not in states:
            states[ref] = load_state(ref)
        state = states[ref]
        if state.session_index == 1:
            if state.history_list:
                raise ValueError("Unexpected first-session history")
            continue
        expected.append(row)
    stripped = []
    checked = set()
    for row in actual:
        meta = dict(row["metadata"])
        ref = meta["state_ref"]
        source = states[ref]
        cases.add(source.case_id)
        if ref not in checked:
            info = manifest["states"][ref]
            if (
                info["source_sha256"] != sha(config.REPO_ROOT / "artifacts" / ref)
                or info["path"] != meta["r18_history_ref"]
                or info["sha256"] != meta["r18_history_sha256"]
            ):
                raise ValueError("C6 source/snapshot binding changed")
            apply_frozen_history(source, meta)
            if not 0 < info["input_tokens"] < input_limit or info["input_tokens"] + 20480 >= 65536:
                raise ValueError("C6 input token budget invalid")
            checked.add(ref)
        else:
            info = manifest["states"][ref]
            if (
                meta["r18_history_ref"] != info["path"]
                or meta["r18_history_sha256"] != info["sha256"]
            ):
                raise ValueError("Repeated C6 row has inconsistent snapshot")
        del meta["r18_history_ref"]
        del meta["r18_history_sha256"]
        stripped.append({**row, "metadata": meta})
    if stripped != expected or not actual or set(manifest["states"]) != checked:
        raise ValueError("C6 split/order/repeated-row preservation failed")
    if manifest["rows"] != len(actual) or manifest["unique_states"] != len(checked):
        raise ValueError("C6 manifest count mismatch")
    return cases
