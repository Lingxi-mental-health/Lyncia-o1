"""Offline release checks. No Ray cluster, GPU or external model calls."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

if not (Path(__file__).resolve().parents[1] / "rubrics").exists():
    pytest.skip("requires the external training/rubrics bundle", allow_module_level=True)

from harness_rl import r19_train as train
from harness_rl.data.course_states import CourseState
from harness_rl.r18_history import prepare_history
from harness_rl.r19_local import prepare
from harness_rl.reward.rubrics.v6 import benchmark_metrics, load_metric_index
from harness_rl.reward.v6_cloud import judge_base_url

ROOT = train.ROOT


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj) + "\n")
    return path


@pytest.fixture
def paths(tmp_path):
    """Minimal synthetic files for validation, not a runnable training corpus."""
    paths = {key: str(tmp_path / key) for key in train.DEPLOYMENT_KEYS}
    for key, path in paths.items():
        if key not in ("output_root", "engine_root") and not key.endswith("_data"):
            Path(path).mkdir()
    write(tmp_path / "psycheval_data/cbt/1.json", {})
    for n in (1, 2):
        state = CourseState("cbt_1", "cbt", n)
        if n == 2:
            state.history_list = [
                dict(
                    session_summary_abstract="讨论睡眠与作息。",
                    homework=[],
                    next_session_plan=dict(next_session_stage=state.stage, next_session_focus=[]),
                )
            ]
        ref = f"cbt_1/s{n}.json"
        write(tmp_path / "state_root" / ref, state.to_dict())
        meta = dict(state_ref=ref)
        if n == 2:
            history = write(tmp_path / "history.json", prepare_history(state))
            meta.update(
                r18_history_ref=str(history),
                r18_history_sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
            )
        for split in ("train_data", "eval_data"):
            key = ("c6_" if n == 2 else "") + split
            write(
                Path(paths[key]), dict(messages=[dict(role="user", content="你好")], metadata=meta)
            )
    ckpt = tmp_path / "sft_checkpoint"
    (ckpt / "iter_0000335").mkdir()
    (ckpt / "latest_checkpointed_iteration.txt").write_text("335")
    return paths


def test_stages_and_original_lock():
    cfg = train.load_config()
    assert sum(cfg["updates"].values()) == 850
    for i, count in enumerate([50, 100, 100, 200, 200, 200], 1):
        previous = Path(cfg["deployment"]["output_root"]) / f"C{i - 1}/checkpoints"
        env = train.stage_environment(cfg, f"C{i}", load=str(previous) if i > 1 else None)
        assert int(env["NUM_ROLLOUT"]) == count
        assert env["HARNESS_R19_DR_TULU"] == ("after-100" if i == 6 else "0")
        assert env["R16_CUDA_GRAPH_REQUIRED"] == "1"
    with pytest.raises(ValueError, match="original receipts"):
        train.check_launch(cfg, train.stage_environment(cfg, "C1"))


def test_local_config(paths, tmp_path):
    cfg = prepare(paths)
    assert cfg["data_sha256"] != train.load_config()["data_sha256"]
    assert train.load_config(write(tmp_path / "local.json", cfg)) == cfg
    with pytest.raises(ValueError, match="preceding"):
        train.stage_environment(cfg, "C2", load=str(tmp_path / "wrong"))
    (tmp_path / "history.json").write_text("{}")
    with pytest.raises(ValueError, match="invalid training input"):
        prepare(paths)


@pytest.mark.parametrize("content", ["", "{", '{"messages": [],"metadata":{}}'])
def test_bad_inputs(paths, content):
    Path(paths["train_data"]).write_text(content)
    with pytest.raises(ValueError):
        prepare(paths)


def test_metrics():
    rows = load_metric_index()
    assert len(rows) == 242
    assert all(set(row) == {"id", "metric", "benchmark"} for row in rows)
    r = rows[0]
    out = benchmark_metrics([dict(r, source_id=r["id"], score=0.5)])
    assert 0.5 in out.values()


def test_endpoint(tmp_path, monkeypatch):
    p = tmp_path / "judge.env"
    monkeypatch.setenv("HARNESS_V6_ENV_FILE", str(p))
    p.write_text("QIANFAN_BASE_URL=https://example.invalid/v1/\n")
    assert judge_base_url() == "https://example.invalid/v1"
    p.write_text("QIANFAN_BASE_URL=http://example.invalid/v1\n")
    with pytest.raises(ValueError):
        judge_base_url()


def test_scripts():
    for folder in ("exp", "scripts", "bin"):
        for p in (ROOT / folder).rglob("*.sh"):
            subprocess.run(["bash", "-n", str(p)], check=True)
            for bad in (
                "--wandb-key",
                "pkill ",
                "ray stop --force",
                "sysctl -w",
                "serve shutdown",
                "--host 0.0.0.0",
                "--dashboard-host=0.0.0.0",
                "set -x",
                "${BAIDU_API_KEY",
            ):
                assert bad not in p.read_text(), p


@pytest.mark.skipif(
    not os.getenv("TEST_RELAX_DIR"), reason="set TEST_RELAX_DIR to a prepared provider"
)
def test_deployment(paths, tmp_path, monkeypatch):
    paths["engine_root"] = os.environ["TEST_RELAX_DIR"]
    cfg = prepare(paths)
    config = write(tmp_path / "recipe.json", cfg)
    secret = "test-only-secret-marker"
    env_file = tmp_path / "judge.env"
    env_file.write_text(
        "DEEPSEEK_4_1_FLASH_MODEL_NAME=deepseek-v4.1-flash\nBAIDU_API_KEY=" + secret
    )
    monkeypatch.setenv("HARNESS_V6_ENV_FILE", str(env_file))
    monkeypatch.setenv("HARNESS_V6_QUOTA_HOSTS", os.uname().nodename)
    monkeypatch.setenv("HARNESS_V6_QUOTA_DIR", str(tmp_path))
    monkeypatch.setenv("HARNESS_PATIENT_ENDPOINTS", "http://127.0.0.1:8000/v1")
    command = [
        sys.executable,
        "-m",
        "harness_rl.r19_train",
        "--config",
        str(config),
        "--check-launch",
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert secret not in result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "deployment_checked"
    # Exercise Python -> shell -> submission argument construction without contacting Ray.
    tools = tmp_path / "environment_prefix/bin"
    tools.mkdir()
    for name in ("python", "python3"):
        wrapper = tools / name
        wrapper.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n')
        wrapper.chmod(0o700)
    ray = tools / "ray"
    ray.write_text("""#!/bin/bash
case "$1 $2" in
    "status "|"job list") exit 0 ;;
    "list nodes") echo '[{"state":"ALIVE","node_ip":"127.0.0.1","resources_total":{"GPU":8}}]' ;;
    "job submit") printf '%s\\0' "$@" > "$TEST_RAY_ARGS" ;;
    *) exit 12 ;;
esac
""")
    ray.chmod(0o700)
    args_file = tmp_path / "args"
    launch_env = {
        "PATH": f"{tools}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "TEST_RAY_ARGS": str(args_file),
        "WANDB_API_KEY": secret,
        "WANDB_ENTITY": "dummy",
        "BAIDU_API_KEY": secret,
        **{
            key: os.environ[key]
            for key in (
                "HARNESS_V6_ENV_FILE",
                "HARNESS_V6_QUOTA_HOSTS",
                "HARNESS_V6_QUOTA_DIR",
                "HARNESS_PATIENT_ENDPOINTS",
            )
        },
    }
    result = subprocess.run(
        [*command[:-1], "--launch"], cwd=ROOT, env=launch_env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    args = args_file.read_text()
    assert secret not in args + result.stdout + result.stderr
    runtime = next(s for s in args.split("\0") if s.startswith("--runtime-env-json="))
    variables = json.loads(runtime.split("=", 1)[1])["env_vars"]
    assert variables["HARNESS_R19_CONFIG"] == str(config)
    assert "--agent-env" in args
    Path(paths["train_data"]).write_text(Path(paths["train_data"]).read_text().rstrip())
    with pytest.raises(ValueError, match="training data drift"):
        train.check_launch(cfg, train.stage_environment(cfg, "C1"))


def test_reward_and_dr_tulu_boundary(monkeypatch):
    from harness_rl.reward.r19 import Candidate, Item, Observation, aggregate_group
    from harness_rl.reward.r19_dr_tulu import enabled

    monkeypatch.setenv("HARNESS_R19_DR_TULU", "after-100")
    assert not enabled(5, 100) and not enabled(6, 99) and enabled(6, 100)
    items = {"a": Item("a", "Q1", (1, 2, 3))}
    group = [
        Candidate(
            str(i),
            "g",
            "state",
            "v",
            2,
            {"a": Observation("scored", 1 + i % 3, evidence_valid=True)},
            "pass" if i < 7 else "violation",
            1.0,
        )
        for i in range(8)
    ]
    result = aggregate_group(items, {"Q1": 1.0}, group, expected_version="v")
    assert result.valid
    assert result.rewards == pytest.approx((0.1, 0.55, 1, 0.1, 0.55, 1, 0.1, -1))
    assert not aggregate_group(items, {"Q1": 1.0}, group[:7], expected_version="v").valid


def test_retired_recipe_rejected(tmp_path):
    cfg = train.load_config()
    cfg["experiment"] = "r19_pilot"
    with pytest.raises(ValueError, match="retired"):
        train.load_config(write(tmp_path / "legacy.json", cfg))


@pytest.mark.parametrize(
    "flag", ["PILOT_FINAL_EVAL", "HARNESS_R19_TRIAL_MANIFEST", "R19_TRIAL_PHASE"]
)
def test_retired_flags_cannot_start_training(flag):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_gspo_qwen3omni_30B_A3B.sh")],
        env={"PATH": os.environ["PATH"], "COUNSELOR_LAUNCH_PROBE": "1", flag: "1"},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2 and "retired" in result.stderr


def test_two_step_acceptance_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from harness_rl import r19_acceptance as acceptance
    from harness_rl.r19_curriculum import digest
    from harness_rl.r19_recovery import journal, publish_checkpoint

    cfg = acceptance.acceptance_config()
    assert cfg["sft_iteration"] == 335
    cfg["deployment"]["output_root"] = str(tmp_path)
    write(tmp_path / "recipe.json", cfg)
    monkeypatch.setattr(acceptance, "acceptance_config", lambda stage: cfg)
    first = acceptance.phase_environment(1)
    assert first["NUM_ROLLOUT"] == "1"
    assert first["LOAD_CKPT"] == cfg["deployment"]["sft_checkpoint"]
    monkeypatch.setenv("HARNESS_R19_JOURNAL", first["HARNESS_R19_JOURNAL"])
    store = journal()
    store.write(
        "run_manifest.json", dict(stage="C1", difficulty=cfg["difficulty"], config_hash=digest(cfg))
    )
    store.write("updates/0/batch.json", {"update": 0})
    save = tmp_path / "C1/checkpoints"
    shard = write(save / "iter_0000000/shard.json", {"step": 0})
    (save / "latest_checkpointed_iteration.txt").write_text("0")
    publish_checkpoint(SimpleNamespace(save=str(save)), 0)
    second = acceptance.phase_environment(2)
    assert second["LOAD_CKPT"] == str(save)
    assert second["R16_RESUME_FULL_STATE"] == second["R16_START_ROLLOUT_ID"] == "1"
    assert second["NUM_ROLLOUT"] == "2"
    for env in (first, second):
        assert env["SAVE_INTERVAL"] == env["EVAL_INTERVAL"] == "1"
    with pytest.raises(ValueError, match="exactly two"):
        acceptance.phase_environment(3)
    shard.write_text("changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        acceptance.phase_environment(2)
