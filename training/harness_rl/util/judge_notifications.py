"""Optional, centrally elected webhook notification after workload cleanup."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import re
import time
from urllib import error, parse, request

from harness_rl.util.judge_health import atomic_json, first_json

ENABLED = "JUDGE_WEBHOOK_ENABLED"
URL = "JUDGE_WEBHOOK_URL"


def configure(env, default_file):
    """Read literal settings; process environment overrides the optional file."""
    values = {}
    path = Path(default_file)
    if path.is_file():
        for line in path.read_text().splitlines():
            # A shared dotenv may contain arbitrary unrelated settings. Never
            # execute it or parse unrelated values (which may contain secrets).
            match = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=", line)
            if not match or match.group(1) not in (ENABLED, URL):
                continue
            try:
                parts = shlex.split(line, comments=True)
            except ValueError:
                raise ValueError("Malformed webhook setting in .env") from None
            if parts and parts[0] == "export":
                parts = parts[1:]
            if not parts:
                continue
            if len(parts) != 1 or "=" not in parts[0]:
                raise ValueError("Alert settings must contain literal KEY=value lines")
            key, value = parts[0].split("=", 1)
            values[key] = value
    result = {**values, **env}
    result.setdefault(ENABLED, "0")
    if result[ENABLED] not in ("0", "1"):
        raise ValueError("JUDGE_WEBHOOK_ENABLED must be 0 or 1")
    result[URL] = result.get(URL, "").strip()
    if result[ENABLED] == "1":
        try:
            parsed = parse.urlsplit(result[URL])
            valid = (
                parsed.scheme in ("http", "https")
                and parsed.hostname
                and not parsed.username
                and not parsed.password
                and not parsed.fragment
            )
            valid = valid and not any(ch.isspace() for ch in result[URL])
            parsed.port  # Validate malformed or out-of-range ports before starting GPUs.
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(
                "Enabled webhook requires a valid HTTP(S) URL without credentials or fragment"
            )
    return result


def alert_text(payload, env):
    event = payload["event"]
    checkpoint = payload["latest_checkpoint"]
    stamp = datetime.fromtimestamp(event["timestamp"], timezone.utc).isoformat()
    channel = event.get("channel", "supervisor")
    model = (
        env.get("HARNESS_JUDGE_MODEL")
        if channel == "generic"
        else env.get("DEEPSEEK_4_1_FLASH_MODEL_NAME")
        if channel == "numeric"
        else None
    )
    missing = sorted(
        set(range(payload["expected_nodes"]))
        - {node["rank"] for node in payload["node_results"] if node["cleanup_verified"]}
    )
    run_id = env["RENDEZVOUS_ID"]
    return "\n".join(
        [
            "[C5 训练停训告警]",
            f"任务：{run_id}",
            f"时间：{stamp}",
            f"原因：{event['category']}；通道：{channel}；模型：{model or '未指定'}",
            f"HTTP：{event.get('http_status')}；错误码：{event.get('provider_code', '')}；请求次数：{event.get('attempt')}",
            f"来源节点：{event['hostname']}；request ID：{event.get('request_id', '')}",
            f"已确认清理工作负载：{payload['stopped_nodes']}/{payload['expected_nodes']}；未确认节点：{missing}",
            "平台 GPU 资源是否释放：未验证",
            f"最近 C5 checkpoint：{checkpoint['checkpoint'] + '/iter_' + format(checkpoint['iteration'], '07d') if checkpoint else '尚未保存'}（未重新校验分片）",
            f"训练目录：{payload['run_home']}",
            f"W&B：https://wandb.ai/{parse.quote(env['WANDB_ENTITY'], safe='')}/{parse.quote(env['WANDB_PROJECT'], safe='')}；搜索 {run_id}-judge-monitor（上报结果另行核实）",
        ]
    )


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def webhook_report(directory, env):
    """One POST attempt; ambiguous network outcomes are not retried/spammed."""
    from harness_rl.util.training_watchdog import TOKEN_ENV, report_payload

    directory = Path(directory)
    if env.get(ENABLED, "0") != "1":
        atomic_json(directory / "webhook_delivery.json", dict(status="disabled"))
        return
    if not first_json(directory / "webhook_claim.json", dict(timestamp=time.time())):
        return
    job_env = {**env, TOKEN_ENV: env[TOKEN_ENV].removesuffix("-webhook")}
    payload = report_payload(directory, job_env)
    deadline = time.monotonic() + 20
    while len(payload["node_results"]) < payload["expected_nodes"] and time.monotonic() < deadline:
        time.sleep(1)
        payload = report_payload(directory, job_env)
    body = {"text": alert_text(payload, job_env)}
    atomic_json(directory / "webhook_message.json", body)
    try:
        req = request.Request(
            env[URL],
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-type": "application/json"},
            method="POST",
        )
        # Do not forward the notification to a redirect destination or proxy.
        opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
        with opener.open(req, timeout=10) as response:
            status = response.status
        result = dict(
            status="http_accepted" if 200 <= status < 300 else "http_rejected", http_status=status
        )
    except error.HTTPError as exc:
        result = dict(status="http_rejected", http_status=exc.code)
    except Exception as exc:
        # Exception strings can contain the secret webhook URL; never persist them.
        result = dict(status="delivery_unconfirmed", error_type=type(exc).__name__)
    atomic_json(directory / "webhook_delivery.json", result)
