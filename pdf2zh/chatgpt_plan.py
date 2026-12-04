"""Local ChatGPT subscription transport, independent of API key settings."""
import json
import os
from pathlib import Path
import shutil
import subprocess


def request(action, **payload):
    node = os.environ.get("PDF2ZH_CHATGPT_NODE") or shutil.which("node")
    if not node:
        raise ValueError("使用 ChatGPT 登录需要 Node.js 22 或更高版本。")
    helper = Path(__file__).with_name("chatgpt") / "account.mjs"
    try:
        run = subprocess.run([node, str(helper)], input=json.dumps(dict(action=action, **payload)),
                             text=True, capture_output=True, timeout=310 if action == "login" else 180)
    except subprocess.TimeoutExpired:
        raise ValueError("ChatGPT 请求超时，请重试。") from None
    try:
        data = json.loads(run.stdout)
    except ValueError:
        raise ValueError("无法启动本机 ChatGPT 登录组件，请检查 Node.js 版本。") from None
    if run.returncode or "error" in data:
        error = ValueError(data.get("error") or "ChatGPT 请求失败。")
        error.status_code = data.get("status")
        raise error
    return data["result"]


def resolve_model(selected):
    models = request("models")
    if selected and selected not in models:
        raise ValueError("当前账号未提供此模型。可用模型：" + "、".join(models))
    return selected or models[0]
