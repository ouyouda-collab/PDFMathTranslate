"""Run the project's HY-MT model through a private local Unix socket."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import weakref

import httpx

from pdf2zh.book_reference import REFERENCE_ECHO, current_reference, reference_prompt

MODEL_ID = "Hy-MT3-1.8B-Q4_K_M"
SERVER_SLOTS = 2
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL = PROJECT_DIR / "models" / f"{MODEL_ID}.gguf"
SERVER = PROJECT_DIR / ".venv/share/pdf2zh/llama-b12477/llama-server"
LANGUAGES = {
    "zh": "简体中文", "zh-cn": "简体中文", "zh-tw": "繁體中文", "en": "英语",
    "fr": "法语", "de": "德语", "ja": "日语", "ko": "韩语", "ru": "俄语",
    "es": "西班牙语", "it": "意大利语", "tr": "土耳其语",
}
MARKER = re.compile(r"(</?style\b[^>]*>|</?b\d+>|\{+\s*v\s*\d+\s*\}+)", re.I)


def stop_server(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def book_model():
    """Share one loaded model with child workers of this dedicated book process."""
    if os.environ.get("PDF2ZH_HUNYUAN_SOCKET"):
        yield
        return
    model = LocalModel()
    os.environ["PDF2ZH_HUNYUAN_SOCKET"] = model.socket_path
    try:
        yield
    finally:
        os.environ.pop("PDF2ZH_HUNYUAN_SOCKET", None)
        model.close()


class LocalModel:
    def __init__(self):
        socket_path = os.environ.get("PDF2ZH_HUNYUAN_SOCKET")
        with ExitStack() as resources:
            owns_server = socket_path is None
            if owns_server:
                if not MODEL.is_file():
                    raise FileNotFoundError(f"找不到项目里的腾讯混元模型，请确认文件存在：{MODEL}")
                if not SERVER.is_file():
                    raise FileNotFoundError(f"找不到本机 llama-server：{SERVER}")
                directory = resources.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
                socket_path = str(Path(directory) / "model.sock")
                log = resources.enter_context(tempfile.TemporaryFile())
                process = subprocess.Popen(
                    [str(SERVER), "--model", str(MODEL), "--host", socket_path,
                     "--alias", MODEL_ID, "--parallel", str(SERVER_SLOTS), "--ctx-size", "12288",
                     "--cache-ram", "0", "--no-webui"],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                )
                resources.callback(stop_server, process)
            self.socket_path = socket_path
            self.client = resources.enter_context(httpx.Client(
                base_url="http://localhost", timeout=180, trust_env=False,
                transport=httpx.HTTPTransport(uds=socket_path),
            ))
            if owns_server:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        log.seek(0)
                        raise RuntimeError("本地模型启动失败：" + log.read()[-1600:].decode(errors="replace"))
                    try:
                        if self.client.get("/health", timeout=2).is_success:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.2)
                else:
                    raise RuntimeError("等待本地混元模型启动超时。")
            self.close = weakref.finalize(self, resources.pop_all().close)

    def translate(self, text, target):
        if not text.strip() or not any(char.isalpha() for char in text):
            return text
        if len(text.encode("utf-8")) > 3500:
            middle = len(text) // 2
            cuts = [m.end() for m in re.finditer(r"[。！？；\n]|(?<=[.!?;])\s+|\s+", text)]
            split = min((p for p in cuts if 0 < p < len(text)),
                        key=lambda p: abs(p - middle), default=middle)
            return self.translate(text[:split], target) + self.translate(text[split:], target)
        language = LANGUAGES.get(target.lower(), target)
        prompt = f"将以下文本翻译成{language}，保留公式占位符和标签，只输出译文：\n\n{text.strip()}"
        # This translation model can translate the preceding paragraph as if
        # it belonged to the current input. Supply only explicit term pairs.
        reference = {key: value for key, value in (current_reference.get() or {}).items()
                     if key == "指定术语"}
        while True:
            response = self.client.post("/v1/chat/completions", json={
                "model": MODEL_ID, "messages": [{"role": "user", "content": reference_prompt(prompt, reference)}],
                "temperature": 0.1, "top_k": 20, "top_p": 0.6, "max_tokens": 2400,
            })
            if response.is_success:
                break
            # Keep the whole preceding paragraph whenever it fits. On an actual
            # context overflow, trim only its oldest text, retaining all terms.
            previous = reference.get("上一段原文", "")
            if (response.status_code == 400 and len(previous) > 1
                    and "context" in response.text.lower()):
                reference = {**reference, "上一段原文": previous[len(previous) // 2:]}
                continue
            response.raise_for_status()
        choice = response.json()["choices"][0]
        answer = choice["message"]["content"].strip()
        if not answer or choice["finish_reason"] != "stop":
            raise RuntimeError("本地混元模型未返回完整译文。")
        if REFERENCE_ECHO.search(answer):
            raise RuntimeError("本地混元模型将提示词带入了译文。")
        if MARKER.findall(text) and MARKER.findall(text) != MARKER.findall(answer):
            return "".join(part if i % 2 else self.translate(part, target)
                           for i, part in enumerate(MARKER.split(text)))
        return text[:len(text) - len(text.lstrip())] + answer + text[len(text.rstrip()):]
