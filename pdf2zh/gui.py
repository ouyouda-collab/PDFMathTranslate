import sys
import asyncio
import cgi
import os
import shutil
import socket
import uuid
import json
import time
import tempfile
import atexit
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import copy_context
from functools import wraps
from html import escape
from inspect import signature
from asyncio import CancelledError
from pathlib import Path
import typing as T

import gradio as gr
import requests
import tqdm
from gradio_pdf import PDF
from pymupdf import Document, Matrix
from PIL import Image
from string import Template
import logging

from pdf2zh import __version__
from pdf2zh.high_level import translate
from pdf2zh.doclayout import ModelInstance
from pdf2zh.config import ConfigManager
from pdf2zh.gui_jobs import Book, BookJobs, DirectoryBatch, LABELS, REMOVABLE, account_key, fingerprint, secret_field, stage_input
from pdf2zh.gui_errors import describe_translation_error, parse_page_range, should_pause_translation_queue
from pdf2zh.translator import (
    AnythingLLMTranslator,
    AzureOpenAITranslator,
    AzureTranslator,
    BaseTranslator,
    ChatGPTPlanTranslator,
    BingTranslator,
    HunyuanLocalTranslator,
    DeepLTranslator,
    DeepLXTranslator,
    DifyTranslator,
    ArgosTranslator,
    GeminiTranslator,
    GoogleTranslator,
    MiniMaxTranslator,
    ModelScopeTranslator,
    OllamaTranslator,
    OpenAITranslator,
    SiliconTranslator,
    TencentTranslator,
    XinferenceTranslator,
    ZhipuTranslator,
    GrokTranslator,
    GroqTranslator,
    DeepseekTranslator,
    OpenAIlikedTranslator,
    QwenMtTranslator,
    X302AITranslator,
)
from babeldoc.docvision.doclayout import OnnxModel
from babeldoc import __version__ as babeldoc_version

logger = logging.getLogger(__name__)
BOOK_STORAGE = Path("pdf2zh_files")
local_jobs = BookJobs(ConfigManager.get("PDF2ZH_PARALLEL_BOOKS") or 2)
atexit.register(local_jobs.shutdown)
LAST_GUI_FILE = Path("pdf2zh_files/.gui-last-file.json")


def remember_gui_file(file_path, original_source):
    LAST_GUI_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = LAST_GUI_FILE.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps({"file": str(Path(file_path).resolve()),
                                     "source": str(original_source or "")}), encoding="utf-8")
    with local_jobs.lock:
        temporary.replace(LAST_GUI_FILE)


def restore_gui_file():
    try:
        saved = json.loads(LAST_GUI_FILE.read_text(encoding="utf-8"))
        if Path(saved["file"]).is_file():
            return saved["file"], saved["file"], saved.get("source", "")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, None, ""


def set_book_limit(value):
    local_jobs.set_limit(value)
    ConfigManager.set("PDF2ZH_PARALLEL_BOOKS", local_jobs.limit)


def book_details(state, job):
    """Render only the selected book; avoid resending a PDF on progress ticks."""
    paths = job["outputs"]
    marker = (job["key"], tuple(paths), job["input"])
    if state.get("displayed") == marker:
        files = (gr.skip(),) * 4
    else:
        state["displayed"] = marker
        mono, dual = (path if path and Path(path).is_file() else None
                      for path in (paths or (None, None)))
        source = job["input"]
        files = (gr.update(value=mono, visible=bool(mono)),
                 mono or (source if source and Path(source).is_file() else None),
                 gr.update(value=dual, visible=bool(dual)),
                 gr.update(visible=bool(mono or dual)))
    status = job["status"]
    percent = job["percent"]
    summary = f"{LABELS[status]} · {percent:.1f}%"
    if status in ("running", "pausing", "cancelling"):
        hours, rest = divmod(int(time.monotonic() - job["started"]), 3600)
        minutes, seconds = divmod(rest, 60)
        summary += f" · {hours:02d}:{minutes:02d}:{seconds:02d}"
    lines = [job["original"], job["stage"], job["checkpoint"], *job["saved_paths"]]
    detail = (
        f'<section class="job-detail" data-state="{escape(status)}"><div class="job-head">'
        f'<strong>{escape(job["name"])}</strong><span>{summary}</span></div>'
        f'<progress max="100" value="{percent:.1f}" aria-label="翻译进度"></progress>'
        + "".join(f"<p>{escape(str(line))}</p>" for line in lines if line)
        + "</section>"
    )
    return (*files, gr.update(value=detail, visible=True))


def poll_books(state, remembered):
    if not state.get("book"):
        state["book"] = remembered
    choices, job = local_jobs.snapshot(state.get("book"))
    if not job:
        state["book"] = None
        if state.pop("choices", None) is None:
            return (gr.skip(),) * 11
        state.pop("displayed", None)
        hidden = gr.update(value=None, visible=False)
        return (gr.update(choices=[], value=None), gr.update(interactive=False),
                gr.update(visible=False), None, gr.update(visible=False), gr.update(visible=False),
                hidden.copy(), None, hidden.copy(), hidden.copy(), hidden.copy())
    key = job["key"]
    state["book"] = key
    marker = (choices, key)
    selection = gr.skip()
    if marker != state.get("choices"):
        selection = gr.update(choices=choices, value=key)
        state["choices"] = marker
    status = job["status"]
    can_resume = bool(job["input"]) and status in ("failed", "paused", "cancelled", "held")
    return (selection, gr.update(visible=can_resume, interactive=can_resume,
                                 value="继续翻译" if status == "held" else "续译／恢复同账号队列"),
            gr.update(visible=job["group"]), key if key != remembered else gr.skip(),
            gr.update(visible=status in REMOVABLE), gr.update(visible=status in ("running", "queued")),
            *book_details(state, job))


def choose_book(key, state):
    if key:
        state["book"] = key
    return poll_books(state, None)


def stop_selected(key):
    local_jobs.cancel_job(key)


def pause_selected(key, state):
    local_jobs.pause(key)
    return choose_book(key, state)


def remove_selected(key, state, pending=None, original=""):
    from pdf2zh.local_output import digest

    try:
        with local_jobs.lock:
            removed = local_jobs.remove(key)
            source = removed.payload.get("source") if removed else None
            remembered_file = restore_gui_file()[0] if source else None
            if remembered_file and Path(remembered_file) == Path(source).resolve():
                LAST_GUI_FILE.unlink(missing_ok=True)
    except OSError as exc:
        raise gr.Error(f"移除任务失败，请检查后重试。{exc}") from exc

    clear_file = False
    clear_original = False
    if removed:
        saved_original = removed.payload.get("original")
        clear_original = bool(original and saved_original and
                              Path(original.strip().strip('"')).expanduser().resolve() == Path(saved_original).resolve())
        if pending and source:
            path = Path(pending)
            clear_file = path.resolve() == Path(source).resolve()
            if not clear_file and path.name == removed.name and removed.payload.get("source_hash"):
                # Gradio may hand back a cached copy of the staged file.
                try:
                    clear_file = digest(path).hex() == removed.payload["source_hash"]
                except OSError:
                    pass
    result = list(poll_books(state, key))
    if removed and pending and not clear_file and not state.get("book"):
        result[7] = pending  # Preview the next selection when the last task disappears.
    return (*result, None if clear_file else gr.skip(), "" if clear_original else gr.skip())


def selected_action(key, state, *, directory=False):
    if directory:
        local_jobs.cancel_job(key, directory=True)
    else:
        local_jobs.resume(key)
    return choose_book(key, state)


class _LazyModel:
    """Defers model loading until first access so the GUI starts instantly."""

    def __init__(self):
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            self._model = OnnxModel.load_available()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        self._ensure_loaded()
        return getattr(self._model, name)


BABELDOC_MODEL = _LazyModel()
# The following variables associate strings with translators
service_map: dict[str, BaseTranslator] = {
    "Google": GoogleTranslator,
    "Bing": BingTranslator,
    "DeepL": DeepLTranslator,
    "DeepLX": DeepLXTranslator,
    "Ollama": OllamaTranslator,
    "Xinference": XinferenceTranslator,
    "AzureOpenAI": AzureOpenAITranslator,
    "OpenAI": OpenAITranslator,
    "Zhipu": ZhipuTranslator,
    "ModelScope": ModelScopeTranslator,
    "Silicon": SiliconTranslator,
    "Gemini": GeminiTranslator,
    "Azure": AzureTranslator,
    "Tencent": TencentTranslator,
    "腾讯混元 HY-MT（本机免费）": HunyuanLocalTranslator,
    "Dify": DifyTranslator,
    "AnythingLLM": AnythingLLMTranslator,
    "Argos Translate": ArgosTranslator,
    "Grok": GrokTranslator,
    "Groq": GroqTranslator,
    "DeepSeek": DeepseekTranslator,
    "MiniMax": MiniMaxTranslator,
    "OpenAI-liked": OpenAIlikedTranslator,
    "Ali Qwen-Translation": QwenMtTranslator,
    "302.AI": X302AITranslator,
}

# The following variables associate strings with specific languages
lang_map = {
    "Simplified Chinese": "zh",
    "Traditional Chinese": "zh-TW",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Korean": "ko",
    "Russian": "ru",
    "Spanish": "es",
    "Italian": "it",
    "Turkish": "tr",
}

# The following variable associate strings with page ranges
page_map = {
    "All": None,
    "First": [0],
    "First 5 pages": list(range(0, 5)),
    "Others": None,
}

# Check if this is a public demo, which has resource limits
flag_demo = False

# Limit resources
if ConfigManager.get("PDF2ZH_DEMO"):
    flag_demo = True
    service_map = {
        "Google": GoogleTranslator,
    }
    page_map = {
        "First": [0],
        "First 20 pages": list(range(0, 20)),
    }
    client_key = ConfigManager.get("PDF2ZH_CLIENT_KEY")
    server_key = ConfigManager.get("PDF2ZH_SERVER_KEY")


PLAN_SERVICE = "使用 ChatGPT 登录"
local_plan = not flag_demo and os.environ.get("PDF2ZH_LOCAL_CHATGPT") == "1"
if local_plan:
    service_map[PLAN_SERVICE] = ChatGPTPlanTranslator

# Limit Enabled Services
enabled_services: T.Optional[T.List[str]] = ConfigManager.get("ENABLED_SERVICES")
if isinstance(enabled_services, list):
    default_services = ["Google", "Bing"]
    enabled_services_names = [str(_).lower().strip() for _ in enabled_services]
    enabled_services = [
        k
        for k in service_map.keys()
        if str(k).lower().strip() in enabled_services_names
    ]
    if len(enabled_services) == 0:
        raise RuntimeError("No services available.")
    enabled_services = default_services + enabled_services
    if local_plan and PLAN_SERVICE not in enabled_services:
        enabled_services.append(PLAN_SERVICE)
else:
    enabled_services = list(service_map.keys())


# Configure about Gradio show keys
hidden_gradio_details: bool = bool(ConfigManager.get("HIDDEN_GRADIO_DETAILS"))


def save_service_setting(service, index, value):
    """Persist user edits only; UI updates when switching services must not save."""
    if flag_demo:
        return
    translator = service_map[service]
    keys = list(translator.envs)
    if index >= len(keys):
        return
    key = keys[index]
    if "API_KEY" in key.upper() and value == "***":
        return
    ConfigManager.set_translator_env(translator, key, value)


# Public demo control
def verify_recaptcha(response):
    """
    This function verifies the reCAPTCHA response.
    """
    recaptcha_url = "https://www.google.com/recaptcha/api/siteverify"
    data = {"secret": server_key, "response": response}
    result = requests.post(recaptcha_url, data=data).json()
    return result.get("success")


def download_with_limit(url: str, save_path: str, size_limit: int) -> str:
    """
    This function downloads a file from a URL and saves it to a specified path.

    Inputs:
        - url: The URL to download the file from
        - save_path: The path to save the file to
        - size_limit: The maximum size of the file to download

    Returns:
        - The path of the downloaded file
    """
    chunk_size = 1024
    total_size = 0
    with requests.get(url, stream=True, timeout=10) as response:
        response.raise_for_status()
        content = response.headers.get("Content-Disposition")
        try:  # filename from header
            _, params = cgi.parse_header(content)
            filename = params["filename"]
        except Exception:  # filename from url
            filename = os.path.basename(url)
        filename = os.path.splitext(os.path.basename(filename))[0] + ".pdf"
        with open(save_path / filename, "wb") as file:
            for chunk in response.iter_content(chunk_size=chunk_size):
                total_size += len(chunk)
                if size_limit and total_size > size_limit:
                    raise gr.Error("Exceeds file size limit")
                file.write(chunk)
    return save_path / filename


def stop_translate_file(state: dict) -> None:
    """
    This function stops the translation process.

    Inputs:
        - state: The state of the translation process

    Returns:- None
    """
    session_id = state.get("session_id")
    if session_id is None:
        return
    if session_id in cancellation_event_map:
        logger.info(f"Stopping translation for session {session_id}")
        cancellation_event_map[session_id].set()


def with_translation_feedback(function):
    """Keep a readable error on the page instead of Gradio's generic error badge."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        arguments = signature(function).bind(*args, **kwargs)
        arguments.apply_defaults()
        service = arguments.arguments.get("service", "未知")
        state = arguments.arguments.get("state", {})
        state.pop("resume_info", None)
        state.pop("saved_paths", None)
        state.pop("save_notice", None)
        state.pop("queue_summary", None)
        state.pop("live_progress", None)
        cleared = (
            gr.update(value=None, visible=False), gr.skip(),
            gr.update(value=None, visible=False), gr.update(visible=False),
            gr.update(visible=False), gr.update(visible=False),
        )
        yield (*cleared, gr.update(value="正在检查已保存的进度，请稍候……", visible=True))
        try:
            # A blocking call here leaves the first status on screen for the
            # entire book. Preserve Gradio's request context in the worker and
            # stream status while translation runs.
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(copy_context().run, function, *args, **kwargs)
                last_message = None
                try:
                    while True:
                        try:
                            result = future.result(timeout=0.5)
                            break
                        except FutureTimeout:
                            if future.done():
                                raise
                            message = state.get("live_progress") or "正在准备翻译，请稍候……"
                            if state.get("resume_info"):
                                message += "\n\n" + state["resume_info"]
                            if message != last_message:
                                yield (*(gr.skip() for _ in range(6)),
                                       gr.update(value=message, visible=True))
                                last_message = message
                finally:
                    if not future.done():
                        event = cancellation_event_map.get(state.get("session_id"))
                        if event is not None:
                            event.set()
            message = "处理完成，请下载下方文件。"
            if state.get("saved_paths"):
                message = "处理完成，已自动保存，无需手动下载：\n\n" + "\n\n".join(
                    str(path) for path in state["saved_paths"]
                )
            if state.get("resume_info"):
                message += "\n\n" + state["resume_info"]
            if state.get("save_notice"):
                message += "\n\n" + state["save_notice"]
            message = state.get("queue_summary") or message
            yield (*result, gr.update(value=message, visible=True))
        except CancelledError:
            yield (*cleared, gr.update(value="翻译已取消。\n\n" + state.get("resume_info", ""), visible=True))
        except Exception as error:
            logger.exception("Translation failed (service=%s)", service)
            if isinstance(error, gr.Error):
                message = f"翻译失败：{error.message}"
            else:
                values = arguments.arguments.get("envs", ())
                translator = service_map.get(service)
                secrets = [
                    value for key, value in zip(translator.envs if translator else (), values)
                    if any(token in key.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
                ]
                message = describe_translation_error(error, service, secrets)
            if state.get("resume_info"):
                message += "\n\n" + state["resume_info"]
            yield (*cleared, gr.update(value=message, visible=True))
        finally:
            cancellation_event_map.pop(state.get("session_id"), None)
            state["session_id"] = None

    return wrapped


@with_translation_feedback
def translate_file(
    file_type,
    file_input,
    link_input,
    service,
    lang_from,
    lang_to,
    page_range,
    page_input,
    prompt,
    threads,
    skip_subset_fonts,
    ignore_cache,
    vfont,
    mode_choice,
    recaptcha_response,
    local_source_path,
    library_root,
    state,
    progress=gr.Progress(),
    *envs,
):
    """
    This function translates a PDF file from one language to another.

    Inputs:
        - file_type: The type of file to translate
        - file_input: The file to translate
        - link_input: The link to the file to translate
        - service: The translation service to use
        - lang_from: The language to translate from
        - lang_to: The language to translate to
        - page_range: The range of pages to translate
        - page_input: The input for the page range
        - prompt: The custom prompt for the llm
        - threads: The number of threads to use
        - recaptcha_response: The reCAPTCHA response
        - state: The state of the translation process
        - progress: The progress bar
        - envs: The environment variables

    Returns:
        - The translated file
        - The translated file
        - The translated file
        - The progress bar
        - The progress bar
        - The progress bar
    """
    session_id = uuid.uuid4()
    state["session_id"] = session_id
    cancellation_event_map[session_id] = asyncio.Event()
    # Translate PDF content using selected service.
    if flag_demo and file_type == "Directory":
        raise ValueError("目录批量翻译仅适用于本机模式。")
    if flag_demo and not verify_recaptcha(recaptcha_response):
        raise gr.Error("人机验证未通过，请完成验证后重试。")

    progress(0, desc="Starting translation...")

    output = Path("pdf2zh_files")
    output.mkdir(parents=True, exist_ok=True)

    original_source = None
    if local_source_path and local_source_path.strip():
        if flag_demo or file_type != "File":
            raise ValueError("原书籍路径仅适用于本地文件模式。")
        from pdf2zh.local_output import source_path
        original_source = source_path(local_source_path, file_input)
        file_input = str(original_source)
    elif not flag_demo and file_type == "File" and file_input and library_root.strip():
        from pdf2zh.local_output import find_original
        original_source = find_original(file_input, library_root.strip())
        if original_source is None:
            raise ValueError("在自动查找目录中未找到与上传文件同名且内容一致的原书。请修正查找目录或填写原书籍完整路径，再开始翻译。")
    elif file_type == "File":
        state["save_notice"] = "未指定原书路径或查找目录：本次仅保存到项目目录，没有保存到原书目录。"

    if file_type == "File":
        if not file_input:
            raise gr.Error("请先上传需要翻译的 PDF 文件。")
        destination = output / Path(file_input).name
        if Path(file_input).resolve() != destination.resolve():
            shutil.copy(file_input, destination)
        file_path = str(destination)
    else:
        if not link_input:
            raise gr.Error("请先填写 PDF 下载链接。")
        file_path = download_with_limit(
            link_input,
            output,
            5 * 1024 * 1024 if flag_demo else None,
        )

    filename = os.path.splitext(os.path.basename(file_path))[0]
    file_raw = output / f"{filename}.pdf"
    file_mono = output / f"{filename}-仅中文.pdf"
    file_dual = output / f"{filename}-双语.pdf"

    if not flag_demo and file_type == "File":
        remember_gui_file(file_path, original_source)

    translator = service_map[service]
    with Document(file_path) as document:
        if document.needs_pass:
            raise ValueError("PDF 需要密码才能打开，请先解密后重新上传。")
        page_count = document.page_count
    if page_range != "Others":
        selected_page = page_map[page_range]
        if selected_page:
            selected_page = [page for page in selected_page if page < page_count]
    else:
        selected_page = parse_page_range(page_input, page_count)
    lang_from = lang_map[lang_from]
    lang_to = lang_map[lang_to]

    _envs = {}
    for i, env in enumerate(translator.envs.items()):
        _envs[env[0]] = envs[i]
    for k, v in _envs.items():
        if str(k).upper().endswith("API_KEY") and str(v) == "***":
            # Load Real API_KEYs from local configure file
            real_keys: str = ConfigManager.get_env_by_translatername(
                translator, k, None
            )
            _envs[k] = real_keys

    print(f"Files before translation: {os.listdir(output)}")

    def progress_bar(t: tqdm.tqdm):
        if isinstance(t, dict):
            if t.get("type") in ("progress_start", "progress_update", "progress_end"):
                state["live_progress"] = t.get("stage") or "正在翻译……"
                state["progress_percent"] = max(0.0, min(100.0, t.get("overall_progress", 0)))
                progress(
                    max(0.0, min(1.0, t.get("overall_progress", 0) / 100.0)),
                    desc=t.get("stage") or "Translating...",
                )
            return
        desc = getattr(t, "desc", "Translating...")
        if desc == "":
            desc = "Translating..."
        state["live_progress"] = desc
        state["progress_percent"] = max(0.0, min(100.0, 100 * t.n / t.total)) if t.total else 0
        progress(t.n / t.total, desc=desc)

    try:
        threads = int(threads)
    except ValueError:
        raise ValueError("number of threads 必须为正整数，例如 1、2 或 4。")
    if threads < 1:
        raise ValueError("number of threads 必须大于 0。")
    if translator.name == "openai":
        if not _envs.get("OPENAI_API_KEY"):
            raise ValueError("请先填写 OPENAI_API_KEY（API 密钥）。")
        if not _envs.get("OPENAI_MODEL"):
            raise ValueError("请先填写 OPENAI_MODEL（模型名称）。")

    param = {
        "files": [str(file_raw)],
        "pages": selected_page,
        "lang_in": lang_from,
        "lang_out": lang_to,
        "service": f"{translator.name}",
        "output": output,
        "thread": int(threads),
        "callback": progress_bar,
        "cancellation_event": cancellation_event_map[session_id],
        "envs": _envs,
        "prompt": Template(prompt) if prompt else None,
        "skip_subset_fonts": skip_subset_fonts,
        "ignore_cache": ignore_cache,
        "vfont": vfont,  # 添加自定义公式字体正则表达式
        "model": ModelInstance.value,
    }

    try:
        from pdf2zh.kernel import KernelRegistry
        from pdf2zh.kernel.protocol import TranslateRequest

        KernelRegistry.switch(mode_choice)
        kernel = KernelRegistry.get()
        request = TranslateRequest(
            files=[str(file_raw)],
            output=str(output),
            pages=selected_page,
            lang_in=lang_from,
            lang_out=lang_to,
            service=f"{translator.name}",
            thread=int(threads),
            envs=_envs,
            prompt=str(prompt) if prompt else None,
            skip_subset_fonts=skip_subset_fonts,
            ignore_cache=ignore_cache,
            vfont=vfont,
        )
        from pdf2zh.checkpoints import translate_with_checkpoints

        def checkpoint_status(message):
            state["resume_info"] = message

        results = translate_with_checkpoints(
            kernel, request,
            callback=progress_bar,
            cancellation_event=cancellation_event_map[session_id],
            on_checkpoint=checkpoint_status,
        )
        if results:
            if results[0].mono_pdf:
                file_mono = Path(results[0].mono_pdf)
            if results[0].dual_pdf:
                file_dual = Path(results[0].dual_pdf)
    except CancelledError:
        raise
    print(f"Files after translation: {os.listdir(output)}")

    if not file_mono.exists() or not file_dual.exists():
        raise gr.Error("翻译结束但未生成完整的输出文件，请检查启动终端的日志。")

    if original_source:
        from pdf2zh.local_output import save_beside_source
        try:
            state["saved_paths"] = save_beside_source(
                original_source, [("mono", file_mono), ("dual", file_dual)],
                notify=lambda message: progress_bar({"type": "progress_update", "overall_progress": 99, "stage": message}),
                cancelled=cancellation_event_map[session_id],
            )
        except OSError as error:
            raise gr.Error(f"翻译已完成，但自动保存到原目录失败：{error}。译文仍保存在 {output.resolve()}，修正目录权限或磁盘空间后可重试。") from error
    else:
        state["saved_paths"] = [file_mono.resolve(), file_dual.resolve()]

    progress(1.0, desc="Translation complete!")

    return (
        str(file_mono),
        str(file_mono),
        str(file_dual),
        gr.update(visible=True),
        gr.update(visible=True),
        gr.update(visible=True),
    )


def start_local_translation(file_type, file_input, link_input, service, lang_from, lang_to,
                            page_range, page_input, prompt, threads, skip_subset_fonts,
                            ignore_cache, vfont, mode_choice, glossary_file, local_source_path,
                            library_root, state, progress=gr.Progress(), *envs):
    form = locals()
    try:
        first, count = submit_books(form)
    except (OSError, ValueError, requests.RequestException, gr.Error) as exc:
        raise gr.Error(describe_translation_error(exc, form["service"])) from None
    state["book"] = first
    state.pop("displayed", None)
    return (*(gr.skip() for _ in range(4)),
            gr.update(value=f"已连接到 {count} 本书的翻译任务。", visible=True))


def add_another_book(pdf, service, lang_from, lang_to, page_range, page_input, prompt,
                     threads, skip_subset_fonts, ignore_cache, vfont, mode_choice,
                     library_root, state, glossary_file, *envs):
    # A new upload has its own source. The preceding book's explicit path, URL
    # and directory must never be submitted with it.
    return start_local_translation(
        "File", pdf, "", service, lang_from, lang_to, page_range, page_input, prompt,
        threads, skip_subset_fonts, ignore_cache, vfont, mode_choice, glossary_file, "",
        library_root, state, None, *envs,
    )


def submit_books(form):
    from pdf2zh.directory_queue import discover_pdfs, directory_report_path
    from pdf2zh.local_output import source_path, find_original
    from pdf2zh.doclayout import _preferred_backend

    service = form["service"]
    translator = service_map[service]
    raw = form["envs"]
    upload = form.get("glossary_file")
    env = dict(zip(translator.envs, raw))
    if translator is ChatGPTPlanTranslator:
        from pdf2zh.chatgpt_plan import resolve_model
        env["CHATGPT_PLAN_MODEL"] = resolve_model((env.get("CHATGPT_PLAN_MODEL") or "").strip())
    if translator.name in ("hunyuan-local", "openai", "chatgpt-plan"):
        env["BOOK_REFERENCE_VERSION"] = "1"
        if upload:
            from pdf2zh.book_reference import save_glossary
            env["BOOK_GLOSSARY"] = save_glossary(upload, BOOK_STORAGE, lang_map[form["lang_to"]])
    if translator is HunyuanLocalTranslator:
        from pdf2zh.hunyuan_local import MODEL_ID
        env["HUNYUAN_MODEL_ID"] = MODEL_ID
    for key, value in env.items():
        if value == "***" and secret_field(key):
            env[key] = ConfigManager.get_env_by_translatername(translator, key)
    try:
        threads = int(form["threads"])
        if threads < 1:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("每本请求并发必须为正整数。") from None
    if translator.name == "openai" and not (env.get("OPENAI_API_KEY") and env.get("OPENAI_MODEL")):
        raise ValueError("请填写 OpenAI 密钥和模型名称。")
    pages = form["page_input"] if form["page_range"] == "Others" else page_map[form["page_range"]]
    req = dict(service=translator.name, pages=pages, lang_in=lang_map[form["lang_from"]],
               lang_out=lang_map[form["lang_to"]], prompt=form["prompt"] or None, envs=env,
               thread=threads, ignore_cache=form["ignore_cache"], vfont=form["vfont"],
               skip_subset_fonts=form["skip_subset_fonts"])
    mode = form["mode_choice"]
    if mode not in ("fast", "precise"):
        raise ValueError("请选择 fast 或 precise 翻译模式。")
    storage = Path(BOOK_STORAGE).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    group = previous = None
    file_type = form["file_type"]
    original = None
    if file_type == "Directory":
        root, sources = discover_pdfs(form["link_input"])
        if not sources:
            raise ValueError("该目录没有待翻译的原始 PDF。")
        opts = {"service": service, "from": form["lang_from"], "to": form["lang_to"],
                "page_range": form["page_range"], "pages": form["page_input"], "prompt": form["prompt"],
                "skip_subset_fonts": req["skip_subset_fonts"], "vfont": req["vfont"],
                "mode": mode, "envs": env if "BOOK_REFERENCE_VERSION" in env else raw}
        previous = directory_report_path(root, opts, storage/".directory-queues")
        group = DirectoryBatch(directory_report_path(root, {**opts, "envs": env}, storage/".directory-queues"))
    elif file_type == "File":
        file_path = form["file_input"]
        if form["local_source_path"] and form["local_source_path"].strip():
            original = source_path(form["local_source_path"], file_path)
        elif file_path and (form["library_root"] or "").strip():
            original = find_original(file_path, form["library_root"])
            if original is None:
                raise ValueError("原书目录中没有匹配的 PDF，请检查路径。")
        if not (original or file_path):
            raise ValueError("请先上传 PDF 或填写原书路径。")
        sources = [Path(original or file_path)]
    elif file_type == "Link":
        if not (form["link_input"] or "").strip():
            raise ValueError("请填写 PDF 下载链接。")
    else:
        raise ValueError("请选择文件、链接或目录。")

    font_path = ConfigManager.get("NOTO_FONT_PATH")
    account = account_key(service, env)
    settings = {k: v for k, v in req.items() if k not in ("thread", "ignore_cache")}
    def enqueue(path, original, origin):
        try:
            staged, identity, sha = stage_input(path, origin, storage)
        except OSError as exc:
            if not group:
                raise
            key = fingerprint(["unreadable", str(path), mode, settings])
            book = Book(key, path.name, account, dict(source=None, original=str(path), mode=mode))
            return local_jobs.reject_input(book, group, f"无法读取原书，请检查文件后重新提交目录。{exc}")
        key = fingerprint([identity, mode, settings])
        payload = dict(source=str(staged), source_hash=sha, storage=str(storage),
                       output=str(storage/"books"/key), original=str(original) if original else None,
                       mode=mode, service=service, request=req.copy(), report=str(group.report) if group else None,
                       previous_report=str(previous) if previous else None,
                       model_path=getattr(ModelInstance.value, "model_path", None), backend=_preferred_backend,
                       config={"NOTO_FONT_PATH": font_path} if font_path else {})
        book_key = local_jobs.submit(Book(key, path.name, account, payload), group)
        if file_type == "File":
            remember_gui_file(staged, original)
        return book_key

    if file_type == "Link":
        url = form["link_input"].strip()
        with tempfile.TemporaryDirectory(prefix="pdf2zh-download-") as tmp:
            path = download_with_limit(url, Path(tmp), None)
            return enqueue(path, None, url), 1
    first = None
    count = 0
    for path in sources:
        if group and group.cancelled.is_set():
            break
        original = path if group else original
        book_key = enqueue(path, original, str(original) if original else "upload")
        first = first or book_key
        count += 1
    return first, count


def babeldoc_translate_file(**kwargs):
    from babeldoc.high_level import init as babeldoc_init

    babeldoc_init()
    from babeldoc.high_level import async_translate as babeldoc_translate
    from babeldoc.translation_config import TranslationConfig as YadtConfig

    for translator in [
        GoogleTranslator,
        BingTranslator,
        HunyuanLocalTranslator,
        DeepLTranslator,
        DeepLXTranslator,
        OllamaTranslator,
        XinferenceTranslator,
        AzureOpenAITranslator,
        OpenAITranslator,
        ZhipuTranslator,
        ModelScopeTranslator,
        SiliconTranslator,
        GeminiTranslator,
        AzureTranslator,
        TencentTranslator,
        DifyTranslator,
        AnythingLLMTranslator,
        ArgosTranslator,
        GrokTranslator,
        GroqTranslator,
        DeepseekTranslator,
        OpenAIlikedTranslator,
        QwenMtTranslator,
        X302AITranslator,
    ]:
        if kwargs["service"] == translator.name:
            translator = translator(
                kwargs["lang_in"],
                kwargs["lang_out"],
                "",
                envs=kwargs["envs"],
                prompt=kwargs["prompt"],
                ignore_cache=kwargs["ignore_cache"],
            )
            break
    else:
        raise ValueError("Unsupported translation service")
    import asyncio
    from babeldoc.main import create_progress_handler

    for file in kwargs["files"]:
        file = file.strip("\"'")
        yadt_config = YadtConfig(
            input_file=file,
            font=None,
            pages=",".join((str(x) for x in getattr(kwargs, "raw_pages", []))),
            output_dir=kwargs["output"],
            doc_layout_model=BABELDOC_MODEL,
            translator=translator,
            debug=False,
            lang_in=kwargs["lang_in"],
            lang_out=kwargs["lang_out"],
            no_dual=False,
            no_mono=False,
            qps=kwargs["thread"],
            use_rich_pbar=False,
            disable_rich_text_translate=not isinstance(translator, OpenAITranslator),
            skip_clean=kwargs["skip_subset_fonts"],
            report_interval=0.5,
        )

        async def yadt_translate_coro(yadt_config):
            progress_context, progress_handler = create_progress_handler(yadt_config)

            # 开始翻译
            with progress_context:
                async for event in babeldoc_translate(yadt_config):
                    progress_handler(event)
                    if yadt_config.debug:
                        logger.debug(event)
                    kwargs["callback"](progress_context)
                    if kwargs["cancellation_event"].is_set():
                        yadt_config.cancel_translation()
                        raise CancelledError
                    if event["type"] == "finish":
                        result = event["translate_result"]
                        logger.info("Translation Result:")
                        logger.info(f"  Original PDF: {result.original_pdf_path}")
                        logger.info(f"  Time Cost: {result.total_seconds:.2f}s")
                        logger.info(f"  Mono PDF: {result.mono_pdf_path or 'None'}")
                        logger.info(f"  Dual PDF: {result.dual_pdf_path or 'None'}")
                        file_mono = result.mono_pdf_path
                        file_dual = result.dual_pdf_path
                        break
            import gc

            gc.collect()
            return (
                str(file_mono),
                str(file_mono),
                str(file_dual),
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=True),
            )

        return asyncio.run(yadt_translate_coro(yadt_config))


# Global setup
custom_blue = gr.themes.Color(
    c50="#E8F3FF",
    c100="#BEDAFF",
    c200="#94BFFF",
    c300="#6AA1FF",
    c400="#4080FF",
    c500="#165DFF",  # Primary color
    c600="#0E42D2",
    c700="#0A2BA6",
    c800="#061D79",
    c900="#03114D",
    c950="#020B33",
)

custom_css = """
    .secondary-text {color: #999 !important;}
    footer {visibility: hidden}
    .env-warning {color: #dd5500 !important;}
    .env-success {color: #559900 !important;}

    /* Add dashed border to input-file class */
    .input-file {
        border: 1.2px dashed #165DFF !important;
        border-radius: 6px !important;
    }

    .progress-bar-wrap {
        border-radius: 8px !important;
    }

    .progress-bar {
        border-radius: 8px !important;
    }

    .pdf-canvas canvas {
        width: 100%;
    }
    """

demo_recaptcha = """
    <script src="https://www.google.com/recaptcha/api.js?render=explicit" async defer></script>
    <script type="text/javascript">
        var onVerify = function(token) {
            el=document.getElementById('verify').getElementsByTagName('textarea')[0];
            el.value=token;
            el.dispatchEvent(new Event('input'));
        };
    </script>
    """

tech_details_string = f"""
                    <summary>Technical details</summary>
                    - GitHub: <a href="https://github.com/Byaidu/PDFMathTranslate">Byaidu/PDFMathTranslate</a><br>
                    - BabelDOC: <a href="https://github.com/funstory-ai/BabelDOC">funstory-ai/BabelDOC</a><br>
                    - GUI by: <a href="https://github.com/reycn">Rongxin</a><br>
                    - pdf2zh Version: {__version__} <br>
                    - BabelDOC Version: {babeldoc_version}
                """
cancellation_event_map = {}


# The local workspace and the public demo use the same translation handlers.
def service_fields():
    saved_service = ConfigManager.get("PDF2ZH_SERVICE")
    service = gr.Dropdown(
        label="Service" if flag_demo else "翻译服务", choices=enabled_services,
        value=saved_service if saved_service in enabled_services else enabled_services[0],
    )
    fields = [gr.Textbox(visible=False, interactive=True) for _ in range(env_field_count)]
    return service, fields


def translation_options():
    language_names = {
        "English": "英语", "Simplified Chinese": "简体中文", "Traditional Chinese": "繁体中文",
        "French": "法语", "German": "德语", "Japanese": "日语", "Korean": "韩语",
        "Russian": "俄语", "Spanish": "西班牙语", "Italian": "意大利语",
        "Turkish": "土耳其语",
    }
    languages = list(lang_map) if flag_demo else [(language_names[k], k) for k in lang_map]
    with gr.Row():
        lang_from = gr.Dropdown(label="Translate from" if flag_demo else "原文语言", choices=languages,
                                value=ConfigManager.get("PDF2ZH_LANG_FROM", "English"), min_width=105)
        lang_to = gr.Dropdown(label="Translate to" if flag_demo else "译文语言", choices=languages,
                              value=ConfigManager.get("PDF2ZH_LANG_TO", "Simplified Chinese"), min_width=105)
    page_range = gr.Radio(
        choices=list(page_map) if flag_demo else [("整本", "All"), ("首页", "First"),
                                                  ("前五页", "First 5 pages"), ("自选页码", "Others")],
        label="Pages" if flag_demo else "翻译范围", value=next(iter(page_map)),
    )
    page_input = gr.Textbox(label="Page range" if flag_demo else "页码范围",
                            placeholder="1-5, 8, 12-20", visible=False, interactive=True)
    with gr.Accordion("Open for More Experimental Options!" if flag_demo else "高级选项", open=False):
        if flag_demo:
            gr.Markdown("#### Experimental")
        threads = gr.Textbox(label="number of threads" if flag_demo else "每本请求并发",
                             value="4" if flag_demo else "12", interactive=True,
                             info="每本书可同时发出的翻译请求数。")
        skip_subset_fonts = gr.Checkbox(label="Skip font subsetting" if flag_demo else "保留完整字体",
                                        interactive=True, value=False)
        ignore_cache = gr.Checkbox(label="Ignore cache" if flag_demo else "忽略缓存，重新翻译",
                                   interactive=True, value=False,
                                   info="续译时请保持关闭，以复用已保存的页面。")
        vfont = gr.Textbox(label="Custom formula font regex (vfont)" if flag_demo else "公式字体匹配规则（正则表达式）",
                           interactive=True, value=ConfigManager.get("PDF2ZH_VFONT", ""))
        prompt = gr.Textbox(label="Custom Prompt for llm" if flag_demo else "自定义模型提示词",
                            interactive=True, visible=False)
        if flag_demo:
            mode_choice = gr.Dropdown(label="Translation Mode", choices=["fast", "precise"],
                                      value="precise", interactive=True)
    if not flag_demo:
        mode_choice = gr.Radio(label="排版模式", choices=[("精细排版", "precise"), ("快速排版", "fast")],
                               value="precise", interactive=True)
    return lang_from, lang_to, page_range, page_input, threads, skip_subset_fonts, ignore_cache, vfont, prompt, mode_choice


def render_reader_page(path, number=1):
    """Rasterize one bounded page locally, including covers and image-only pages."""
    if not path:
        return None, 1, "", gr.update(interactive=False), gr.update(interactive=False)
    try:
        with Document(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not len(pdf):
                raise ValueError
            number = max(1, min(int(number or 1), len(pdf)))
            page = pdf[number - 1]
            scale = 1600 / max(page.rect.width, page.rect.height)
            pixels = page.get_pixmap(matrix=Matrix(scale, scale), alpha=False)
            image = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
            return (image, number, f"共 {len(pdf)} 页", gr.update(interactive=number > 1),
                    gr.update(interactive=number < len(pdf)))
    except Exception:
        return None, 1, "无法预览，请检查 PDF 是否损坏或需要密码。", gr.update(interactive=False), gr.update(interactive=False)


env_field_count = max(len(translator.envs) for translator in service_map.values())
local_theme = gr.themes.Default(
    primary_hue="teal", secondary_hue="teal", neutral_hue="stone",
    font=["DM Sans", "PingFang SC", "Microsoft YaHei", "system-ui", "sans-serif"],
).set(button_primary_background_fill="#205747", button_primary_background_fill_hover="#143f33",
      button_primary_background_fill_dark="#255c4c", button_primary_background_fill_hover_dark="#306d5c")

with gr.Blocks(
    title="PDFMathTranslate - PDF Translation with preserved formats" if flag_demo else "书籍翻译工作台 · PDFMathTranslate",
    theme=gr.themes.Default(primary_hue=custom_blue, spacing_size="md", radius_size="lg") if flag_demo else local_theme,
    css=custom_css if flag_demo else Path(__file__).with_name("workspace.css").read_text(),
    head=demo_recaptcha if flag_demo else "",
) as demo:
    if flag_demo:
        gr.Markdown("# [PDFMathTranslate @ GitHub](https://github.com/Byaidu/PDFMathTranslate)")
    else:
        gr.HTML("""
          <header class="desk-head">
            <div class="desk-brand"><span class="book-mark" aria-hidden="true"><i></i><i></i><i></i></span>
              <div><div class="imprint">PDFMathTranslate</div><h1>书籍翻译工作台</h1></div>
            </div>
            <fieldset class="desk-switch"><legend>工作区</legend>
              <label><input type="radio" name="desk-view" value="compose" checked>新建翻译</label>
              <label><input type="radio" name="desk-view" value="jobs">翻译任务</label>
              <label><input type="radio" name="desk-view" value="reader">文档预览</label>
            </fieldset>
          </header>""")
    gr.HTML('<div id="pdf2zh-wake-notice" role="status"></div>', elem_id="wake-wrap")
    demo.load(fn=None, js=Path(__file__).with_name("wake_notice.js").read_text())

    if flag_demo:
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## File | < 5 MB")
                file_type = gr.Radio(choices=["File", "Link"], label="Type", value="File")
                file_input = gr.File(label="File", file_types=[".pdf", ".doc", ".docx"],
                                     type="filepath", elem_classes=["input-file"])
                link_input = gr.Textbox(label="Link", visible=False, interactive=True)
                scan_directory_btn = gr.Button("查看目录翻译队列", visible=False)
                local_source_path = gr.Textbox(visible=False)
                library_root = gr.Textbox(visible=False)
                gr.Markdown("## Option")
                service, envs = service_fields()
                (lang_from, lang_to, page_range, page_input, threads, skip_subset_fonts,
                 ignore_cache, vfont, prompt, mode_choice) = translation_options()
                output_title = gr.Markdown("## Translated", visible=False)
                output_file_mono = gr.File(label="下载译文（仅中文）", visible=False)
                output_file_dual = gr.File(label="下载译文（双语）", visible=False)
                recaptcha_response = gr.Textbox(label="reCAPTCHA Response", elem_id="verify", visible=False)
                gr.HTML('<div id="recaptcha-box"></div>')
                translation_status = gr.Markdown(visible=False)
                gr.Markdown("本机网页的 Google 翻译使用浏览器原生请求（参考 Readest），请保持网页打开。按每本书的设置限制请求并发；遇到限流、连接失败或超时自动减半并发，最低为 1，并重试失败段落（最多 2 次）。持续失败则停止并保留进度，不设置冷却时间，可随时手动重试。")
                gr.Markdown("precise 会兼容封面和图片页；纯图片中没有文字图层的内容仍需先做 OCR，不能保证自动译出。")
                translate_btn = gr.Button("Translate", variant="primary")
                cancellation_btn = gr.Button("Cancel")
                gr.Markdown(tech_details_string, elem_classes=["secondary-text"])
            with gr.Column(scale=2):
                gr.Markdown("## Preview")
                preview = PDF(label="Document Preview", visible=True, height=2000)
    else:
        with gr.Row(elem_id="desk-layout"):
            with gr.Column(elem_classes="desk-card", elem_id="desk-compose"):
                gr.Markdown("## 新建翻译")
                with gr.Column(min_width=0, elem_id="desk-fields"):
                    file_type = gr.Radio(choices=[("本地文件", "File"), ("文件链接", "Link"), ("整个目录", "Directory")],
                                         label="书籍来源", show_label=False, value="File", elem_id="desk-source")
                    file_input = gr.File(label="待提交的 PDF（× 只清空选择）", file_types=[".pdf"], type="filepath", elem_id="desk-upload")
                    link_input = gr.Textbox(label="PDF 下载链接", visible=False, interactive=True)
                    with gr.Row(visible=False) as directory_actions:
                        choose_directory_btn = gr.Button("选择本机文件夹", min_width=120)
                        scan_directory_btn = gr.Button("查看目录中的书籍", min_width=120)
                    directory_listing = gr.Markdown(visible=False)
                    with gr.Accordion("原书路径与保存位置", open=False, elem_id="source-paths") as source_paths:
                        local_source_path = gr.Textbox(label="原书完整路径", placeholder="/Users/…/书名.pdf",
                            info="填写路径即可直接翻译，并将译文保存到原书旁。")
                        library_root = gr.Textbox(label="自动查找原书的目录",
                            value=ConfigManager.get("PDF2ZH_LIBRARY_ROOT", str(Path.home() / "Desktop" / "世界书差")),
                            info="上传后在此目录及子目录匹配原书。两个路径均留空时保存到项目目录。")
                    with gr.Accordion("翻译设置", open=False) as settings_panel:
                        service, envs = service_fields()
                        if local_plan:
                            with gr.Group(visible=False) as account_controls:
                                login = gr.Button("使用 ChatGPT 登录")
                                account_status = gr.Textbox(label="会员授权", interactive=False)

                            def login_plan():
                                from pdf2zh.chatgpt_plan import request
                                try:
                                    models = request("login")
                                except ValueError as error:
                                    return str(error)
                                return "授权成功。可用模型：" + "、".join(models)

                            gr.on([service.change, demo.load],
                                  lambda selected: gr.update(visible=selected == PLAN_SERVICE),
                                  service, account_controls, queue=False)
                            login.click(login_plan, outputs=account_status, api_name=False)
                        with gr.Group(visible=False) as reference_options:
                            glossary_file = gr.File(label="本书术语表（可选 CSV）",
                                                    file_types=[".csv"], type="filepath")
                            gr.Markdown("翻译自动参考上一段原文。术语表使用 UTF-8 CSV，表头为 source,target。目录任务共用所选术语表。")

                        def glossary_visibility(selected):
                            return gr.update(visible=service_map[selected].name in ("hunyuan-local", "openai", "chatgpt-plan"))

                        gr.on([service.change, demo.load], glossary_visibility, service,
                              reference_options, queue=False)
                        (lang_from, lang_to, page_range, page_input, threads, skip_subset_fonts,
                         ignore_cache, vfont, prompt, mode_choice) = translation_options()
                with gr.Row(elem_id="desk-submit"):
                    translate_btn = gr.Button("开始翻译", variant="primary", min_width=105)
                    add_book_btn = gr.UploadButton("＋ 添加另一本并翻译", file_types=[".pdf"], type="filepath",
                                                   min_width=145, elem_id="desk-add")
                gr.Markdown("添加另一本时，选好 PDF 即按当前设置加入队列。", elem_classes="desk-note")
                recaptcha_response = gr.Textbox(visible=False)
            with gr.Column(elem_classes="desk-card", elem_id="desk-jobs"):
                gr.Markdown("## 翻译任务")
                book_limit = gr.Slider(1, 4, step=1, value=local_jobs.limit, label="同时翻译本数",
                                       info="有空位时自动开始下一本。")
                picker = gr.Radio(choices=[], label="选择书籍查看进度", show_label=False,
                                  interactive=True, elem_id="pdf2zh-book-list")
                gr.HTML('<p class="queue-empty">暂无任务，提交的书籍会显示在这里。</p>', elem_id="desk-queue-empty")
                translation_status = gr.HTML(visible=False, elem_id="desk-status")
                with gr.Row(elem_id="desk-job-actions"):
                    pause_btn = gr.Button("暂停翻译", visible=False, min_width=105)
                    resume_btn = gr.Button("续译／恢复同账号队列", visible=False, min_width=130)
                    cancellation_btn = gr.Button("取消选中任务", min_width=105, elem_id="desk-cancel")
                    remove_btn = gr.Button("移除任务并将工作台译文移到废纸篓" if sys.platform == "darwin" else "从列表移除", visible=False, min_width=105)
                cancel_group_btn = gr.Button("取消整个目录批次", visible=False)
                remembered = gr.BrowserState(default_value=None)
                output_title = gr.Markdown("### 下载译文", visible=False)
                output_file_mono = gr.File(label="单语译本", visible=False, interactive=False)
                output_file_dual = gr.File(label="双语对照本", visible=False, interactive=False)
            with gr.Column(min_width=0, elem_id="desk-reader", elem_classes="desk-card"):
                gr.Markdown("## 文档预览")
                gr.HTML("""<div class="reader-empty"><span class="paper-pair" aria-hidden="true"></span>
                    <strong>等待预览</strong><p>选择 PDF 或已有任务后，在这里翻页查看。</p></div>""",
                        elem_id="desk-reader-empty")
                # Keep the file-valued API output; the visible reader only loads the selected page.
                preview = gr.File(visible=False, interactive=False, type="filepath", label="预览文档")
                reader_image = gr.Image(label="当前书页", show_label=False, interactive=False,
                                        show_download_button=False, format="png", elem_id="desk-page")
                with gr.Row(elem_id="desk-pages"):
                    previous_page = gr.Button("上一页", interactive=False, min_width=65)
                    page_number = gr.Number(value=1, precision=0, label="跳转到页（回车）",
                                            min_width=48, interactive=True, container=False)
                    next_page = gr.Button("下一页", interactive=False, min_width=65)
                    page_count = gr.Markdown(elem_id="desk-page-count")
                reader_outputs = [reader_image, page_number, page_count, previous_page, next_page]
                for event, callback, inputs in (
                    (preview.change, render_reader_page, [preview]),
                    (page_number.submit, render_reader_page, [preview, page_number]),
                    (previous_page.click, lambda path, n: render_reader_page(path, (n or 1) - 1), [preview, page_number]),
                    (next_page.click, lambda path, n: render_reader_page(path, (n or 1) + 1), [preview, page_number]),
                ):
                    event(callback, inputs, reader_outputs, concurrency_id="reader", show_progress="hidden")
        gr.HTML(f"""<div class="desk-foot"><span>Google 翻译期间，请保持网页打开。</span>
              <a href="https://github.com/Byaidu/PDFMathTranslate">PDFMathTranslate {__version__} ↗</a>
              <a href="https://github.com/funstory-ai/BabelDOC">BabelDOC {babeldoc_version} ↗</a></div>""")

    if not flag_demo:
        def summarize_settings(provider, source, target, mode, pages):
            def caption(component, value):
                return next((label for label, choice in component.choices if choice == value), value)
            labels = [provider, f"{caption(lang_from, source)} → {caption(lang_to, target)}",
                      caption(mode_choice, mode), caption(page_range, pages)]
            return gr.update(label="翻译设置 · " + " · ".join(labels))

        summary_inputs = [service, lang_from, lang_to, mode_choice, page_range]
        demo.load(summarize_settings, summary_inputs, settings_panel, queue=False)
        gr.on([field.input for field in summary_inputs], summarize_settings,
              summary_inputs, settings_panel, queue=False, show_progress="hidden")

    envs.append(prompt)

    def on_select_service(service):
        translator = service_map[service]
        _envs = []
        for i in range(env_field_count + 1):
            _envs.append(gr.update(visible=False, value=""))
        for i, env in enumerate(translator.envs.items()):
            label = env[0]
            value = ConfigManager.get_env_by_translatername(
                translator, env[0], env[1]
            )
            visible = True
            if hidden_gradio_details:
                if (
                    "MODEL" not in str(label).upper()
                    and value
                    and hidden_gradio_details
                ):
                    visible = False
                # Hidden Keys From Gradio
                if "API_KEY" in label.upper():
                    value = "***"  # We use "***" Present Real API_KEY
            _envs[i] = gr.update(
                visible=visible,
                label="会员模型（留空自动选择）" if translator is ChatGPTPlanTranslator else label,
                value=value,
                type="password" if "API_KEY" in label.upper() else "text",
            )
        _envs[-1] = gr.update(visible=translator.CustomPrompt)
        return _envs

    def on_select_filetype(file_type):
        fields = (
            gr.update(visible=file_type == "File"),
            gr.update(visible=file_type in ("Link", "Directory"),
                      label="批量翻译目录（按文件名顺序，不含子目录）" if file_type == "Directory" else ("Link" if flag_demo else "PDF 下载链接"),
                      placeholder="/Users/…/书籍目录" if file_type == "Directory" else "https://…"),
            gr.update(visible=file_type == "Directory"),
            gr.update(visible=file_type == "File" and not flag_demo),
            gr.update(visible=file_type == "File" and not flag_demo),
        )

        if flag_demo:
            return fields
        return (*fields, gr.update(visible=file_type == "File"), gr.update(value="", visible=False))

    def on_select_page(choice):
        if choice == "Others":
            return gr.update(visible=True)
        else:
            return gr.update(visible=False)

    def on_vfont_change(value):
        ConfigManager.set("PDF2ZH_VFONT", value)
        return value

    page_range.select(on_select_page, page_range, page_input)
    service.select(
        on_select_service,
        service,
        envs,
    )
    demo.load(on_select_service, inputs=service, outputs=envs)
    if not flag_demo:
        library_root.change(lambda value: ConfigManager.set("PDF2ZH_LIBRARY_ROOT", value), inputs=library_root)
        book_limit.input(set_book_limit, book_limit, queue=False)
        service.input(
            lambda value: ConfigManager.set("PDF2ZH_SERVICE", value),
            inputs=service, outputs=None, queue=False,
        )
        for index, field in enumerate(envs[:env_field_count]):
            field.input(
                lambda selected, value, index=index: save_service_setting(selected, index, value),
                inputs=[service, field], outputs=None, queue=False,
                trigger_mode="always_last",
            )
    vfont.change(on_vfont_change, inputs=vfont, outputs=None)
    file_type.select(
        on_select_filetype,
        file_type,
        [file_input, link_input, scan_directory_btn if flag_demo else directory_actions, local_source_path, library_root]
        + ([] if flag_demo else [source_paths, directory_listing]),
        js=(
            f"""
            (a,b)=>{{
                try{{
                    grecaptcha.render('recaptcha-box',{{
                        'sitekey':'{client_key}',
                        'callback':'onVerify'
                    }});
                }}catch(error){{}}
                return [a];
            }}
            """
            if flag_demo
            else ""
        ),
    )

    # Event handlers
    def preview_upload(path, page_state):
        if local_jobs.snapshot(page_state.get("book"))[1]:
            return gr.skip()
        return path

    state = gr.State({"session_id": None})
    file_input.upload(
        (lambda x: x) if flag_demo else preview_upload,
        inputs=file_input if flag_demo else [file_input, state],
        outputs=preview,
        js=(
            f"""
            (a,b)=>{{
                try{{
                    grecaptcha.render('recaptcha-box',{{
                        'sitekey':'{client_key}',
                        'callback':'onVerify'
                    }});
                }}catch(error){{}}
                return [a];
            }}
            """
            if flag_demo
            else ""
        ),
    )

    if not flag_demo:
        file_input.clear(lambda page_state: preview_upload(None, page_state),
                         inputs=state, outputs=preview, queue=False)

    def preview_directory(value):
        from pdf2zh.directory_queue import discover_pdfs
        try:
            root, files = discover_pdfs(value)
            message = f"目录：{root}\n\n共 {len(files)} 本原始 PDF，按以下顺序排队（不含子目录）：\n\n"
            message += "\n\n".join(f"{i}. {p.name}" for i, p in enumerate(files, 1))
            return gr.update(value=message, visible=True)
        except Exception as error:
            return gr.update(value=str(error), visible=True)

    scan_directory_btn.click(preview_directory, inputs=link_input, outputs=translation_status if flag_demo else directory_listing)

    if not flag_demo:
        def select_directory(current, request: gr.Request):
            from pdf2zh.folder_picker import choose_folder
            import subprocess

            if (not request or request.url.hostname not in ("localhost", "127.0.0.1", "::1")
                    or request.client.host not in ("127.0.0.1", "::1")):
                raise gr.Error("请在本机浏览器打开工作台以选择文件夹，或直接填写目录路径。")
            try:
                path = choose_folder(current)
            except (OSError, ValueError, subprocess.SubprocessError):
                raise gr.Error("无法打开系统文件夹选择窗口，可以直接填写目录路径。") from None
            if path is None:
                return gr.skip(), gr.skip()
            return path, preview_directory(path)

        choose_directory_btn.click(select_directory, inputs=link_input,
                                   outputs=[link_input, directory_listing], api_name=False,
                                   concurrency_limit=1, show_progress="hidden")
        link_input.input(lambda: gr.update(visible=False), outputs=directory_listing, queue=False)

    translation_outputs = [
        output_file_mono, preview, output_file_dual,
        output_file_mono, output_file_dual, output_title, translation_status,
    ]
    if not flag_demo:
        # Restore form fields separately; only the selected book owns the job preview.
        def restore_form_and_preview():
            file_path, _, original = restore_gui_file()
            preview_value = gr.skip() if local_jobs.snapshot(None)[1] else file_path
            return file_path, preview_value, original
        demo.load(restore_form_and_preview, outputs=[file_input, preview, local_source_path], queue=False)
        translation_outputs = [output_file_mono, preview, output_file_dual, output_title, translation_status]
        book_outputs = [picker, resume_btn, cancel_group_btn, remembered, remove_btn, pause_btn, *translation_outputs]
        demo.load(poll_books, inputs=[state, remembered], outputs=book_outputs, queue=False)
        gr.Timer(1).tick(poll_books, inputs=[state, remembered], outputs=book_outputs,
                         queue=False, show_progress="hidden")
        picker.input(choose_book, [picker, state], book_outputs, queue=False)
        pause_btn.click(pause_selected, [picker, state], book_outputs, queue=False)
        resume_btn.click(selected_action, [picker, state], book_outputs, queue=False)
        remove_btn.click(remove_selected, [picker, state, file_input, local_source_path],
                         [*book_outputs, file_input, local_source_path], queue=False)
        cancel_group_btn.click(lambda key, state: selected_action(key, state, directory=True),
                               [picker, state], book_outputs, queue=False)

        def legacy_poll(page_state):
            _, job = local_jobs.snapshot(page_state.get("book"))
            if not job:
                return (gr.skip(),) * 7
            mono, doc, dual, title, status = book_details(page_state, job)
            return mono, doc, dual, gr.skip(), gr.skip(), title, status

        def legacy_cancel(page_state):
            local_jobs.cancel_selection(page_state.get("book"))

        # Keep programmatic local clients working without firing duplicate page events.
        for name, callback, inputs, outputs in (
            ("restore_gui_file", restore_gui_file, [], [file_input, preview, local_source_path]),
            ("poll_local_job", legacy_poll, [state], [output_file_mono, preview, output_file_dual,
                                                      output_file_mono, output_file_dual, output_title, translation_status]),
            ("stop_translate_file", legacy_cancel, [state], []),
        ):
            demo.default_config.set_event_trigger([], callback, inputs, outputs, api_name=name, queue=False)

    options = [service, lang_from, lang_to, page_range, page_input, prompt, threads,
               skip_subset_fonts, ignore_cache, vfont, mode_choice]
    if not flag_demo:
        add_book_btn.upload(
            add_another_book, [add_book_btn, *options, library_root, state, glossary_file, *envs[:env_field_count]],
            translation_outputs, queue=False, show_progress="hidden",
        )

    translate_btn.click(
        translate_file if flag_demo else start_local_translation,
        inputs=[file_type, file_input, link_input, *options, recaptcha_response if flag_demo else glossary_file,
                local_source_path, library_root, state, *envs],
        outputs=translation_outputs,
        queue=flag_demo,
        show_progress="hidden" if not flag_demo else "minimal",
    ).then(lambda: None, js="()=>{grecaptcha.reset()}" if flag_demo else "")

    cancellation_btn.click(
        stop_translate_file if flag_demo else stop_selected,
        inputs=[state] if flag_demo else [picker],
        queue=False,
    )


def parse_user_passwd(file_path: str) -> tuple:
    """
    Parse the user name and password from the file.

    Inputs:
        - file_path: The file path to read.
    Outputs:
        - tuple_list: The list of tuples of user name and password.
        - content: The content of the file
    """
    tuple_list = []
    content = ""
    if not file_path:
        return tuple_list, content
    if len(file_path) == 2:
        try:
            with open(file_path[1], "r", encoding="utf-8") as file:
                content = file.read()
        except FileNotFoundError:
            print(f"Error: File '{file_path[1]}' not found.")
    try:
        with open(file_path[0], "r", encoding="utf-8") as file:
            tuple_list = [
                tuple(line.strip().split(",")) for line in file if line.strip()
            ]
    except FileNotFoundError:
        print(f"Error: File '{file_path[0]}' not found.")
    return tuple_list, content


def _has_ipv6() -> bool:
    """Check whether the system can bind an IPv6 socket."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.close()
        return True
    except OSError:
        return False


def setup_gui(
    share: bool = False, auth_file: list = ["", ""], server_port=7860
) -> None:
    """
    Setup the GUI with the given parameters.

    Inputs:
        - share: Whether to share the GUI.
        - auth_file: The file path to read the user name and password.

    Outputs:
        - None
    """
    user_list, html = parse_user_passwd(auth_file)
    if not share and not flag_demo:
        from pdf2zh.google_browser import start_browser_bridge
        demo.js, demo._google_browser_server = start_browser_bridge(server_port)

    auth_kwargs = {}
    if len(user_list) > 0:
        auth_kwargs = {"auth": user_list, "auth_message": html}

    if flag_demo:
        demo.launch(server_name="0.0.0.0", max_file_size="5mb", inbrowser=True)
        return

    local_jobs.open_store(BOOK_STORAGE)
    auth_kwargs["blocked_paths"] = [str(local_jobs.store.directory)]

    if local_plan:
        if share:
            raise ValueError("会员登录仅在本机工作台开放。")
        demo.launch(server_name="127.0.0.1", debug=True, inbrowser=True,
                    share=False, server_port=server_port, **auth_kwargs)
        return

    # Try binding addresses in order: "::" accepts both IPv4+IPv6 on most
    # dual-stack systems, "0.0.0.0" is IPv4-only, "127.0.0.1" is loopback,
    # and finally fall back to Gradio's share mode.
    bind_addresses = []
    if _has_ipv6():
        bind_addresses.append("[::]")
    bind_addresses.append("0.0.0.0")
    bind_addresses.append("127.0.0.1")

    for addr in bind_addresses:
        try:
            demo.launch(
                server_name=addr,
                debug=True,
                inbrowser=True,
                share=share,
                server_port=server_port,
                **auth_kwargs,
            )
            return
        except Exception:
            print(
                f"Error launching GUI using {addr}.\n"
                "This may be caused by global mode of proxy software."
            )

    # Last resort: let Gradio create a share link
    demo.launch(
        debug=True,
        inbrowser=True,
        share=True,
        server_port=server_port,
        **auth_kwargs,
    )


# For auto-reloading while developing
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    setup_gui()
