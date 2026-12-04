"""One local GUI book, executed in its own interpreter. stdout is an event pipe."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading

from filelock import FileLock

from pdf2zh.gui_jobs import secret_field


def translate_book(book, emit):
    from pymupdf import Document
    from pdf2zh.checkpoints import translate_with_checkpoints
    from pdf2zh.disk_recovery import retry_disk_write
    from pdf2zh.config import ConfigManager
    from pdf2zh.directory_queue import completed_outputs_match, read_report
    from pdf2zh.gui_errors import parse_page_range
    from pdf2zh.kernel import KernelRegistry
    from pdf2zh.kernel.protocol import TranslateRequest
    from pdf2zh.local_output import digest, save_beside_source

    source = Path(book["source"])
    output = Path(book["output"])
    def report_disk(message):
        emit(dict(type="progress", stage=message))

    retry_disk_write(lambda: output.mkdir(parents=True, exist_ok=True), output, report_disk)
    original = book["original"]
    args = book["request"].copy()
    with Document(source) as document:
        if document.needs_pass:
            raise ValueError("PDF 需要密码才能打开，请先解密后重试。")
        count = len(document)
    pages = args["pages"]
    if isinstance(pages, str):
        pages = parse_page_range(pages, count)
    elif pages:
        pages = [p for p in pages if p < count]
    args["pages"] = pages
    total = len(pages) if pages is not None else count
    emit(dict(type="progress", stage="正在核对原书与已保存的分页。"))
    if book.get("report") and not args["ignore_cache"]:
        for report in dict.fromkeys((book["report"], book.get("previous_report"))):
            record = read_report(report)["books"].get(source.name, {}) if report else {}
            if completed_outputs_match(record, book["source_hash"],
                                       require_text=book["mode"] == "precise", pages=pages):
                break
        else:
            record = None
        if record:
            outputs = []
            for suffix, item in zip(("仅中文", "双语"), record["outputs"]):
                # Gradio serves only workspace artifacts, not arbitrary source directories.
                destination = output / f"{source.stem}-{suffix}.pdf"
                def copy_result():
                    with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
                        temporary = Path(tmp.name)
                    try:
                        shutil.copyfile(item["path"], temporary)
                        os.replace(temporary, destination)
                    finally:
                        temporary.unlink(missing_ok=True)
                retry_disk_write(copy_result, output, report_disk)
                outputs.append(str(destination))
            return dict(type="done", outputs=outputs, record=record, saved=f"{total}/{total}",
                        message="处理完成，已复用原目录中校验一致的两份译文。")

    ConfigManager.use_worker_settings(book.get("config", {}))
    kernel = KernelRegistry.get(book["mode"])
    if kernel.name == "fast" and book.get("model_path"):
        from pdf2zh.doclayout import ModelInstance, OnnxModel, set_backend
        set_backend(book.get("backend") or "auto")
        ModelInstance.value = OnnxModel(book["model_path"])
    request = TranslateRequest(files=[str(source)], output=str(output), **args)

    def checkpoint(message):
        saved = re.search(r"已自动保存 (\d+/\d+) 页", message)
        emit(dict(type="progress", checkpoint=message, saved=saved[1] if saved else ""))

    def progress(event):
        if isinstance(event, dict) and "overall_progress" in event:
            emit(dict(type="progress", stage=event.get("stage", ""), percent=event["overall_progress"]))

    legacy = [book["storage"]]
    if original:
        path_hash = hashlib.sha256(original.encode()).hexdigest()[:16]
        legacy.insert(0, Path(book["storage"]) / "directory-books" / path_hash)
    scope = nullcontext()
    if request.service == "hunyuan-local":
        from pdf2zh.hunyuan_local import book_model
        emit(dict(type="progress", stage="正在加载本机腾讯混元模型。"))
        scope = book_model()
    with scope:
        results = translate_with_checkpoints(kernel, request, callback=progress,
                                             on_checkpoint=checkpoint, legacy_outputs=legacy,
                                             fresh_run=book.get("fresh_run"))
    outputs = [results[0].mono_pdf, results[0].dual_pdf]
    saved = outputs
    if original:
        saved = save_beside_source(original, zip(("mono", "dual"), outputs), notify=report_disk)
    record = dict(status="done", source_hash=book["source_hash"], outputs=[
        {"path": str(path), "sha256": digest(path).hex()} for path in saved])
    return dict(type="done", outputs=list(map(str, outputs)), record=record, saved=f"{total}/{total}",
                message="处理完成，译文已保存。")


def _stop_on_disconnect():
    # The supervisor keeps the write end open while the book is running.
    if not os.read(0, 1):
        if os.name == "posix":
            import signal
            os.killpg(os.getpid(), signal.SIGKILL)
        else:
            import subprocess
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(os.getpid())])


def main():
    # Native PDF and model libraries print to stdout too. Reserve a private fd.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as channel:
        # A suspended or unread PTY can block a book forever just printing
        # diagnostics. The GUI consumes progress and errors on channel.
        # Leave explicit file redirections intact for diagnostic launches.
        if os.isatty(2):
            with tempfile.TemporaryFile() as diagnostics:
                os.dup2(diagnostics.fileno(), 2)
        os.dup2(2, 1)
        def emit(event):
            print(json.dumps(event, ensure_ascii=False), file=channel, flush=True)
        if os.environ.get("PDF2ZH_SUPERVISOR_PIPE"):
            book = json.loads(sys.stdin.readline())
            threading.Thread(target=_stop_on_disconnect, daemon=True).start()
        else:
            book = json.load(sys.stdin)
        try:
            with FileLock(Path(book["storage"]) / (".worker-" + Path(book["output"]).name + ".lock")):
                emit(translate_book(book, emit))
        except Exception as exc:
            from pdf2zh.gui_errors import describe_translation_error, account_failure
            secrets = [v for k, v in book["request"]["envs"].items() if secret_field(k)]
            emit(dict(type="error", message=describe_translation_error(exc, book["service"], secrets),
                      pause_account=account_failure(exc)))


if __name__ == "__main__":
    main()
