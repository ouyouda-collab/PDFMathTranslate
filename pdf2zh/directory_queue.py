"""Sequential directory jobs with durable completion records; never rename inputs."""
import asyncio
import hashlib
import json
from pathlib import Path
import re
import threading
import uuid

from pdf2zh.local_output import digest

_locks = {}
_guard = threading.Lock()
_TRANSLATED = re.compile(r"(?:[.\-](?:mono|dual|仅中文|双语))(?:-(?:修复版|\d+))*$", re.I)


def discover_pdfs(directory):
    value = (directory or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    if not value:
        raise ValueError("请先选择本机文件夹或填写目录路径。")
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("批量翻译目录不存在，请填写本机文件夹的完整路径。")
    files = [p for p in root.iterdir()
             if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".pdf"
             and not p.name.startswith(".") and not _TRANSLATED.search(p.stem)]
    def order(path):
        return [int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)", path.name)]
    return root, sorted(files, key=order)


def save_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def directory_report_path(root, options, storage=Path("pdf2zh_files/.directory-queues")):
    identity = json.dumps([str(root), options], sort_keys=True, ensure_ascii=False, default=str)
    return Path(storage) / (hashlib.sha256(identity.encode()).hexdigest() + ".json")


def read_report(path):
    try:
        data = json.loads(Path(path).read_text())
        if isinstance(data.get("books"), dict):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return {"books": {}}


def completed_outputs_match(record, source_hash, *, require_text=False, pages=None):
    if record.get("status") != "done" or record.get("source_hash") != source_hash:
        return False
    outputs = record.get("outputs", [])
    if len(outputs) != 2:
        return False
    try:
        if require_text:
            from pymupdf import Document
            from pdf2zh.gui_errors import parse_page_range
            with Document(outputs[0]["path"]) as mono:
                selected = parse_page_range(pages, len(mono)) if isinstance(pages, str) else pages
                if not any(mono[n].get_text().strip() for n in
                           (range(len(mono)) if selected is None else selected) if 0 <= n < len(mono)):
                    return False
        return all(digest(item["path"]).hex() == item["sha256"] for item in outputs)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        return False


def run_queue(directory, options, translate_one, cancelled, on_update,
              format_error, should_pause, storage=Path("pdf2zh_files/.directory-queues"),
              ignore_cache=False):
    root, files = discover_pdfs(directory)
    if not files:
        raise ValueError("该目录没有待翻译的原始 PDF（不含子目录，已排除译文文件）。")
    # Store a hash only: provider credentials/options never enter the report.
    path = directory_report_path(root, options, storage)
    with _guard:
        lock = _locks.setdefault(str(root), threading.Lock())
    if not lock.acquire(False):
        raise ValueError("该目录的批量翻译正在运行，请等待完成或先取消。")
    try:
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            report = {"directory": str(root), "books": {}}
        previous = report.get("books", {})
        report = {"directory": str(root), "books": {}, "state": "running"}
        for number, source in enumerate(files, 1):
            if cancelled.is_set():
                report["state"] = "cancelled"
                break
            name = source.name
            record = {"status": "running"}
            report["books"][name] = record
            on_update(number, len(files), source, report)
            try:
                source_hash = digest(source).hex()
                if not ignore_cache and completed_outputs_match(previous.get(name, {}), source_hash):
                    record.update(previous[name], reused=True)
                else:
                    save_report(path, {**report, "books": {**previous, **report["books"]}})
                    outputs = translate_one(source, number, len(files))
                    if len(outputs) != 2:
                        raise RuntimeError("本书未生成完整的两个译文文件。")
                    record.update(status="done", source_hash=source_hash, outputs=[
                        {"path": str(Path(p).resolve()), "sha256": digest(p).hex()} for p in outputs
                    ], reused=False)
            except asyncio.CancelledError:
                record.update(status="cancelled")
                report["state"] = "cancelled"
                break
            except Exception as error:
                record.update(status="failed", error=format_error(error))
                if should_pause(error):
                    report["state"] = "paused"
                    break
            finally:
                save_report(path, {**report, "books": {**previous, **report["books"]}})
                on_update(number, len(files), source, report)
        if report["state"] == "running":
            report["state"] = "finished"
        report["total"] = len(files)
        report["report_path"] = str(path.resolve())
        save_report(path, {**report, "books": {**previous, **report["books"]}})
        return report
    finally:
        lock.release()


def summary(report):
    books = report["books"]
    done = sum(r["status"] == "done" for r in books.values())
    failed = sum(r["status"] == "failed" for r in books.values())
    label = {"running": "批量翻译中", "finished": "批量处理结束",
             "paused": "批量翻译已暂停", "cancelled": "批量翻译已取消"}[report["state"]]
    lines = [f'{label}：成功 {done} 本，失败 {failed} 本，共 {report.get("total", len(books))} 本。']
    # Put actionable failures before the potentially long completed list.
    ordered = sorted(books.items(), key=lambda item: item[1]["status"] != "failed")
    for name, r in ordered:
        mark = {"done": "完成（复用）" if r.get("reused") else "完成", "failed": "失败",
                "running": "处理中", "cancelled": "已取消"}[r["status"]]
        lines.append(f"{mark}：{name}")
        if r.get("error"):
            lines.append(r["error"])
    if report["state"] in ("paused", "cancelled"):
        lines.append("保持目录和设置，再次点击 Translate 可继续；不要勾选 Ignore cache。")
    lines.append("译文已保存到原书同目录。")
    return "\n\n".join(lines)
