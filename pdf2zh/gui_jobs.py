"""Scheduling and durable inputs for the local web interface."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from pdf2zh.directory_queue import completed_outputs_match, read_report, save_report
from pdf2zh.local_output import digest
from pdf2zh.disk_recovery import retry_disk_write
from pdf2zh.job_store import JobStore, fingerprint, restore_credentials, secret_field

logger = logging.getLogger(__name__)
ACTIVE = {"queued", "paused", "running", "pausing", "held", "cancelling"}
REMOVABLE = {"cancelled", "failed", "done"}
LABELS = {"queued": "排队中", "paused": "待恢复", "running": "翻译中", "cancelling": "正在取消",
          "pausing": "正在暂停", "held": "已暂停", "cancelled": "已取消", "failed": "失败", "done": "已完成"}
HOLD_MESSAGE = "已暂停。点击「继续翻译」后，将从已保存的进度继续。"


def account_key(service, envs):
    fields = {k: v for k, v in envs.items() if secret_field(k) or
              k.endswith(("_URL", "_HOST", "_ENDPOINT", "_GROUP_ID"))}
    return fingerprint([service, fields])


def stage_input(path, origin, storage):
    """Hash the exact bytes being copied; queued jobs never read a changing original."""
    path = Path(path)
    storage = Path(storage).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=storage, prefix=".input-", delete=False) as f:
        temporary = Path(f.name)
        try:
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            identity = fingerprint([origin, path.name, digest.hexdigest()])
            dest = storage / "inputs" / identity / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)
    return dest, identity, digest.hexdigest()


@dataclass(eq=False)
class DirectoryBatch:
    report: Path
    cancelled: threading.Event = field(default_factory=threading.Event)


@dataclass
class Book:
    key: str
    name: str
    account: str
    payload: dict = field(repr=False)
    groups: set = field(default_factory=set)
    single: bool = False
    status: str = "queued"
    stage: str = ""
    checkpoint: str = ""
    saved: str = ""
    percent: float = 0
    outputs: list = field(default_factory=list)
    saved_paths: list = field(default_factory=list)
    record: dict = field(default_factory=dict)
    started: float = 0
    cancel: threading.Event = field(default_factory=threading.Event)


class BookFailure(Exception):
    def __init__(self, message, pause_account=False):
        super().__init__(message)
        self.pause_account = pause_account


def stop_book_process(proc):
    if os.name == "posix":
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif proc.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.poll() is None:
            proc.kill()


def run_book(payload, cancelled, update):
    """Only the private stdin pipe carries credentials. Each book owns a process tree."""
    temp = retry_disk_write(lambda: tempfile.TemporaryDirectory(prefix="pdf2zh-book-"),
                            tempfile.gettempdir(), lambda message: update({"stage": message}), cancelled)
    with temp as tmp:
        env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp, PDF2ZH_BOOK_WORKER="1",
                   PDF2ZH_SUPERVISOR_PIPE="1",
                   PDF2ZH_BOOK_SETUP_LOCK=str(Path(payload["storage"]) / ".precise-setup.lock"),
                   PDF2ZH_BOOK_CACHE=str(Path(payload["output"]) / ".translation-cache"))
        with subprocess.Popen(
            [sys.executable, "-m", "pdf2zh.book_worker"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env,
            start_new_session=os.name == "posix",
        ) as proc:
            finished = threading.Event()

            def watch_cancel():
                while not finished.wait(.1):
                    if cancelled.is_set():
                        stop_book_process(proc)
                        return

            watcher = threading.Thread(target=watch_cancel, daemon=True)
            watcher.start()
            result = None
            try:
                json.dump(payload, proc.stdin)
                proc.stdin.write("\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    event = json.loads(line)
                    if event["type"] == "error":
                        raise BookFailure(event["message"], event["pause_account"])
                    if event["type"] == "done":
                        result = event
                    else:
                        update(event)
                if cancelled.is_set():
                    raise asyncio.CancelledError()
                if proc.wait() or result is None:
                    raise BookFailure("本书的工作进程意外退出，可从已保存的页数续译。")
                return result
            finally:
                finished.set()
                watcher.join()
                # Also reap descendants left by a crashed native translation kernel.
                stop_book_process(proc)


class BookJobs:
    def __init__(self, limit=2, runner=run_book):
        self.lock = threading.RLock()
        self.books = {}
        self.paused = {}
        self.workers = set()
        self.runner = runner
        self.limit = self.valid_limit(limit)
        self.store = None
        self.stopping = False

    def open_store(self, storage):
        """Start recovery only in the local GUI process, never on module import."""
        with self.lock:
            if self.store is not None:
                return
            store = JobStore(storage)
            try:
                self.books = store.load()
            except BaseException:
                store.lock.release()
                raise
            self.store = store
            self._dispatch()

    def _save(self):
        if self.store is not None:
            self.store.save(self.books)

    @staticmethod
    def valid_limit(value):
        try:
            return max(1, min(4, int(value)))
        except (ValueError, TypeError):
            return 2

    def set_limit(self, value):
        with self.lock:
            self.limit = self.valid_limit(value)
            self._dispatch()

    def submit(self, book, group=None):
        with self.lock:
            finished = self.books.get(book.key)
            if not finished or finished.status != "done" or book.payload["request"].get("ignore_cache"):
                finished = None
        # Hash large files outside the scheduler lock. Recheck the identity after
        # hashing in case another submission started a fresh translation.
        if finished:
            sha = book.payload.get("source_hash")
            if not completed_outputs_match(finished.record, sha, require_text=book.payload["mode"] == "precise",
                                           pages=book.payload["request"].get("pages")):
                finished = None
            else:
                try:
                    for path, saved in zip(finished.outputs, finished.record["outputs"], strict=True):
                        if path != saved["path"] and digest(path).hex() != saved["sha256"]:
                            finished = None
                            break
                except (OSError, ValueError):
                    finished = None
        with self.lock:
            old = self.books.get(book.key)
            if old and (old.status in ACTIVE or old is finished):
                job = old
            else:
                job = book
                if job.payload["request"].get("ignore_cache"):
                    job.payload["fresh_run"] = uuid.uuid4().hex
                self.books.pop(job.key, None)
                self.books[job.key] = job
            if group:
                job.groups.add(group)
                if job is finished:
                    self._save_reports(job)
                if group.cancelled.is_set() and not job.single and all(g.cancelled.is_set() for g in job.groups):
                    self._cancel(job)
            else:
                job.single = True
            self._dispatch()
            return job.key

    def reject_input(self, book, group, reason):
        with self.lock:
            book.status, book.stage = "failed", reason
            book.groups.add(group)
            self.books[book.key] = book
            self._save_reports(book)
            self._save()
        return book.key

    def _dispatch(self):
        # Commit submissions, retries and user actions before starting any worker.
        self._save()
        if self.stopping:
            return
        free = self.limit - sum(b.status in ("running", "pausing", "cancelling") for b in self.books.values())
        for job in self.books.values():
            if job.status not in ("queued", "paused"):
                continue
            if job.account in self.paused:
                job.status, job.stage = "paused", self.paused[job.account]
            elif free > 0:
                try:
                    restore_credentials(job.payload["request"])
                except ValueError as error:
                    job.status, job.stage = "failed", str(error)
                    self._save_reports(job)
                    self._save()
                    continue
                free -= 1
                job.status, job.stage, job.started = "running", "正在准备翻译", time.monotonic()
                thread = threading.Thread(target=self._run, args=(job,), daemon=True)
                self.workers.add(thread)
                thread.start()

    def _run(self, job):
        def update(event):
            with self.lock:
                if job.status == "running":
                    for key in ("stage", "percent", "checkpoint", "saved"):
                        if key in event:
                            setattr(job, key, event[key])
                    if "checkpoint" in event:
                        self._save()
        try:
            result = self.runner(job.payload, job.cancel, update)
            status, message = "done", result.get("message", "处理完成")
        except asyncio.CancelledError:
            result, status, message = {}, "cancelled", "翻译已取消。"
        except Exception as exc:
            result, status, message = {}, "failed", str(exc)
            if isinstance(exc, BookFailure) and exc.pause_account:
                result["pause_account"] = True
        with self.lock:
            # A finished, validated publication wins a simultaneous late cancel.
            if job.cancel.is_set() and status != "done":
                if job.status == "pausing":
                    status, message = "held", HOLD_MESSAGE
                elif self.stopping and job.status == "running":
                    status, message = "queued", "等待工作台重启后续译。"
                else:
                    status, message = "cancelled", "翻译已取消。"
            if status == "failed" and result.get("pause_account"):
                self.paused[job.account] = message
            job.status, job.stage = status, message
            if status == "done":
                job.percent = 100
                job.outputs = result["outputs"]
                job.record = result["record"]
                job.saved_paths = [item["path"] for item in job.record["outputs"]]
                job.saved = result.get("saved", job.saved)
            self._save_reports(job)
            self.workers.discard(threading.current_thread())
            self._dispatch()

    @staticmethod
    def _save_reports(job):
        for group in job.groups:
            try:
                report = read_report(group.report)
                report["directory"] = str(Path(job.payload["original"]).parent)
                report["books"][job.name] = job.record if job.status == "done" else {
                    "status": job.status, "error": job.stage}
                save_report(group.report, report)
            except OSError:
                job.stage += " 目录记录未能写入，已保存的分页断点仍可使用。"
                logger.exception("Could not save directory report")

    def cancel_selection(self, key):
        with self.lock:
            if key is None:
                active = [b.key for b in self.books.values() if b.status in ACTIVE]
                if len(active) != 1:
                    return
                key = active[0]
            self.cancel_job(key)

    def remove(self, key):
        """Remove a stopped job, recycling its workbench folder on macOS."""
        with self.lock:
            job = self.books.get(key)
            if job and job.status in REMOVABLE:
                if sys.platform == "darwin" and job.payload.get("output"):
                    storage = self.store.directory.parent if self.store else Path(job.payload["storage"]).resolve()
                    books = storage / "books"
                    output = Path(job.payload["output"])
                    if (output.parent != books or output.name != key or books.is_symlink()
                            or output.is_symlink() or output.name in (".", "..")):
                        raise OSError("任务的译文目录与工作台记录不符。")
                    try:
                        output.lstat()
                    except FileNotFoundError:
                        pass  # Already recycled, or cancelled before the first page.
                    else:
                        result = subprocess.run(["/usr/bin/trash", str(output)], capture_output=True, text=True)
                        if result.returncode or output.exists():
                            raise OSError(result.stderr.strip() or "系统未能将译文文件夹移到废纸篓。")
                del self.books[key]
                try:
                    self._save()
                except OSError:
                    self.books[key] = job
                    raise
                return job

    def cancel_job(self, key, *, directory=False):
        with self.lock:
            selected = self.books.get(key)
            if not selected:
                return
            if directory:
                # Multiple submissions of the same directory may attach to one book.
                groups = {g for g in selected.groups if not g.cancelled.is_set()}
                for group in groups:
                    group.cancelled.set()
                for job in self.books.values():
                    if job.groups & groups and not job.single and all(g.cancelled.is_set() for g in job.groups):
                        self._cancel(job)
            else:
                self._cancel(selected)
            self._dispatch()

    def pause(self, key):
        with self.lock:
            job = self.books.get(key)
            if not job:
                return
            if job.status == "running":
                job.status, job.stage = "pausing", "正在停止本书的翻译进程。"
                job.cancel.set()
            elif job.status == "queued":
                job.status, job.stage = "held", HOLD_MESSAGE
                self._save_reports(job)
            self._save()

    @staticmethod
    def _cancel(job):
        if job.status in ("running", "pausing", "cancelling"):
            job.status = "cancelling"
            job.cancel.set()
        elif job.status in ("queued", "paused", "held"):
            job.status, job.stage = "cancelled", "翻译已取消。"
            BookJobs._save_reports(job)

    def resume(self, key):
        with self.lock:
            job = self.books.get(key)
            if not job or not job.payload.get("source") or job.status not in ("failed", "cancelled", "paused", "held"):
                return
            if job.status != "held":
                self.paused.pop(job.account, None)
                for other in self.books.values():
                    if other.account == job.account and other.status == "paused":
                        other.status, other.stage = "queued", ""
            if job.started or job.status != "held":
                job.payload["request"]["ignore_cache"] = False
            job.status, job.stage = "queued", ""
            job.cancel = threading.Event()
            self._dispatch()

    def snapshot(self, key):
        with self.lock:
            if key not in self.books:
                key = next(iter(self.books), None)
            choices = []
            for b in self.books.values():
                mode = b.payload["mode"]
                label = f"{LABELS[b.status]} · {b.name} · {mode} · {b.percent:.0f}% · 已保存 {b.saved or '—'} 页"
                choices.append((label, b.key))
            if key is None:
                return choices, None
            b = self.books[key]
            return choices, dict(key=b.key, name=b.name, status=b.status, stage=b.stage,
                                 checkpoint=b.checkpoint, percent=b.percent, started=b.started,
                                 outputs=b.outputs.copy(), saved_paths=b.saved_paths.copy(),
                                 input=b.payload["source"], original=b.payload["original"],
                                 mode=b.payload["mode"], group=bool(b.groups))

    def shutdown(self):
        with self.lock:
            self.stopping = True
            for job in self.books.values():
                if job.status == "running":
                    job.cancel.set()
            workers = list(self.workers)
        for thread in workers:
            thread.join()
        with self.lock:
            if self.store:
                self.store.lock.release()
                self.store = None
