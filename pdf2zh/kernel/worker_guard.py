"""Bound stalled workers and terminate their descendants on cancellation."""
import asyncio
import os
import signal
import threading
import time


def stop_worker(proc):
    try:
        if os.environ.get("PDF2ZH_BOOK_WORKER"):
            # The outer book supervisor owns the group. A batch timeout may
            # retry inside that same book, so stop just this batch and its children.
            import psutil
            try:
                children = psutil.Process(proc.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            proc.kill()
            for child in children:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        elif os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass


class WorkerGuard:
    def __init__(self, proc, cancellation_event=None, timeout=300):
        self.proc = proc
        self.cancellation_event = cancellation_event
        self.timeout = timeout
        self.updated = time.monotonic()
        self.stage = "初始化"
        self.last_progress = None
        self.requests = {}
        self.error = None
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def progress(self, event):
        if event.get('type') == 'request_progress':
            request_id, received = event.get('request_id'), event.get('received', 0)
            if not isinstance(request_id, str) or not isinstance(received, int):
                return
            with self.lock:
                if received > self.requests.get(request_id, 0):
                    self.requests[request_id] = received
                    self.updated = time.monotonic()
            return
        if event.get("type") not in ("progress_start", "progress_update", "progress_end", "finish"):
            return
        marker = tuple(event.get(k) for k in ("type", "stage", "stage_current", "stage_progress", "overall_progress"))
        with self.lock:
            if marker != self.last_progress:
                self.last_progress = marker
                self.updated = time.monotonic()
                self.stage = str(event.get("stage") or self.stage)

    def _watch(self):
        while not self.done.wait(.25):
            if self.proc.poll() is not None:
                return
            if self.cancellation_event and self.cancellation_event.is_set():
                self.error = asyncio.CancelledError("翻译已取消，已保存批次保留。")
            else:
                with self.lock:
                    if time.monotonic() - self.updated >= self.timeout:
                        self.error = TimeoutError(
                            f"处理阶段「{self.stage}」连续 {self.timeout:g} 秒没有进度，已停止工作进程并保留断点。可再次点击 Translate 续译。"
                        )
            if self.error is not None:
                stop_worker(self.proc)
                return

    def start(self):
        self.thread.start()

    def close(self):
        self.done.set()
        self.thread.join(timeout=1)
