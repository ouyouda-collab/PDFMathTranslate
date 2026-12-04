"""Durable state for one local workbench. Page data stays in the book checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from filelock import FileLock, Timeout


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def secret_field(name):
    return any(k in name.upper() for k in ("KEY", "SECRET", "PASSWORD", "ACCESS_TOKEN", "AUTH_TOKEN"))


def stored_payload(payload):
    if "request" not in payload:
        return payload
    request = payload["request"]
    envs = {
        key: {"credential_hash": fingerprint(value)}
        if secret_field(key) and value and not isinstance(value, dict) else value
        for key, value in request.get("envs", {}).items()
    }
    return {**payload, "request": {**request, "envs": envs}}


def restore_credentials(request):
    from pdf2zh.config import ConfigManager

    envs = request.get("envs", {})
    for key, ref in envs.items():
        if secret_field(key) and isinstance(ref, dict):
            config = ConfigManager.get_translator_by_name(request["service"]) or {}
            value = config.get(key) or os.environ.get(key)
            if fingerprint(value) != ref["credential_hash"]:
                raise ValueError("请在翻译设置中填回本任务原用的账号密钥，然后点击续译。")
            envs[key] = value


class JobStore:
    def __init__(self, storage):
        self.directory = Path(storage).resolve() / ".book-queue"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.directory / "jobs.json"
        self.lock = FileLock(self.directory / "owner.lock", thread_local=False)
        try:
            self.lock.acquire(timeout=0)
        except Timeout as exc:
            raise RuntimeError("此工作目录已有翻译工作台在运行。") from exc

    def load(self):
        from pdf2zh.gui_jobs import Book, DirectoryBatch

        if not self.path.exists():
            return {}
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if state["version"] != 1:
            raise ValueError("无法识别已保存的翻译任务清单版本。")
        groups = {}
        for key, record in state["groups"].items():
            group = DirectoryBatch(Path(record["report"]))
            if record["cancelled"]:
                group.cancelled.set()
            groups[key] = group
        books = {}
        for record in state["books"]:
            record["groups"] = {groups[key] for key in record["groups"]}
            book = Book(**record)
            if book.status == "pausing":
                book.status, book.stage = "held", "已暂停，点击「继续翻译」即可续译。"
            elif book.status == "cancelling":
                book.status, book.stage = "cancelled", "翻译已取消。"
            elif book.status in ("queued", "running", "paused", "failed") and book.payload.get("source"):
                book.status, book.stage = "queued", "等待从已保存的页数续译。"
            books[book.key] = book
        return books

    def save(self, books):
        groups = {}
        records = []
        for book in books.values():
            record = {field: getattr(book, field) for field in (
                "key", "name", "account", "single", "status", "stage", "checkpoint",
                "saved", "percent", "outputs", "saved_paths", "record",
            )}
            record["payload"] = stored_payload(book.payload)
            record["groups"] = []
            for group in book.groups:
                key = str(id(group))
                groups[key] = {"report": str(group.report), "cancelled": group.cancelled.is_set()}
                record["groups"].append(key)
            records.append(record)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False) as out:
                temporary = Path(out.name)
                json.dump({"version": 1, "groups": groups, "books": records}, out, ensure_ascii=False)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, self.path)
            if os.name == "posix":
                fd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
