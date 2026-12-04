"""Recover local translation writes using only disposable, regenerable caches."""
import asyncio
import errno
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
import zipfile
from itertools import chain

from platformdirs import user_cache_dir


MIN_FREE = 64 * 1024**2
_COMPILED_MODEL = re.compile(
    r"onnxruntime-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}-(\d+)-[0-9a-f]+\.model\.mlmodelc",
    re.I,
)


def disk_full(error):
    """Native PDF workers sometimes return only the operating system's text."""
    if getattr(error, "status_code", None):
        return False
    if isinstance(error, OSError) and error.errno is not None:
        return error.errno == errno.ENOSPC or getattr(error, "winerror", None) in (39, 112)
    return bool(re.search(r"\b(?:ENOSPC|no space left on device|disk full|database or disk is full)\b",
                          str(error), re.I))


def _cache_files(tmp, wheel_cache):
    # ONNX embeds its creating PID in the compiled model name. Only reclaim
    # known compiler outputs after that process exits, never a directory tree.
    if os.name == "posix":
        bundle = "onnxruntime-*.model.mlmodelc"
        models = chain(tmp.glob(bundle), tmp.glob("pdfmathtranslate-precise-*/" + bundle),
                       tmp.glob("pdf2zh-book-*/pdfmathtranslate-precise-*/" + bundle))
        for directory in models:
            match = _COMPILED_MODEL.fullmatch(directory.name)
            if not match or directory.is_symlink():
                continue
            try:
                os.kill(int(match[1]), 0)
            except ProcessLookupError:
                for name in ("model.espresso.weights", "model.espresso.net", "model.espresso.shape",
                             "coremldata.bin", "weights/weight.bin"):
                    yield directory / name
            except (PermissionError, OverflowError):
                continue

    # pip stores locally built wheels under a hashed tree. Older wheels can
    # be rebuilt; installed packages and all translation data live elsewhere.
    cutoff = time.time() - 7 * 86400
    for path in wheel_cache.glob("??/??/??/*/*.whl"):
        if not re.fullmatch(r"(?:[0-9a-f]{2}/){3}[0-9a-f]{50,58}", path.parent.relative_to(wheel_cache).as_posix()):
            continue
        try:
            if path.lstat().st_mtime < cutoff:
                yield path
        except OSError:
            continue

    # pip's download cache uses opaque .body names. Recognize actual wheel
    # archives by their package metadata rather than purging the whole cache.
    http_cache = wheel_cache.parent / "http-v2"
    for path in http_cache.glob("*/*/*/*/*/*.body"):
        try:
            digest = path.stem
            if (not re.fullmatch(r"[0-9a-f]{56}", digest)
                    or path.parent.relative_to(http_cache).parts != tuple(digest[:5])
                    or path.resolve() != path or path.stat().st_mtime >= cutoff):
                continue
            with zipfile.ZipFile(path) as archive:
                wheel = any(name.endswith(".dist-info/WHEEL") for name in archive.namelist())
            if wheel:
                yield path
        except (OSError, zipfile.BadZipFile):
            continue


def _volume(path):
    path = Path(path).absolute()
    while not path.is_dir() and path != path.parent:
        path = path.parent
    return path


def clear_caches(volumes):
    tmp = Path(tempfile.gettempdir()).resolve()
    if os.environ.get("PDF2ZH_BOOK_WORKER") and tmp.name.startswith("pdf2zh-book-"):
        tmp = tmp.parent
    wheels = Path(user_cache_dir("pip", appauthor=False)) / "wheels"
    devices = {path.stat().st_dev for path in volumes}
    freed = 0
    for path in _cache_files(tmp, wheels):
        try:
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_dev not in devices
                    or info.st_nlink != 1 or path.resolve() != path
                    or (hasattr(os, "getuid") and info.st_uid != os.getuid())):
                continue
            path.unlink()
            freed += info.st_size
        except OSError:
            # Another book may have reclaimed the same entry.
            continue
    return freed


def retry_disk_write(operation, directory, notify, cancelled=None):
    """Retry the same operation, including when space is freed externally."""
    next_cleanup = 0
    delay = 30
    while True:
        try:
            return operation()
        except Exception as error:
            if not disk_full(error):
                raise
            filename = getattr(error, "filename2", None) or getattr(error, "filename", None)
            target = _volume(filename or directory)
            volumes = {target}
            if not filename:
                volumes.add(_volume(tempfile.gettempdir()))
            required = getattr(error, "required_bytes", MIN_FREE)

        retry_at = time.monotonic() + delay
        delay = min(delay * 2, 300)
        while True:
            if cancelled is not None and cancelled.is_set():
                raise asyncio.CancelledError()
            now = time.monotonic()
            if now >= next_cleanup:
                freed = clear_caches(volumes)
                next_cleanup = now + 300
                if freed:
                    summary = f"已清理 {freed / 1024**2:.1f} MiB 可重建缓存"
                    retry_at = now
                else:
                    summary = "当前无可安全清理的缓存"
                notify(f"磁盘空间不足，{summary}。已保存批次保留，空间恢复后自动续译。")
            if now >= retry_at and all(shutil.disk_usage(p).free >= required for p in volumes):
                break
            time.sleep(1)
