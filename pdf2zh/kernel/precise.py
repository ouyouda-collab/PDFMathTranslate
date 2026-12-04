"""Precise kernel adapter — runs pdf2zh_next in an isolated subprocess/venv."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

from pdf2zh.kernel.v2_bridge import request_to_cli_args, request_to_env
from pdf2zh.kernel.protocol import TranslateRequest, TranslateResult
from pdf2zh.kernel.worker_guard import WorkerGuard, stop_worker

logger = logging.getLogger(__name__)


def _check_worker_errors(returncode, stderr):
    # BabelDOC catches paragraph exceptions and can still emit a finish event.
    # Such files must never become successful, reusable checkpoints.
    if returncode or "Error translating paragraph" in stderr:
        raise PreciseTranslationError(returncode, stderr)


class PreciseTranslationError(RuntimeError):
    """Preserve provider errors across the subprocess boundary."""

    def __init__(self, returncode: int, stderr: str):
        structured_details = []
        structured_status = None
        for line in stderr.splitlines():
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(event, dict) and event.get("type") == "error":
                structured_details.extend(str(event.get(key) or "") for key in ("message", "details"))
                structured_status = structured_status or event.get("status_code")
        details = "\n".join(structured_details + [stderr])
        status = re.search(
            r"(?:\bHTTP\s*[:=]?\s*|\bError code:\s*)([45]\d\d)\b|\b([45]\d\d) (?:Client|Server) Error\b",
            details, re.IGNORECASE,
        )
        self.status_code = structured_status or (int(status[1] or status[2]) if status else None)
        self.error_type = next(
            (name for name in ("Timeout", "ConnectionError", "ProxyError", "SSLError") if name in details),
            "",
        )
        if not self.error_type and "StreamInterruptedError" in details:
            self.error_type = "ConnectionError"
        summary = "\n".join(structured_details).strip() or stderr[-2000:] or "(no stderr)"
        provider_error = re.search(r"Google HTTP [45]\d\d：[^\n]+", details)
        if provider_error:
            summary = provider_error[0]
        browser_error = re.search(r"Google 浏览器请求(?:失败|超时)[^\n]+", details)
        if browser_error:
            summary = browser_error[0]
            self.error_type = "Timeout" if "超时" in summary else "ConnectionError"
        reason = f"exit {returncode}" if returncode else "段落翻译失败，文件未通过校验"
        super().__init__(f"Precise kernel subprocess failed ({reason}):\n{summary}")

# Resolve paths relative to the kernel package directory
_SUBMODULE_DIR = Path(__file__).resolve().parent / "PDFMathTranslate-next.git"
_VENV_DIR = _SUBMODULE_DIR / ".venv"
_WORKER_SCRIPT = Path(__file__).resolve().parent / "v2_worker.py"


def _venv_python() -> str:
    """Return the path to the venv's Python interpreter."""
    if sys.platform == "win32":
        return str(_VENV_DIR / "Scripts" / "python.exe")
    return str(_VENV_DIR / "bin" / "python")


class PreciseKernel:
    """Kernel adapter for pdf2zh_next, running in a subprocess with isolated deps."""

    @property
    def name(self) -> str:
        return "precise"

    @property
    def version(self) -> str:
        if not self.is_available():
            return "unknown"
        try:
            result = subprocess.run(
                [
                    _venv_python(),
                    "-c",
                    "from importlib.metadata import version; print(version('pdf2zh-next'))",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(_SUBMODULE_DIR),
            )
            return result.stdout.strip() or "unknown"
        except Exception:
            return "unknown"

    def is_available(self) -> bool:
        """Check if submodule exists and venv is initialized."""
        return (
            _SUBMODULE_DIR.is_dir()
            and (_SUBMODULE_DIR / "pyproject.toml").exists()
            and Path(_venv_python()).exists()
        )

    def ensure_venv(self) -> None:
        """Create venv and install pdf2zh_next if not already set up."""
        if (
            not _SUBMODULE_DIR.is_dir()
            or not (_SUBMODULE_DIR / "pyproject.toml").exists()
        ):
            raise RuntimeError(
                "PDFMathTranslate-next submodule not found. "
                "Run: git submodule update --init pdf2zh/kernel/PDFMathTranslate-next.git"
            )

        venv_exists = Path(_venv_python()).exists()

        if venv_exists and self._package_importable():
            return

        if not venv_exists:
            logger.info("Creating precise kernel venv...")
            subprocess.run(
                [sys.executable, "-m", "venv", str(_VENV_DIR)],
                check=True,
                timeout=60,
            )

        logger.info("Installing pdf2zh_next into venv...")
        subprocess.run(
            [
                _venv_python(), "-m", "pip", "install", "-e", str(_SUBMODULE_DIR),
                "bitstring>=4.3,<5",  # BabelDOC 0.5 imports BitStream, removed in v5.
            ],
            check=True,
            timeout=300,
            cwd=str(_SUBMODULE_DIR),
        )

        logger.info("Precise kernel venv ready.")

    def _prepare_translation(self):
        lock_path = os.environ.get("PDF2ZH_BOOK_SETUP_LOCK")
        if lock_path and getattr(self, "_prepared", False):
            return
        from filelock import FileLock
        with FileLock(lock_path) if lock_path else nullcontext():
            self.ensure_venv()
            self._prepared = bool(lock_path)

    def _package_importable(self) -> bool:
        """Check installation without initializing the translation cache."""
        try:
            result = subprocess.run(
                [_venv_python(), "-c", "from importlib.metadata import version; "
                 "version('pdf2zh-next'); from bitstring import BitStream; import babeldoc"],
                capture_output=True,
                timeout=30,
                cwd=str(_SUBMODULE_DIR),
                env={**os.environ, "PYTHONPATH": str(_SUBMODULE_DIR)},
            )
            return result.returncode == 0
        except Exception:
            return False

    def _build_subprocess_env(self, request: TranslateRequest) -> dict[str, str]:
        """Build environment for the subprocess with PDF2ZH_ prefixed vars."""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(_SUBMODULE_DIR), str(_SUBMODULE_DIR.parents[2])))
        env.update(request_to_env(request))
        return env

    def translate(
        self,
        request: TranslateRequest,
        callback: Any = None,
        cancellation_event: Optional[asyncio.Event] = None,
    ) -> list[TranslateResult]:
        self._prepare_translation()

        cli_args = request_to_cli_args(request)
        input_json = json.dumps(cli_args)
        env = self._build_subprocess_env(request)

        # CoreML leaves compiled model files in TMPDIR. Keep them scoped to this
        # worker so batch checkpointing does not accumulate models on disk.
        runtime_directory = tempfile.TemporaryDirectory(prefix="pdfmathtranslate-precise-")
        env["TMPDIR"] = runtime_directory.name

        cmd = [_venv_python(), str(_WORKER_SCRIPT)]
        logger.info("Starting precise kernel subprocess: %s", " ".join(cmd))

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(_SUBMODULE_DIR),
                env=env,
                # Local GUI book processes already own a process group.
                start_new_session=not os.environ.get("PDF2ZH_BOOK_WORKER"),
            )
        except BaseException:
            runtime_directory.cleanup()
            raise

        stderr_lines: list[str] = []
        guard = WorkerGuard(proc, cancellation_event)
        guard.start()
        try:
            assert proc.stdin is not None
            assert proc.stderr is not None
            assert proc.stdout is not None
            proc.stdin.write(input_json)
            proc.stdin.close()

            for line in proc.stderr:
                line = line.strip()
                if not line:
                    continue
                stderr_lines.append(line)
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError("not a JSON object")
                    if event.get("type") == "error" and event.get("fatal"):
                        raise PreciseTranslationError(1, line)
                    guard.progress(event)
                    if event.get('type') == 'request_progress':
                        continue
                    if callback:
                        callback(event)
                except (json.JSONDecodeError, ValueError):
                    print(line, file=sys.stderr, flush=True)

            stdout = proc.stdout.read()
            proc.wait()

        except BaseException:
            stop_worker(proc)
            proc.wait()
            raise
        finally:
            guard.close()
            runtime_directory.cleanup()

        if guard.error is not None:
            raise guard.error
        _check_worker_errors(proc.returncode, "\n".join(stderr_lines))

        try:
            result_data = json.loads(stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"Invalid JSON from worker: {stdout[:200]}")

        results = []
        for r in result_data.get("results", []):
            results.append(
                TranslateResult(
                    mono_pdf=Path(r["mono_pdf"]) if r.get("mono_pdf") else None,
                    dual_pdf=Path(r["dual_pdf"]) if r.get("dual_pdf") else None,
                    time_cost=result_data.get("time_cost", 0.0),
                )
            )
        return results

    async def translate_async(
        self,
        request: TranslateRequest,
        callback: Any = None,
        cancellation_event: Optional[asyncio.Event] = None,
    ) -> list[TranslateResult]:
        self._prepare_translation()

        cli_args = request_to_cli_args(request)
        input_json = json.dumps(cli_args)
        env = self._build_subprocess_env(request)

        proc = await asyncio.create_subprocess_exec(
            _venv_python(),
            str(_WORKER_SCRIPT),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(_SUBMODULE_DIR),
            env=env,
        )

        stdout_bytes, stderr_bytes = await proc.communicate(input=input_json.encode())
        stdout = stdout_bytes.decode("utf-8", errors="replace")

        _check_worker_errors(proc.returncode, stderr_bytes.decode("utf-8", errors="replace"))

        try:
            result_data = json.loads(stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"Invalid JSON from worker: {stdout[:200]}")

        results = []
        for r in result_data.get("results", []):
            results.append(
                TranslateResult(
                    mono_pdf=Path(r["mono_pdf"]) if r.get("mono_pdf") else None,
                    dual_pdf=Path(r["dual_pdf"]) if r.get("dual_pdf") else None,
                    time_cost=result_data.get("time_cost", 0.0),
                )
            )
        return results


def setup_precise_cli() -> None:
    """CLI entry point: provision the precise kernel venv."""
    logging.basicConfig(level=logging.INFO)
    PreciseKernel().ensure_venv()
