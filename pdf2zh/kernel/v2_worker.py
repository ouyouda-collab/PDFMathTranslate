#!/usr/bin/env python3
"""Subprocess worker — runs pdf2zh_next translation in an isolated venv.

Protocol:
  - stdin:  JSON array of CLI args (e.g. ["file.pdf", "--lang-out", "zh", "--openai"])
  - stdout: JSON result (last line, after all progress events)
  - stderr: JSON-lines progress events and log output

This script is executed by PreciseKernel using the venv's Python interpreter.
v2's ConfigManager handles all config parsing from sys.argv + PDF2ZH_* env vars.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import time


def _redirect_stdout_to_stderr():
    """Redirect stdout to stderr so library log output doesn't pollute JSON results.

    We save the real stdout fd for writing the final JSON result.
    """
    real_stdout_fd = os.dup(1)  # save fd 1
    os.dup2(2, 1)  # point fd 1 → stderr
    return os.fdopen(real_stdout_fd, "w")


# Keep native layout clustering out of the crashing OpenMP radius-neighbor
# implementation on macOS. This does not limit Google/network worker threads.
if sys.platform == "darwin":
    os.environ["OMP_NUM_THREADS"] = "1"
    from sklearn import set_config
    from sklearn import _config as _sklearn_config
    # sklearn configuration is thread-local: seed the default as well so
    # layout workers inherit the safe implementation, not just this thread.
    _sklearn_config._global_config["enable_cython_pairwise_dist"] = False
    set_config(enable_cython_pairwise_dist=False)

# Redirect before any pdf2zh_next imports (they configure logging on import)
_real_stdout = _redirect_stdout_to_stderr()

# Install at module import so spawned translation children receive the repair.
from pdf2zh.kernel.onnx_guard import install as _install_onnx_guard
_install_onnx_guard()
from pdf2zh.kernel.inline_images import install as _install_inline_images
_install_inline_images()
from pdf2zh.kernel.ocr_skew import install as _install_ocr_skew
_install_ocr_skew()
from pdf2zh.kernel.prose_fonts import install as _install_prose_fonts
_install_prose_fonts()
from pdf2zh.kernel.openai_guard import install as _install_openai_guard
_install_openai_guard()
from pdf2zh.kernel.structured_lists import install as _install_structured_lists
_install_structured_lists()
from pdf2zh.kernel.typesetting_guard import install as _install_typesetting_guard
_install_typesetting_guard()
from pdf2zh.kernel.placeholder_guard import install as _install_placeholder_guard
_install_placeholder_guard()
from pdf2zh.kernel.xobject_guard import install as _install_xobject_guard
_install_xobject_guard()
from pdf2zh.kernel.cmap_guard import install as _install_cmap_guard
_install_cmap_guard()
from pdf2zh.kernel.book_reference import install as _install_book_reference
_install_book_reference()


if os.environ.get("PDF2ZH_PLAN_TRANSLATION_MODEL"):
    from pdf2zh.kernel.plan_translator import install
    install()


async def run_translation(cli_args: list[str]) -> dict:
    """Execute translation using v2's own config parsing."""
    # Patch sys.argv so ConfigManager.initialize_config() picks up our args
    sys.argv = ["pdf2zh_next"] + cli_args

    from pdf2zh_next.config.main import ConfigManager
    from pdf2zh_next.high_level import do_translate_async_stream

    settings = ConfigManager().initialize_config()
    if "--hunyuanlocal" in cli_args:
        from pdf2zh.hunyuan_local import SERVER_SLOTS

        settings.term_extraction_engine_settings = None
        settings.translation.no_auto_extract_glossary = True
        # Requests queued behind all local model slots still count toward the
        # client's read timeout.
        workers = settings.translation.pool_max_workers or SERVER_SLOTS
        settings.translation.pool_max_workers = min(workers, SERVER_SLOTS)

    # An active checkpoint can tune in-flight requests between batches.
    # Keep the provider's request rate and all translation settings intact.
    transport = os.environ.get("PDF2ZH_OPENAI_TRANSPORT_STATE")
    if transport and os.environ.get("PDF2ZH_BOOK_WORKER"):
        limit_file = Path(transport).with_name("openai-workers.json")
        if limit_file.is_file():
            workers = json.loads(limit_file.read_text())
            if type(workers) is int and 1 <= workers <= 32:
                settings.translation.pool_max_workers = workers
                settings.translation.term_pool_max_workers = workers

    # Extract input files from parsed settings
    input_files = list(settings.basic.input_files)
    settings.basic.input_files = set()

    results = []
    start_time = time.time()

    for file_path in input_files:
        try:
            async for event in do_translate_async_stream(settings, file_path):
                event_type = event.get("type", "")

                if event_type in ("progress_start", "progress_update", "progress_end"):
                    # Forward babeldoc progress events with their actual fields
                    progress_event = {
                        "type": event_type,
                        "stage": event.get("stage", ""),
                        "stage_progress": event.get("stage_progress", 0.0),
                        "stage_current": event.get("stage_current", 0),
                        "stage_total": event.get("stage_total", 0),
                        "overall_progress": event.get("overall_progress", 0.0),
                        "part_index": event.get("part_index", 0),
                        "total_parts": event.get("total_parts", 0),
                    }
                    print(json.dumps(progress_event), file=sys.stderr, flush=True)

                elif event_type == "finish":
                    tr = event.get("translate_result")
                    result = {
                        "mono_pdf": (
                            str(tr.mono_pdf_path) if tr and tr.mono_pdf_path else None
                        ),
                        "dual_pdf": (
                            str(tr.dual_pdf_path) if tr and tr.dual_pdf_path else None
                        ),
                        "time_cost": tr.total_seconds if tr else 0.0,
                    }
                    if (os.environ.get("PDF2ZH_CHECK_COVER_LAYOUT") == "1"
                            and not settings.pdf.dual_translate_first
                            and not settings.pdf.use_alternating_pages_dual):
                        from pdf2zh.kernel.cover_layout import repair_cover
                        from pdf2zh_next.translator import get_translator
                        repair_cover(file_path, result["mono_pdf"], result["dual_pdf"],
                                     lambda prompt: get_translator(settings).llm_translate(prompt))
                    results.append(result)

                elif event_type == "error":
                    error_event = {
                        "type": "error",
                        "message": event.get("error", "Unknown error"),
                        "details": str(event.get("details") or ""),
                    }
                    print(json.dumps(error_event), file=sys.stderr, flush=True)
                    raise RuntimeError(error_event["message"])

        except Exception as e:
            error_event = {
                "type": "error", "message": str(e),
                "details": str(getattr(e, "traceback_str", "") or getattr(e, "original_error", "")),
            }
            print(json.dumps(error_event), file=sys.stderr, flush=True)
            raise

    if not results:
        raise RuntimeError("precise kernel did not produce any translated files")

    elapsed = time.time() - start_time
    return {"results": results, "time_cost": elapsed}


def main():
    raw = sys.stdin.read()
    try:
        cli_args = json.loads(raw)
    except json.JSONDecodeError as e:
        error = {"type": "error", "message": f"Invalid JSON input: {e}"}
        print(json.dumps(error), file=sys.stderr, flush=True)
        sys.exit(1)

    if not isinstance(cli_args, list):
        error = {"type": "error", "message": "Expected JSON array of CLI args"}
        print(json.dumps(error), file=sys.stderr, flush=True)
        sys.exit(1)

    if "--hunyuanlocal" in cli_args:
        from pdf2zh.hunyuan_local import book_model
        # Own the server here so spawned layout workers share one model.
        with book_model():
            result = asyncio.run(run_translation(cli_args))
    else:
        result = asyncio.run(run_translation(cli_args))
    _real_stdout.write(json.dumps(result) + "\n")
    _real_stdout.flush()


if __name__ == "__main__":
    main()
