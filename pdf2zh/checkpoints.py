"""Durable PDF batch checkpoints for retries from the web interface."""

import asyncio
from dataclasses import asdict, replace
import hashlib
import errno
import json
import os
import shutil
from pathlib import Path
import threading
import uuid
import time

from pymupdf import Document, Rect

from pdf2zh.disk_recovery import MIN_FREE, disk_full, retry_disk_write
from pdf2zh.gui_errors import ScanNeedsOCR
from pdf2zh.kernel.protocol import TranslateResult
from pdf2zh.translation_validation import ProseOverlap, validate_translation

_locks = {}
_locks_guard = threading.Lock()


def _translate_batch(kernel, request, callback, cancellation_event):
    """Recover a failed OpenAI worker without publishing incomplete outputs."""
    server_errors = 0
    connection_errors = 0
    while True:
        try:
            return kernel.translate(request, callback=callback,
                                    cancellation_event=cancellation_event)
        except Exception as error:
            if request.service.split(":")[0].lower() != "openai":
                raise
            status = getattr(error, "status_code", None)
            if status in (500, 502, 503, 504):
                # Keep the original model and the current five-page checkpoint.
                # A service outage can last much longer than a socket timeout.
                delay = min(900, 15 * 2 ** min(server_errors, 6))
                server_errors += 1
                reason = f"接口暂时异常（HTTP {status}）"
                retry = str(server_errors)
            elif (status is None and connection_errors < 2 and
                  (isinstance(error, (TimeoutError, ConnectionError)) or
                   getattr(error, "error_type", "") in ("ConnectionError", "Timeout"))):
                connection_errors += 1
                delay = 5 * connection_errors
                reason = "连接中断或超时"
                retry = f"{connection_errors}/2"
            else:
                raise
            for remaining in range(delay, 0, -1):
                if cancellation_event and cancellation_event.is_set():
                    raise asyncio.CancelledError("翻译已取消，已保存批次保留。")
                if callback and (remaining == delay or remaining % 15 == 0):
                    callback({"type": "progress_update", "overall_progress": 0,
                              "stage": f"{reason}，{remaining} 秒后以原模型单并发恢复当前批次（重试 {retry}）"})
                time.sleep(1)
            if cancellation_event and cancellation_event.is_set():
                raise asyncio.CancelledError("翻译已取消，已保存批次保留。")
            request = replace(request, thread=1)


def _require_space(path, required):
    required = max(MIN_FREE, required)
    if shutil.disk_usage(path).free < required:
        error = OSError(errno.ENOSPC, "No space left on device", str(path))
        error.required_bytes = required
        raise error


def _digest(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _valid_part(directory, part, pages, source_path=None, request=None):
    try:
        if part.get("pages") != pages:
            return False
        for kind in ("mono", "dual"):
            if part.get(kind + "_sha256") and _digest(directory / part[kind]) != part[kind + "_sha256"]:
                return False
        with Document(directory / part["mono"]) as mono, Document(directory / part["dual"]) as dual:
            if mono.page_count != len(pages) or dual.page_count not in (len(pages), 2 * len(pages)):
                return False
        if source_path is not None and request is not None:
            validate_translation(source_path, directory / part['mono'], directory / part['dual'],
                                 request.lang_in, request.lang_out, pages)
        return True
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        if disk_full(error):
            raise
        return False


def _groups(pages, size):
    groups = []
    for page in pages:
        if not groups or len(groups[-1]) == size or page != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(page)
    return groups


def _assemble(source_path, directory, manifest, output, stem):
    """Stitch translated batches and untouched pages back into source page order."""
    parts = sorted(manifest["completed"].values(), key=lambda item: item["pages"][0])
    _require_space(output, sum((directory / part[kind]).stat().st_size
                              for part in parts for kind in ("mono", "dual")) + Path(source_path).stat().st_size)
    with Document(source_path) as source, Document() as mono, Document() as dual:
        position = 0
        for part in parts:
            first, last = part["pages"][0], part["pages"][-1]
            while position < first:
                mono.insert_pdf(source, from_page=position, to_page=position)
                _append_original_dual(dual, source, position, manifest["mode"])
                position += 1
            with Document(directory / part["mono"]) as translated, Document(directory / part["dual"]) as bilingual:
                mono.insert_pdf(translated)
                dual.insert_pdf(bilingual)
            position = last + 1
        while position < len(source):
            mono.insert_pdf(source, from_page=position, to_page=position)
            _append_original_dual(dual, source, position, manifest["mode"])
            position += 1
        mono.set_metadata(source.metadata)
        dual.set_metadata(source.metadata)
        from pdf2zh.pdf_navigation import restore_internal_links, set_bookmarks

        toc = source.get_toc()
        if toc:
            set_bookmarks(mono, toc)
            set_bookmarks(dual, [[level, title, page * 2 - 1 if page > 0 else page] for level, title, page in toc]
                          if manifest["mode"] == "fast" else toc)
        restore_internal_links(source, mono, dual)
        from pdf2zh.code_blocks import restore_code_blocks
        restore_code_blocks(source, mono, dual)
        # Older checkpoints can contain a searchable bullet whose scan pixels
        # were erased. Recover it locally when assembling the two reading copies.
        from pdf2zh.scanned_layout import restore_blank_scan_bullets
        restore_blank_scan_bullets(source, mono, dual)
        staged = {}
        try:
            for document, suffix in ((mono, "仅中文"), (dual, "双语")):
                path = output / f"{stem}-{suffix}.pdf"
                temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
                staged[path] = temporary
                document.save(temporary, garbage=3, deflate=True)
            for path, temporary in staged.items():
                os.replace(temporary, path)
        finally:
            for temporary in staged.values():
                temporary.unlink(missing_ok=True)
    mono_path, dual_path = staged
    return TranslateResult(mono_pdf=mono_path, dual_pdf=dual_path)


def _append_original_dual(target, source, number, mode):
    if mode == "fast":
        target.insert_pdf(source, from_page=number, to_page=number)
        target.insert_pdf(source, from_page=number, to_page=number)
    else:
        width, height = source[number].rect.width, source[number].rect.height
        page = target.new_page(width=2 * width, height=height)
        if not source[number].get_contents():
            return
        page.show_pdf_page(Rect(0, 0, width, height), source, number)
        page.show_pdf_page(Rect(width, 0, 2 * width, height), source, number)


def translate_with_checkpoints(kernel, request, callback=None, cancellation_event=None,
                               on_checkpoint=None, batch_size=5, legacy_outputs=(), fresh_run=None):
    """Save each completed batch; retry only unfinished batches with matching settings."""
    if request.ignore_cache:
        fresh_run = uuid.UUID(fresh_run).hex if fresh_run else uuid.uuid4().hex
    percent = 0

    def progress(event):
        nonlocal percent
        if isinstance(event, dict):
            percent = event.get("overall_progress", percent)
        if callback:
            callback(event)

    def recover(operation, path):
        return retry_disk_write(operation, path, lambda message: progress(
            {"type": "progress_update", "stage": message, "overall_progress": percent}),
            cancellation_event)

    if len(request.files) != 1:
        raise ValueError("断点续译一次处理一个 PDF 文件。")
    output = Path(request.output or Path(request.files[0]).parent).resolve()
    return recover(lambda: _translate_checkpoints(kernel, request, progress, cancellation_event,
                                                  on_checkpoint, batch_size, legacy_outputs, fresh_run, recover), output)


def check_scan_text(document, pages):
    # A font resource can contain text that the precise kernel repairs later.
    # Only reject a selection up front when even that possibility is absent.
    for number in pages:
        page = document[number]
        if page.get_fonts() or page.get_text().strip():
            return
    raise ScanNeedsOCR()


def _translate_checkpoints(kernel, request, callback, cancellation_event, on_checkpoint,
                           batch_size, legacy_outputs, fresh_run, recover):
    source_path = Path(request.files[0]).resolve()
    output = Path(request.output or source_path.parent).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with Document(source_path) as source:
        count = len(source)
    if isinstance(request.pages, str):
        from pdf2zh.gui_errors import parse_page_range
        selected = parse_page_range(request.pages, count)
    else:
        selected = sorted(set(request.pages if request.pages is not None else range(count)))
    if not selected or selected[0] < 0 or selected[-1] >= count:
        raise ValueError("请选择有效的 PDF 页码。")
    if kernel.name == "precise":
        with Document(source_path) as source:
            check_scan_text(source, selected)
    plan = _groups(selected, batch_size)
    configuration = asdict(request)
    for name in ("files", "output", "pages", "thread", "ignore_cache"):
        configuration.pop(name)
    configuration["envs"] = {
        key: value for key, value in (request.envs or {}).items()
        if not any(token in key.upper() for token in ("KEY", "SECRET", "PASSWORD"))
        and ("TOKEN" not in key.upper() or key.upper() == "OPENAI_STOP_TOKENS")
    }
    identity = {"schema": 2, "source": _digest(source_path), "pages": selected,
                "mode": kernel.name, "version": kernel.version, "configuration": configuration,
                "batch_size": batch_size}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    job_directory = output / ".checkpoints" / key
    # Old local GUIs kept checkpoints beside the upload or in directory-books.
    # The key already covers the source bytes, page selection, kernel and settings.
    # Copy via a staging directory so an interrupted import can be retried.
    if not request.ignore_cache and not job_directory.exists():
        import tempfile
        for legacy in legacy_outputs:
            previous = Path(legacy) / ".checkpoints" / key
            if previous.is_dir() and previous != job_directory:
                job_directory.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=job_directory.parent) as staging:
                    copied = Path(staging) / "checkpoint"
                    shutil.copytree(previous, copied)
                    copied.rename(job_directory)
                break
    job_directory.mkdir(parents=True, exist_ok=True)
    with _locks_guard:
        lock = _locks.setdefault(str(job_directory), threading.Lock())
    if not lock.acquire(blocking=False):
        raise RuntimeError("相同文件和设置的翻译任务正在运行，请等待完成后再试。")
    try:
        if request.ignore_cache:
            run = fresh_run
            _write_json(job_directory / "active.json", {"run": run})
        else:
            try:
                run = json.loads((job_directory / "active.json").read_text())["run"]
                if not isinstance(run, str) or len(run) != 32 or any(ch not in "0123456789abcdef" for ch in run):
                    run = ""
            except (OSError, ValueError, KeyError):
                run = ""
        directory = job_directory / run if run else job_directory
        directory.mkdir(exist_ok=True)
        manifest_path = directory / "progress.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except (FileNotFoundError, ValueError):
            manifest = {"mode": kernel.name, "total_pages": count, "selected_pages": selected, "completed": {}}
        # Unselected pages are copied from the source by _assemble. A saved
        # whole-book job can also retain specified originals on a later resume.
        keep_original = set(manifest.get("keep_original_pages", []))
        if not keep_original.issubset(selected):
            raise ValueError("保留原文的页码必须在当前任务范围内。")
        if keep_original:
            plan = [run for group in plan
                    for run in _groups([n for n in group if n not in keep_original], batch_size)]
        references = bool((request.envs or {}).get("BOOK_REFERENCE_VERSION"))
        manifest["completed"] = {
            str(group[0]): manifest["completed"][str(group[0])]
            for group in plan
            if str(group[0]) in manifest["completed"]
            and (not references or isinstance(manifest["completed"][str(group[0])].get("last_source"), str))
            and _valid_part(directory, manifest["completed"][str(group[0])], group, source_path, request)
        }
        saved = len(keep_original) + sum(len(part["pages"]) for part in manifest["completed"].values())
        recovered = saved

        def report():
            message = f"已自动保存 {saved}/{len(selected)} 页。"
            if keep_original:
                message += " 按要求保留英文原页：" + ", ".join(str(n + 1) for n in sorted(keep_original)) + "。"
            preserved = [page + 1 for part in manifest["completed"].values()
                         if part.get("preserved_without_text") for page in part["pages"]]
            if preserved:
                message += "第 " + ", ".join(map(str, sorted(preserved))) + " 页没有可提取文字，已保留原页，未翻译图片文字；如需翻译请先做 OCR。"
            if request.ignore_cache:
                message += "Ignore cache 已勾选；下次取消勾选即可继续本次进度，再次勾选则从头处理。"
            else:
                message += "保持同一文件、翻译模式、语言和模型设置，再次点击 Translate 即可续译；请勿勾选 Ignore cache。"
            if on_checkpoint:
                on_checkpoint(message)

        report()
        google_state = directory / "google-concurrency.json"
        openai_state = directory / "openai-transport.json"
        if request.service.split(":")[0].lower() == "google":
            _write_json(google_state, {"limit": max(1, int(request.thread or 1))})
        _write_json(manifest_path, manifest)
        previous_source = ""
        previous_page = -1
        for group in plan:
            if references and previous_page + 1 != group[0]:
                # A selected range can start in the middle of the original book.
                with Document(source_path) as original:
                    previous_source = next((block[4].strip()
                        for i in range(group[0] - 1, -1, -1)
                        for block in reversed(original[i].get_text("blocks", sort=True))
                        if block[6] == 0 and block[4].strip()), "")
            previous_page = group[-1]
            if cancellation_event and cancellation_event.is_set():
                raise asyncio.CancelledError("task cancelled")
            if str(group[0]) in manifest["completed"]:
                if references:
                    previous_source = manifest["completed"][str(group[0])]["last_source"]
                continue
            _require_space(output, source_path.stat().st_size * len(group) // count * 4)
            stage = f"已保存 {saved}/{len(selected)} 页，正在处理第 {group[0] + 1}-{group[-1] + 1} 页"
            if recovered:
                stage += f"（已恢复 {recovered} 页）"

            def part_progress(event):
                if isinstance(event, dict):
                    fraction = event.get("overall_progress", 0) / 100
                else:
                    fraction = event.n / event.total if event.total else 0
                display_stage = stage
                if isinstance(event, dict) and event.get("stage"):
                    display_stage += " · " + str(event["stage"])
                if request.service.split(":")[0].lower() == "google":
                    try:
                        current_limit = json.loads(google_state.read_text())["limit"]
                        display_stage += f"（Google 并发上限 {current_limit}/{max(1, int(request.thread or 1))}）"
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                if request.service.split(":")[0].lower() == "openai":
                    try:
                        if json.loads(openai_state.read_text()).get("stream") is False:
                            display_stage += "（OpenAI 已切换为非流式响应）"
                    except (OSError, ValueError, AttributeError):
                        pass
                if callback:
                    callback({"type": "progress_update", "stage": display_stage,
                              "overall_progress": 100 * (saved + min(1, max(0, fraction)) * len(group)) / len(selected)})

            part_progress({"overall_progress": 0})
            part_dir = directory / f"pages-{group[0] + 1}-{group[-1] + 1}"
            part_dir.mkdir(exist_ok=True)
            input_path = part_dir / "input.pdf"
            with Document(source_path) as source, Document() as batch:
                batch.insert_pdf(source, from_page=group[0], to_page=group[-1])
                if kernel.name == "precise":
                    from pdf2zh.kernel.page_orientation import include_clipped_cell_text, normalize_offset_pages, normalize_sideways_pages
                    from pdf2zh.kernel.financial_cmaps import restore_financial_cmaps
                    restore_financial_cmaps(batch)
                    include_clipped_cell_text(batch)
                    normalize_offset_pages(batch)
                    normalize_sideways_pages(batch)
                    from pdf2zh.kernel.hidden_prose import normalize_hidden_prose
                    normalize_hidden_prose(batch)
                batch.save(input_path)
                if kernel.name == "precise":
                    from pdf2zh.kernel.structured_lists import linked_contents_rows
                    rows = {str(i): entries for i, number in enumerate(group)
                            if (entries := linked_contents_rows(source[number]))}
                    for i, number in enumerate(group):
                        if str(i) in rows and batch[i].rect != source[number].rect:
                            # Deskewing changes the OCR coordinates used by the worker.
                            normalized = linked_contents_rows(batch[i])
                            if normalized:
                                rows[str(i)] = normalized
                    _write_json(Path(str(input_path) + '.contents.json'), rows)
                preserve_images = kernel.name == "precise" and not any(
                    page.get_text().strip() for page in batch
                )
            part_envs = dict(request.envs or {})
            if request.service.split(":")[0].lower() == "google":
                part_envs["GOOGLE_CONCURRENCY_STATE"] = str(google_state.resolve())
            if request.service.split(":")[0].lower() == "openai":
                if kernel.name == "precise" and group[0] == 0 and request.lang_out.lower() in ("zh", "zh-cn", "zh-hans"):
                    part_envs["CHECK_COVER_LAYOUT"] = "1"
                # Transport fallback changes neither the model nor the text.
                # Share it across workers without changing checkpoint identity.
                part_envs["OPENAI_TRANSPORT_STATE"] = str(openai_state.resolve())
            if references:
                reference_file = part_dir / "references.json"
                _write_json(reference_file, {"previous": previous_source,
                                             "glossary": part_envs.get("BOOK_GLOSSARY")})
                part_envs["BOOK_REFERENCE_FILE"] = str(reference_file.resolve())
            part_request = replace(request, files=[str(input_path)], pages=None, output=str(part_dir), envs=part_envs)
            repair_sites = {}
            while True:
                if preserve_images:
                    # BabelDOC rejects documents without paragraphs. Keep image-only
                    # batches explicitly untranslated rather than fail the whole book.
                    mono_path, dual_path = part_dir / "preserved-mono.pdf", part_dir / "preserved-dual.pdf"
                    shutil.copyfile(input_path, mono_path)
                    with Document(input_path) as source, Document() as dual:
                        for number in range(len(source)):
                            _append_original_dual(dual, source, number, kernel.name)
                        dual.save(dual_path)
                    results = [TranslateResult(mono_pdf=mono_path, dual_pdf=dual_path)]
                else:
                    results = _translate_batch(kernel, part_request, part_progress, cancellation_event)
                if not results or not results[0].mono_pdf or not results[0].dual_pdf:
                    raise RuntimeError("本批页面未生成完整译文，已保存的其他批次可在下次继续使用。")
                part = {"pages": group,
                        "preserved_without_text": preserve_images,
                        "mono": str(Path(results[0].mono_pdf).resolve().relative_to(directory)),
                        "dual": str(Path(results[0].dual_pdf).resolve().relative_to(directory))}
                if not _valid_part(directory, part, group):
                    raise RuntimeError("本批译文文件校验失败，已保存的其他批次可在下次继续使用。")
                if not preserve_images and request.lang_in.lower() != request.lang_out.lower():
                    from pdf2zh.scanned_layout import restore_scanned_charts
                    mono_path, dual_path = restore_scanned_charts(
                        source_path, directory / part['mono'], directory / part['dual'], group)
                    part['mono'] = str(Path(mono_path).relative_to(directory))
                    part['dual'] = str(Path(dual_path).relative_to(directory))
                try:
                    validate_translation(source_path, directory / part['mono'], directory / part['dual'],
                                         request.lang_in, request.lang_out, group)
                    break
                except ProseOverlap as error:
                    if kernel.name != "precise" or preserve_images:
                        raise
                    sites = repair_sites.setdefault(str(group.index(error.page_number)), [])
                    if (len(sites) >= 4 or any(abs(y - error.location[1]) < 3
                            and min(r, error.location[2]) > max(l, error.location[0]) for l, y, r in sites)):
                        raise
                    sites.append(error.location)
                    part_request.envs["PROSE_REPAIR_SITES"] = json.dumps(repair_sites)
                    part_progress({"stage": f"自动修复第 {error.page_number + 1} 页正文重叠并重新排版"})
            if references:
                if not preserve_images:
                    previous_source = reference_file.with_suffix(".tail").read_text()
                part["last_source"] = previous_source
            part["mono_sha256"] = _digest(directory / part["mono"])
            part["dual_sha256"] = _digest(directory / part["dual"])
            manifest["completed"][str(group[0])] = part
            recover(lambda: _write_json(manifest_path, manifest), manifest_path.parent)
            saved += len(group)
            report()
            input_path.unlink(missing_ok=True)
        parts = manifest["completed"].values()
        if parts and all(part.get("preserved_without_text") for part in parts):
            raise ScanNeedsOCR()
        if callback:
            callback({"type": "progress_update", "overall_progress": 99,
                      "stage": f"已保存 {saved}/{len(selected)} 页，正在合并最终 PDF"})
        result = recover(lambda: _assemble(source_path, directory, manifest, output, source_path.stem), output)
        return [result]
    finally:
        lock.release()
