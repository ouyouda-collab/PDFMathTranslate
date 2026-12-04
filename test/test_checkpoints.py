import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pymupdf import Document, Rect

from pdf2zh.checkpoints import translate_with_checkpoints
from pdf2zh.kernel.protocol import TranslateRequest, TranslateResult
from pdf2zh.translation_validation import ProseOverlap, validate_translation


class FakeKernel:
    version = "test-1"

    def __init__(self, mode="precise", fail_on=None, cancel_on=None):
        self.name = mode
        self.fail_on = fail_on
        self.cancel_on = cancel_on
        self.calls = []

    def translate(self, request, callback=None, cancellation_event=None):
        with Document(request.files[0]) as source, Document() as mono, Document() as dual:
            self.calls.append([page.get_text().strip() for page in source])
            if len(self.calls) == self.fail_on:
                raise TimeoutError("simulated network timeout")
            for index, page in enumerate(source):
                target = mono.new_page(width=page.rect.width, height=page.rect.height)
                target.insert_text((20, 40), "Translated " + page.get_text().strip())
            for index, page in enumerate(source):
                if self.name == "fast":
                    dual.insert_pdf(source, from_page=index, to_page=index)
                    dual.insert_pdf(mono, from_page=index, to_page=index)
                else:
                    bilingual = dual.new_page(width=2 * page.rect.width, height=page.rect.height)
                    bilingual.show_pdf_page(Rect(0, 0, page.rect.width, page.rect.height), source, index)
                    bilingual.show_pdf_page(Rect(page.rect.width, 0, 2 * page.rect.width, page.rect.height), mono, index)
            output = Path(request.output)
            mono_path, dual_path = output / "mono.pdf", output / "dual.pdf"
            mono.save(mono_path)
            dual.save(dual_path)
        if callback:
            callback({"overall_progress": 100})
        if len(self.calls) == self.cancel_on:
            cancellation_event.set()
        return [TranslateResult(mono_pdf=mono_path, dual_pdf=dual_path)]


class TestCheckpoints(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / "book.pdf"
        self.make_source()
        self.request = TranslateRequest(files=[str(self.source)], output=str(self.directory / "output"),
                                        service="google", envs={"OPENAI_API_KEY": "private-test-key"})

    def make_source(self, prefix="Source"):
        with Document() as source:
            for number in range(1, 8):
                source.new_page(width=200, height=120).insert_text((20, 40), f"{prefix} page {number}")
            source.set_toc([[1, "Start", 1], [1, "Later", 5]])
            source.save(self.source)

    def run_translation(self, kernel, **kwargs):
        return translate_with_checkpoints(kernel, self.request, batch_size=2, **kwargs)

    def manifests(self):
        return list((self.directory / "output" / ".checkpoints").glob("*/progress.json"))

    def test_retry_after_process_restart_skips_saved_batches(self):
        messages = []
        first = FakeKernel(fail_on=2)
        with self.assertRaises(TimeoutError):
            self.run_translation(first, on_checkpoint=messages.append)
        self.assertIn("2/7", messages[-1])
        manifest = json.loads(self.manifests()[0].read_text())
        self.assertEqual(len(manifest["completed"]), 1)
        self.assertNotIn("private-test-key", self.manifests()[0].read_text())
        restarted = FakeKernel()
        result = self.run_translation(restarted)[0]
        self.assertEqual(len(restarted.calls), 3)
        self.assertEqual(restarted.calls[0][0], "Source page 3")
        with Document(result.mono_pdf) as mono, Document(result.dual_pdf) as dual:
            self.assertEqual(len(mono), 7)
            self.assertEqual(len(dual), 7)
            self.assertTrue(all("Translated" in page.get_text() for page in mono))
            self.assertEqual(mono.get_toc()[1], [1, "Later", 5])

    def test_overlap_rerenders_only_the_failed_batch_before_publishing(self):
        kernel = FakeKernel()
        original = kernel.translate
        repair_instructions = []

        def translate(request, **kwargs):
            repair_instructions.append(request.envs.get('PROSE_REPAIR_SITES'))
            return original(request, **kwargs)

        kernel.translate = translate

        def validate(source, mono, dual, lang_in, lang_out, pages):
            if pages == [2, 3] and not repair_instructions[-1]:
                raise ProseOverlap(3, 75, 20, 120)
            validate_translation(source, mono, dual, lang_in, lang_out, pages)

        with patch('pdf2zh.checkpoints.validate_translation', side_effect=validate):
            self.run_translation(kernel)
        self.assertEqual([call[0] for call in kernel.calls],
                         ['Source page 1', 'Source page 3', 'Source page 3', 'Source page 5', 'Source page 7'])
        self.assertEqual(json.loads(repair_instructions[2]), {'1': [[20, 75, 120]]})
        self.assertEqual(sum(bool(value) for value in repair_instructions), 1)
        restarted = FakeKernel()
        self.run_translation(restarted)
        self.assertFalse(restarted.calls)

    def test_unresolved_overlap_preserves_the_previous_checkpoint(self):
        kernel = FakeKernel()

        def validate(source, mono, dual, lang_in, lang_out, pages):
            if pages == [2, 3]:
                raise ProseOverlap(3, 75, 20, 120)

        with patch('pdf2zh.checkpoints.validate_translation', side_effect=validate):
            with self.assertRaises(ProseOverlap):
                self.run_translation(kernel)
        self.assertEqual(len(kernel.calls), 3)
        self.assertEqual(list(json.loads(self.manifests()[0].read_text())['completed']), ['0'])

    def test_finished_job_does_not_call_translator_again(self):
        self.run_translation(FakeKernel())
        repeat = FakeKernel()
        self.run_translation(repeat)
        self.assertEqual(repeat.calls, [])

    def test_openai_transport_fallback_survives_batch_and_run_restart(self):
        self.request.service = 'openai'
        self.request.envs['OPENAI_STREAM'] = 'true'
        kernel = FakeKernel()
        original = kernel.translate
        paths = []
        def translate(request, **kwargs):
            path = Path(request.envs['OPENAI_TRANSPORT_STATE'])
            paths.append(path)
            if len(paths) > 1:
                self.assertEqual(json.loads(path.read_text()), {'stream': False})
            path.write_text(json.dumps({'stream': False}))
            return original(request, **kwargs)
        kernel.translate = translate
        self.run_translation(kernel)
        self.assertEqual(len(set(paths)), 1)
        self.assertNotIn('OPENAI_TRANSPORT_STATE', self.request.envs)
        resumed = FakeKernel()
        self.run_translation(resumed)
        self.assertEqual(resumed.calls, [])
        self.assertEqual(len(self.manifests()), 1)

    def test_selection_with_only_scan_pages_requires_ocr(self):
        with Document() as doc:
            doc.new_page().insert_text((20, 40), "Unselected text")
            doc.new_page().draw_rect(Rect(20, 20, 100, 80), fill=(1, 0, 0))
            doc.save(self.source)
        self.request.pages = [1]
        kernel = FakeKernel()
        with self.assertRaisesRegex(ValueError, "OCR"):
            self.run_translation(kernel)
        self.assertEqual(kernel.calls, [])
        self.assertFalse(list(Path(self.request.output).glob("*.pdf")))

    def test_precise_image_only_final_batch_is_preserved_and_reported(self):
        with Document() as doc:
            for number in range(3):
                page = doc.new_page(width=200, height=120)
                if number < 2:
                    page.insert_text((20, 40), "Text page")
                else:
                    page.draw_rect(Rect(20, 20, 100, 80), fill=(1, 0, 0))
            doc.save(self.source)
        kernel = FakeKernel()
        messages = []
        result = self.run_translation(kernel, on_checkpoint=messages.append)[0]
        self.assertEqual(len(kernel.calls), 1)
        self.assertIn("未翻译图片文字", messages[-1])
        with Document(self.source) as source, Document(result.mono_pdf) as mono, Document(result.dual_pdf) as dual:
            self.assertEqual(len(mono), 3)
            self.assertEqual(len(dual), 3)
            self.assertEqual(source[2].get_pixmap().samples, mono[2].get_pixmap().samples)
        retry = FakeKernel()
        self.run_translation(retry, on_checkpoint=messages.append)
        self.assertEqual(retry.calls, [])
        self.assertIn("未翻译图片文字", messages[-1])

    def test_selected_pages_and_fast_dual_keep_original_page_order(self):
        self.request.pages = [1, 2, 5]
        result = self.run_translation(FakeKernel(mode="fast"))[0]
        with Document(result.mono_pdf) as mono, Document(result.dual_pdf) as dual:
            self.assertEqual(len(mono), 7)
            self.assertEqual(len(dual), 14)
            for number in range(7):
                self.assertEqual("Translated" in mono[number].get_text(), number in self.request.pages)
                self.assertIn(f"page {number + 1}", dual[2 * number].get_text())
            self.assertEqual(dual.get_toc()[1], [1, "Later", 9])

    def test_missing_checkpoint_output_is_retranslated(self):
        with self.assertRaises(TimeoutError):
            self.run_translation(FakeKernel(fail_on=3))
        manifest_path = self.manifests()[0]
        manifest = json.loads(manifest_path.read_text())
        (manifest_path.parent / manifest["completed"]["0"]["mono"]).unlink()
        retry = FakeKernel()
        self.run_translation(retry)
        self.assertEqual(len(retry.calls), 3)
        self.assertEqual(retry.calls[0][0], "Source page 1")
        self.assertNotIn(["Source page 3", "Source page 4"], retry.calls)

    def test_model_changes_invalidate_but_credential_changes_do_not(self):
        self.run_translation(FakeKernel())
        self.request.envs["OPENAI_API_KEY"] = "rotated-key"
        self.request.thread = 1
        retry = FakeKernel()
        self.run_translation(retry)
        self.assertEqual(retry.calls, [])
        self.request.envs["OPENAI_MODEL"] = "another-model"
        changed = FakeKernel()
        self.run_translation(changed)
        self.assertEqual(len(changed.calls), 4)

    def test_changed_source_and_ignore_cache_do_not_reuse_saved_pages(self):
        self.run_translation(FakeKernel())
        self.make_source("Different")
        changed = FakeKernel()
        self.run_translation(changed)
        self.assertEqual(len(changed.calls), 4)
        self.request.ignore_cache = True
        for _ in range(2):
            fresh = FakeKernel()
            self.run_translation(fresh)
            self.assertEqual(len(fresh.calls), 4)

    def test_merge_failure_can_retry_without_translating_again(self):
        with patch("pdf2zh.checkpoints._assemble", side_effect=OSError("disk busy")):
            with self.assertRaises(OSError):
                self.run_translation(FakeKernel())
        retry = FakeKernel()
        self.run_translation(retry)
        self.assertEqual(retry.calls, [])

    def test_fresh_run_can_resume_after_unchecking_ignore_cache(self):
        self.run_translation(FakeKernel())
        self.request.ignore_cache = True
        with self.assertRaises(TimeoutError):
            self.run_translation(FakeKernel(fail_on=2))
        self.request.ignore_cache = False
        retry = FakeKernel()
        self.run_translation(retry)
        self.assertEqual(len(retry.calls), 3)
        self.assertEqual(retry.calls[0][0], "Source page 3")

    def test_cancellation_preserves_completed_batches(self):
        cancellation = asyncio.Event()
        with self.assertRaises(asyncio.CancelledError):
            self.run_translation(FakeKernel(cancel_on=1), cancellation_event=cancellation)
        retry = FakeKernel()
        self.run_translation(retry)
        self.assertEqual(len(retry.calls), 3)

    def test_progress_counts_restored_pages(self):
        with self.assertRaises(TimeoutError):
            self.run_translation(FakeKernel(fail_on=2))
        events = []
        self.run_translation(FakeKernel(), callback=events.append)
        self.assertGreaterEqual(events[0]["overall_progress"], 200 / 7)
        self.assertIn("已恢复 2 页", events[0]["stage"])

    def test_disk_full_preflight_cleans_then_continues(self):
        from types import SimpleNamespace
        kernel = FakeKernel()
        events = []
        with patch("pdf2zh.checkpoints.shutil.disk_usage", side_effect=[
            SimpleNamespace(free=0), *[SimpleNamespace(free=2**30)] * 8
        ]), patch("pdf2zh.disk_recovery.clear_caches", return_value=2**20) as clean:
            self.run_translation(kernel, callback=events.append)
        clean.assert_called_once()
        self.assertEqual(len(kernel.calls), 4)
        self.assertTrue(any("清理" in e["stage"] for e in events))

    def test_disk_full_in_native_worker_resumes_original_fresh_run(self):
        kernel = FakeKernel()
        self.request.ignore_cache = True
        translate = kernel.translate
        output_dirs = []
        def fail_once(request, **kwargs):
            output_dirs.append(request.output)
            if len(output_dirs) == 2:
                raise RuntimeError("cannot fwrite: No space left on device")
            return translate(request, **kwargs)
        kernel.translate = fail_once
        with patch("pdf2zh.disk_recovery.clear_caches", return_value=2**20):
            result = self.run_translation(kernel)[0]
        self.assertEqual(output_dirs[1], output_dirs[2])
        self.assertEqual(len(output_dirs), 5)
        self.assertEqual(len(list(self.directory.rglob("progress.json"))), 1)
        with Document(result.dual_pdf) as dual:
            self.assertEqual(len(dual), 7)

    def test_disk_full_during_manifest_commit_and_final_assembly(self):
        import errno
        from pdf2zh import checkpoints
        write = checkpoints._write_json
        assemble = checkpoints._assemble
        failed = set()
        def write_once(path, value):
            if path.name == "progress.json" and value["completed"] and not failed:
                failed.add("commit")
                raise OSError(errno.ENOSPC, "disk full")
            write(path, value)
        def assemble_once(*args):
            if "assembly" not in failed:
                failed.add("assembly")
                raise OSError(errno.ENOSPC, "disk full")
            return assemble(*args)
        kernel = FakeKernel()
        before = self.source.read_bytes()
        with patch("pdf2zh.checkpoints._write_json", side_effect=write_once), \
             patch("pdf2zh.checkpoints._assemble", side_effect=assemble_once), \
             patch("pdf2zh.disk_recovery.clear_caches", return_value=2**20):
            result = self.run_translation(kernel)[0]
        self.assertEqual(failed, {"commit", "assembly"})
        self.assertEqual(len(kernel.calls), 4)
        self.assertEqual(self.source.read_bytes(), before)
        with Document(result.mono_pdf) as mono:
            self.assertEqual(len(mono), 7)


if __name__ == "__main__":
    unittest.main()
