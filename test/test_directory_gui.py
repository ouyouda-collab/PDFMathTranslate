"""End-to-end local submission, process isolation and legacy recovery, without a provider."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pymupdf import Document
from pdf2zh import gui
from pdf2zh.directory_queue import directory_report_path, save_report
from pdf2zh.gui_jobs import BookJobs
from pdf2zh.local_output import digest
from test.test_gui_jobs import wait_until


def offline_workers():
    fixture = Path(__file__).with_name("book_worker_fixture.py")
    popen = subprocess.Popen
    def worker(cmd, *args, **kwargs):
        if cmd == [sys.executable, "-m", "pdf2zh.book_worker"]:
            cmd = [sys.executable, str(fixture)]
        return popen(cmd, *args, **kwargs)
    return patch("pdf2zh.gui_jobs.subprocess.Popen", side_effect=worker)


def run_until_killed(root):
    """Child workbench for the abrupt restart test."""
    import threading
    gui.BOOK_STORAGE = root / "workspace"
    gui.LAST_GUI_FILE = root / "last.json"
    gui.local_jobs = BookJobs(limit=1)
    gui.local_jobs.open_store(gui.BOOK_STORAGE)
    with offline_workers():
        for name in ("First", "Second"):
            gui.start_local_translation(
                "File", None, "", "Google", "English", "French", "All", "", "", "2",
                False, True, "", "precise", "", str(root / (name + ".pdf")), "", {}, None, "",
            )
        threading.Event().wait()


class TestLocalBooks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.storage = self.root/"workspace"
        self.jobs = BookJobs()
        for ctx in (patch.object(gui, "BOOK_STORAGE", self.storage), patch.object(gui, "local_jobs", self.jobs),
                    patch.object(gui, "LAST_GUI_FILE", self.root/"last.json"),
                    patch.dict(os.environ, PDF2ZH_TEST_CONTROL=str(self.root)),
                    offline_workers()):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.addCleanup(self.jobs.shutdown)

    def make_pdf(self, path, text, count=1):
        path.parent.mkdir(exist_ok=True)
        with Document() as pdf:
            for page in range(count):
                pdf.new_page().insert_text((30, 40), f"{text} page {page+1}")
            pdf.save(path)
        return path

    def submit(self, path, mode="precise", directory=False):
        form_state = {}
        gui.start_local_translation(
            "Directory" if directory else "File", None, str(path) if directory else "",
            "Google", "English", "French", "All", "", "", "4", False, False, "", mode,
            "", "" if directory else str(path), "", form_state, None, "",
        )
        return form_state["book"]

    def snapshot(self, key):
        return self.jobs.snapshot(key)[1]

    def finished(self, key):
        wait_until(lambda: self.snapshot(key)["status"] in {"done", "failed", "cancelled"}, 25)
        job = self.snapshot(key)
        self.assertEqual(job["status"], "done", job["stage"])
        return job

    def test_real_process_overlap_cancel_refill_and_restored_selection(self):
        paths = [self.make_pdf(self.root/n/"book.pdf", n) for n in "ABC"]
        for n in "AB":
            (self.root/(n+".hold")).touch()
        a, b, c = [self.submit(p, mode) for p, mode in zip(paths, ["fast", "precise", "fast"])]
        wait_until(lambda: all((self.root/(n+".child")).exists() for n in "AB"), 20)
        self.assertEqual(self.submit(paths[0], "fast"), a)
        self.assertNotEqual((self.root/"A.started").read_text(), (self.root/"B.started").read_text())
        self.assertEqual(self.snapshot(c)["status"], "queued")
        gui.stop_selected(a)
        first = self.finished(c)
        self.assertEqual(self.snapshot(a)["status"], "cancelled")
        self.assertEqual(self.snapshot(b)["status"], "running")
        (self.root/"B.hold").unlink()
        second = self.finished(b)
        self.assertEqual(self.submit(paths[1], "precise"), b)
        self.assertEqual(self.snapshot(b)["status"], "done")
        for label, job, pages in [("C", first, 2), ("B", second, 1)]:
            with Document(job["outputs"][0]) as mono, Document(job["outputs"][1]) as dual:
                self.assertIn("Translated "+label, mono[0].get_text())
                self.assertEqual(len(dual), pages)
            self.assertTrue(all(Path(p).is_file() for p in job["saved_paths"]))
        fresh = {}
        detail = gui.poll_books(fresh, b)
        self.assertEqual(fresh["book"], b)
        self.assertEqual(detail[-4], second["outputs"][0])
        self.assertEqual(detail[-3]["value"], second["outputs"][1])
        self.assertIn("1/1", detail[-1]["value"])
        detail[-1].pop("value")  # Gradio postprocessing may mutate return dicts.
        self.assertIn("1/1", gui.poll_books({}, b)[-1]["value"])
        self.assertEqual(gui.choose_book(c, fresh)[-4], first["outputs"][0])
        (self.root/"A.hold").unlink()
        self.jobs.resume(a)
        self.assertNotEqual(self.finished(a)["outputs"], first["outputs"])
        self.assertEqual(len(list(self.storage.glob("books/*/.checkpoints/*/progress.json"))), 3)

    def test_pause_releases_slot_and_continue_reuses_saved_pages(self):
        self.jobs.set_limit(1)
        hold = self.root / "First.pages-6-7.hold"
        hold.touch()
        path = self.make_pdf(self.root/"first.pdf", "First", 7)
        first = self.submit(path)
        second = self.submit(self.make_pdf(self.root/"second.pdf", "Second"))
        wait_until(lambda: (self.root/"First.child").exists(), 20)
        gui.pause_selected(first, {})
        self.finished(second)
        self.assertEqual(self.submit(path), first)
        detail = gui.choose_book(first, {})
        self.assertEqual(detail[1]["value"], "继续翻译")
        self.assertIn("已暂停", detail[-1]["value"])
        hold.unlink()
        gui.selected_action(first, {})
        self.finished(first)
        self.assertEqual((self.root/"First.batches").read_text().splitlines(),
                         ["pages-1-5", "pages-6-7", "pages-6-7"])

    def test_abrupt_restart_restores_all_books_and_the_same_fresh_run(self):
        self.make_pdf(self.root / "First.pdf", "First", 7)
        self.make_pdf(self.root / "Second.pdf", "Second")
        hold = self.root / "First.pages-6-7.hold"
        hold.touch()
        script = ("from test.test_directory_gui import run_until_killed; "
                  "from pathlib import Path; import sys; run_until_killed(Path(sys.argv[1]))")
        with subprocess.Popen([sys.executable, "-c", script, str(self.root)]) as supervisor:
            try:
                wait_until(lambda: (self.root / "First.child").exists(), 25)
            finally:
                supervisor.kill()
                supervisor.wait()
        self.jobs.set_limit(1)
        self.jobs.open_store(self.storage)
        first, second = self.jobs.books
        self.assertEqual(self.snapshot(second)["status"], "queued")
        hold.unlink()
        self.finished(first)
        self.finished(second)
        self.assertEqual((self.root / "First.batches").read_text().splitlines(),
                         ["pages-1-5", "pages-6-7", "pages-6-7"])
        self.assertEqual((self.root / "Second.batches").read_text().splitlines(), ["pages-1-1"])

    def test_add_button_submits_new_pdf_while_previous_book_keeps_running(self):
        import asyncio
        first = self.make_pdf(self.root/"First.pdf", "First")
        second = self.make_pdf(self.root/"Second.pdf", "Second")
        (self.root/"First.hold").touch()
        key = self.submit(first)
        wait_until(lambda: (self.root/"First.started").exists(), 20)

        # Use the actual Gradio upload handler; a form can still point at the first book.
        session = gui.demo.state_holder["add-book-test"]
        session[gui.state._id] = {"book": key}
        Path(gui.add_book_btn.GRADIO_CACHE).mkdir(parents=True, exist_ok=True)
        upload_dir = Path(self.enterContext(tempfile.TemporaryDirectory(dir=gui.add_book_btn.GRADIO_CACHE)))
        uploaded = upload_dir / second.name
        uploaded.write_bytes(second.read_bytes())
        handler = next(fn for fn in gui.demo.fns.values()
                       if (gui.add_book_btn._id, "upload") in fn.targets)
        inputs = [gui.gr.FileData(path=str(uploaded), orig_name=second.name).model_dump(),
                  "Google", "English", "French", "All", "", "", "2", False, False, "",
                  "fast", str(self.root), None, None, *([""] * gui.env_field_count)]
        asyncio.run(gui.demo.process_api(handler, inputs, state=session))
        second_key = session[gui.state._id]["book"]
        self.assertNotEqual(key, second_key)
        self.assertEqual(self.finished(second_key)["original"], str(second))
        self.assertEqual(self.snapshot(key)["status"], "running")
        self.assertEqual(len(self.jobs.books), 2)

    def test_gui_upload_snapshots_glossary_for_each_engine(self):
        import asyncio
        session = gui.demo.state_holder["glossary-upload-test"]
        session[gui.state._id] = {}
        pdf = self.make_pdf(self.root / "Glossary.pdf", "Example")
        cache = Path(gui.glossary_file.GRADIO_CACHE)
        cache.mkdir(parents=True, exist_ok=True)
        upload_dir = Path(self.enterContext(tempfile.TemporaryDirectory(dir=cache)))
        csv = upload_dir / "terms.csv"
        handler = next(fn for fn in gui.demo.fns.values()
                       if (gui.translate_btn._id, "click") in fn.targets)
        books = []
        def capture(book, group):
            books.append(book)
            return book.key
        with patch.object(self.jobs, "submit", side_effect=capture):
            for service, target in [("OpenAI", "权益"), ("腾讯混元 HY-MT（本机免费）", "所有者权益")]:
                csv.write_text("source,target\nequity," + target)
                fields = ["", "local-test-key", "test-model"] if service == "OpenAI" else []
                fields += [""] * (len(gui.envs) - len(fields))
                inputs = ["File", None, "", service, "English", "Simplified Chinese",
                          "All", "", "", "2", False, False, "", "precise",
                          gui.gr.FileData(path=str(csv), orig_name=csv.name).model_dump(),
                          str(pdf), "", None, *fields]
                asyncio.run(gui.demo.process_api(handler, inputs, state=session))
        paths = [Path(b.payload["request"]["envs"]["BOOK_GLOSSARY"]) for b in books]
        self.assertEqual([json.loads(p.read_text()) for p in paths],
                         [[["equity", "权益"]], [["equity", "所有者权益"]]])

    def test_serial_directory_imports_old_report_and_partial_checkpoints(self):
        from pdf2zh.checkpoints import translate_with_checkpoints
        from pdf2zh.kernel.protocol import TranslateRequest
        from test.test_checkpoints import FakeKernel
        import hashlib

        self.jobs.set_limit(1)
        directory = self.root/"library"
        first = self.make_pdf(directory/"book2.pdf", "First")
        second = self.make_pdf(directory/"book10.pdf", "Second", 7)
        # A previous GUI version had finished the first book and saved 5 pages of the second.
        old_outputs = [self.make_pdf(directory/f"book2-{suffix}.pdf", "Old") for suffix in ("仅中文", "双语")]
        opts = dict(service="Google", page_range="All", pages="", prompt="", vfont="",
                    skip_subset_fonts=False, mode="precise", envs=("",))
        opts.update({"from": "English", "to": "French"})
        path = directory_report_path(directory, opts, self.storage/".directory-queues")
        save_report(path, {"books": {first.name: {"status": "done", "source_hash": digest(first).hex(),
                     "outputs": [{"path": str(p), "sha256": digest(p).hex()} for p in old_outputs]}}})
        legacy = self.storage/"directory-books"/hashlib.sha256(str(second).encode()).hexdigest()[:16]
        req = TranslateRequest(files=[str(second)], output=str(legacy), lang_out="fr", envs={})
        with self.assertRaises(TimeoutError):
            translate_with_checkpoints(FakeKernel(fail_on=2), req)
        a = self.submit(directory, directory=True)
        self.assertEqual([b.name for b in self.jobs.books.values()], ["book2.pdf", "book10.pdf"])
        b = list(self.jobs.books)[1]
        self.assertIn("复用", self.finished(a)["stage"])
        self.finished(b)
        self.assertFalse((self.root/"First.started").exists())
        self.assertEqual((self.root/"Second.batches").read_text().splitlines(), ["pages-6-7"])
        manifest = next((Path(self.jobs.books[b].payload["output"])/".checkpoints").glob("*/progress.json"))
        self.assertEqual(set(json.loads(manifest.read_text())["completed"]), {"0", "5"})
        with Document(self.snapshot(b)["outputs"][0]) as mono:
            self.assertIn("Second page 7", mono[6].get_text())

    def test_malformed_pdf_and_uploaded_link_use_same_entry_and_slots(self):
        bad = self.root/"bad.pdf"
        bad.write_bytes(b"not a PDF")
        broken = self.submit(bad)
        good = self.make_pdf(self.root/"valid.pdf", "Good")
        state = {}
        with patch.object(gui, "download_with_limit", return_value=good):
            gui.start_local_translation("Link", None, "https://example.test/book", "Google", "English",
                "French", "All", "", "", "2", False, False, "", "fast", "", "", "", state, None, "")
        self.finished(state["book"])
        self.assertEqual(self.snapshot(broken)["status"], "failed")
        self.assertFalse(self.jobs.paused)
