import asyncio
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from pdf2zh.gui_jobs import Book, BookFailure, BookJobs, DirectoryBatch, account_key


def wait_until(predicate, limit=10):
    end = time.monotonic() + limit
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError("timed out waiting for book state")
        time.sleep(.02)


class TestJobDispatch(unittest.TestCase):
    def setUp(self):
        self.release = {letter: threading.Event() for letter in "ABCDE"}
        self.calls = []
        self.fail = set()
        self.jobs = BookJobs(runner=self.run_one)
        self.addCleanup(self.jobs.shutdown)

    def run_one(self, payload, cancelled, update):
        name = payload["source"]
        self.calls.append(name)
        update({"saved": "5/10", "percent": 50})
        while not self.release[name].wait(.02):
            if cancelled.is_set():
                raise asyncio.CancelledError
        if name in self.fail:
            raise BookFailure("HTTP 429", True)
        return {"outputs": [name+"-mono", name+"-dual"], "record": {"outputs": []}, "saved": "10/10"}

    def submit(self, name, account="one", group=None):
        b = Book(name, name, account, {"mode": "fast", "source": name, "original": name, "request": {}})
        return self.jobs.submit(b, group)

    def status(self, name):
        return self.jobs.snapshot(name)[1]["status"]

    def test_limit_changes_dedupe_and_selective_cancel(self):
        for name in "ABC":
            self.submit(name)
        self.submit("A")
        wait_until(lambda: len(self.calls) == 2)
        self.assertEqual(self.status("C"), "queued")
        self.jobs.set_limit(1)
        self.jobs.cancel_job("A")
        wait_until(lambda: self.status("A") == "cancelled")
        self.assertEqual(self.status("B"), "running")
        self.assertEqual(self.status("C"), "queued")
        self.release["B"].set()
        wait_until(lambda: self.status("C") == "running")
        self.assertEqual(self.jobs.snapshot("B")[1]["outputs"], ["B-mono", "B-dual"])
        self.jobs.set_limit(2)
        self.submit("D")
        wait_until(lambda: self.status("D") == "running")
        self.assertEqual(self.calls.count("A"), 1)

    def test_only_queued_books_with_the_failed_account_pause(self):
        for name in "ABCD":
            self.submit(name, account="other" if name == "D" else "one")
        self.fail.add("A")
        self.release["A"].set()
        wait_until(lambda: self.status("A") == "failed")
        self.assertEqual([self.status(n) for n in "BCD"], ["running", "paused", "running"])
        self.assertIn("429", self.jobs.snapshot("C")[1]["stage"])
        self.jobs.resume("C")
        self.assertEqual(self.status("C"), "queued")
        self.release["D"].set()
        wait_until(lambda: self.status("C") == "running")

    def test_restart_retries_failed_books_but_respects_user_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.jobs.set_limit(1)
            self.jobs.open_store(tmp)
            with self.assertRaisesRegex(RuntimeError, "已有"):
                BookJobs().open_store(tmp)
            group = DirectoryBatch(Path(tmp) / "report.json")
            for name in "ABCDE":
                self.submit(name, group=group)
            self.jobs.pause("C")
            self.jobs.cancel_job("D")
            self.jobs.cancel_job("E")
            self.jobs.remove("E")
            self.fail.add("A")
            self.release["A"].set()
            wait_until(lambda: self.status("B") == "paused")
            self.jobs.shutdown()
            self.fail.clear()
            self.jobs = BookJobs(limit=1, runner=self.run_one)
            self.addCleanup(self.jobs.shutdown)
            self.jobs.open_store(tmp)
            wait_until(lambda: self.status("A") == "done")
            self.assertEqual([self.status(n) for n in "BCD"], ["running", "held", "cancelled"])
            self.assertNotIn("E", self.jobs.books)
            wait_until(lambda: "B" in self.calls)
            self.assertEqual(self.calls, ["A", "A", "B"])
            self.assertEqual(self.jobs.books["B"].groups, self.jobs.books["C"].groups)
            self.jobs.shutdown()

    def test_stored_credentials_are_matched_before_resuming(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.jobs.open_store(tmp)
            req = {"service": "openai", "envs": {"OPENAI_API_KEY": "private-test-value"}}
            self.jobs.submit(Book("A", "A", "one", {"mode": "fast", "source": "A",
                                                    "original": None, "request": req}))
            self.jobs.shutdown()
            self.assertNotIn("private-test-value", (Path(tmp)/".book-queue/jobs.json").read_text())
            self.jobs = BookJobs(runner=self.run_one)
            self.addCleanup(self.jobs.shutdown)
            with patch("pdf2zh.config.ConfigManager.get_translator_by_name", return_value={}):
                self.jobs.open_store(tmp)
            self.assertEqual(self.status("A"), "failed")
            self.assertEqual(self.calls, ["A"])
            with patch("pdf2zh.config.ConfigManager.get_translator_by_name", return_value=req["envs"]):
                self.jobs.resume("A")
            self.assertEqual(self.status("A"), "running")
            self.jobs.shutdown()

    def test_user_pause_is_independent_of_account_pause(self):
        for name in "ABCD":
            self.submit(name)
        self.jobs.pause("C")
        self.fail.add("A")
        self.release["A"].set()
        wait_until(lambda: self.status("D") == "paused")
        self.assertEqual(self.status("C"), "held")
        self.jobs.resume("C")
        self.assertEqual([self.status(n) for n in "BCD"], ["running", "paused", "paused"])

    def test_directory_cancel_preserves_separate_submissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = DirectoryBatch(Path(tmp)/"report.json")
            for name in "ABC":
                self.submit(name, group=group)
            self.submit("B")  # the same book is also wanted independently
            self.submit("D")
            self.jobs.cancel_job("A", directory=True)
            wait_until(lambda: self.status("A") == "cancelled")
            self.assertEqual([self.status(n) for n in "BCD"], ["running", "cancelled", "running"])
            self.release["B"].set()
            wait_until(lambda: self.status("B") == "done")

    def test_account_identity_ignores_model_but_not_key_or_endpoint(self):
        env = {"OPENAI_API_KEY": "test-secret", "OPENAI_MODEL": "one", "OPENAI_BASE_URL": "mock"}
        account = account_key("OpenAI", env)
        self.assertEqual(account, account_key("OpenAI", {**env, "OPENAI_MODEL": "two"}))
        self.assertNotEqual(account, account_key("OpenAI", {**env, "OPENAI_API_KEY": "other"}))
        self.assertNotEqual(account, account_key("OpenAI", {**env, "OPENAI_BASE_URL": "elsewhere"}))
        self.assertNotIn("test-secret", account)

    def test_remove_only_stopped_book_and_clear_last_selection(self):
        from pdf2zh import gui
        state = {}
        with patch.object(gui, "local_jobs", self.jobs):
            self.submit("A")
            self.submit("B")
            gui.choose_book("A", state)
            gui.remove_selected("A", state)
            self.assertEqual(self.status("A"), "running")
            self.jobs.cancel_job("A")
            wait_until(lambda: self.status("A") == "cancelled")
            result = gui.remove_selected("A", state)
            self.assertEqual(result[0]["value"], "B")
            self.assertEqual(self.status("B"), "running")
            self.release["B"].set()
            wait_until(lambda: self.status("B") == "done")
            result = gui.remove_selected("B", state)
            self.assertEqual(result[0]["choices"], [])
            self.assertIsNone(result[7])  # Preview
            self.assertFalse(result[10]["visible"])
            self.assertEqual(self.jobs.snapshot("A"), ([], None))

    def test_remove_clears_matching_upload_and_remembered_file(self):
        from pdf2zh import gui
        from pdf2zh.local_output import digest

        with tempfile.TemporaryDirectory() as tmp, patch.object(gui, "local_jobs", self.jobs), patch.object(
                gui, "LAST_GUI_FILE", Path(tmp) / "selection.json"):
            source = Path(tmp) / "book.pdf"
            uploaded = Path(tmp) / "uploads" / source.name
            uploaded.parent.mkdir()
            source.write_bytes(b"first book")
            for matches in (False, True):
                uploaded.write_bytes(source.read_bytes() if matches else b"another book")
                gui.remember_gui_file(source, source)
                job = Book("A", source.name, "one", dict(source=str(source), original=str(source),
                           mode="fast", source_hash=digest(source).hex()), status="done")
                self.jobs.books["A"] = job
                state = {}
                gui.choose_book("A", state)
                result = gui.remove_selected("A", state, str(uploaded), str(source))
                self.assertEqual(result[-2], None if matches else gui.gr.skip())
                self.assertEqual(result[-1], "")
                self.assertEqual(result[7], None if matches else str(uploaded))
                self.assertIsNone(gui.restore_gui_file()[0])
                self.assertTrue(source.exists())

    def test_refresh_restores_file_and_missing_file_is_safe(self):
        from pdf2zh import gui
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pdf = root / "book.pdf"
            pdf.write_bytes(b"pdf")
            with patch.object(gui, "LAST_GUI_FILE", root / "last.json"):
                gui.remember_gui_file(pdf, pdf)
                self.assertEqual(gui.restore_gui_file(), (str(pdf), str(pdf), str(pdf)))
                pdf.unlink()
                self.assertEqual(gui.restore_gui_file(), (None, None, ""))
