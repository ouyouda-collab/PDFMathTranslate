import asyncio
import subprocess
import sys
import threading
import time
import unittest
from pdf2zh.kernel.worker_guard import WorkerGuard


class TestWorkerGuard(unittest.TestCase):
    def launch(self):
        p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], start_new_session=True)
        self.addCleanup(lambda: p.kill() if p.poll() is None else None)
        self.addCleanup(p.wait, 3)
        return p

    def test_silent_worker_stops_instead_of_hanging(self):
        p = self.launch()
        guard = WorkerGuard(p, timeout=.1)
        guard.start()
        p.wait(timeout=3)
        guard.close()
        self.assertIsInstance(guard.error, TimeoutError)

    def test_cancel_stops_even_without_stderr(self):
        p = self.launch()
        cancel = threading.Event()
        guard = WorkerGuard(p, cancel)
        guard.start()
        cancel.set()
        p.wait(timeout=3)
        guard.close()
        self.assertIsInstance(guard.error, asyncio.CancelledError)

    def test_repeated_progress_does_not_mask_stall(self):
        guard = WorkerGuard(None)
        event = {"type": "progress_update", "stage": "layout", "stage_current": 1}
        guard.progress(event)
        before = guard.updated
        time.sleep(.01)
        guard.progress(event)
        self.assertEqual(before, guard.updated)
        guard.progress({**event, "stage_current": 2})
        self.assertGreater(guard.updated, before)

    def test_only_new_stream_content_counts_as_progress(self):
        guard = WorkerGuard(None)
        guard.progress({'type': 'progress_start', 'stage': 'Automatic Term Extraction'})
        event = {'type': 'request_progress', 'request_id': 'a', 'received': 10}
        guard.progress(event)
        before = guard.updated
        guard.progress(event)
        self.assertEqual(before, guard.updated)
        guard.progress({**event, 'received': 11})
        self.assertGreater(guard.updated, before)
        self.assertEqual(guard.stage, 'Automatic Term Extraction')
