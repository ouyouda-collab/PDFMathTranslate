import multiprocessing
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from pdf2zh.google_rate_limit import GoogleRequestGate, GoogleRateLimitError


def enter_gate(path, queue):
    with GoogleRequestGate(path, interval=0.05).request():
        start = time.time()
        time.sleep(0.05)
        queue.put((start, time.time()))


class TestGoogleRateLimit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'rate.db'

    def test_legacy_cooldown_is_discarded_without_waiting(self):
        import sqlite3
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE rate (id INTEGER PRIMARY KEY, next_at REAL, until_at REAL, strikes INTEGER, last_429 REAL)')
            db.execute('INSERT INTO rate VALUES (1, 4600, 4600, 5, 1000)')
        with patch('pdf2zh.google_rate_limit.time.time', return_value=1001), \
                patch('pdf2zh.google_rate_limit.time.sleep') as sleep:
            with GoogleRequestGate(self.path).request() as state:
                self.assertEqual(state['until_at'], 0)
                self.assertEqual(state['strikes'], 0)
                self.assertEqual(state['next_at'], 1002)
            sleep.assert_not_called()
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute('SELECT until_at, strikes FROM rate').fetchone(), (0, 0))

    def test_cross_process_calls_never_overlap(self):
        ctx = multiprocessing.get_context('spawn')
        q = ctx.Queue()
        workers = [ctx.Process(target=enter_gate, args=(str(self.path), q)) for _ in range(3)]
        for worker in workers:
            worker.start()
        intervals = sorted(q.get(timeout=20) for _ in workers)
        for worker in workers:
            worker.join(10)
            self.assertEqual(worker.exitcode, 0)
        for earlier, later in zip(intervals, intervals[1:]):
            self.assertGreaterEqual(later[0], earlier[1])
        q.close()

    def test_threads_wait_outside_sqlite_busy_timeout(self):
        import sqlite3
        from concurrent.futures import ThreadPoolExecutor
        connect = sqlite3.connect

        def short_timeout(*args, **kwargs):
            kwargs['timeout'] = 0.001
            return connect(*args, **kwargs)

        def request(_):
            with GoogleRequestGate(self.path, interval=0).request():
                time.sleep(0.02)

        with patch('pdf2zh.google_rate_limit.sqlite3.connect', side_effect=short_timeout):
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(request, range(8)))

    def test_network_failure_still_persists_next_request_gap(self):
        with patch('pdf2zh.google_rate_limit.time.time', return_value=1000):
            with self.assertRaises(TimeoutError):
                with GoogleRequestGate(self.path).request():
                    raise TimeoutError()
            with patch('pdf2zh.google_rate_limit.time.sleep') as sleep:
                with GoogleRequestGate(self.path).request():
                    pass
                self.assertEqual(sleep.call_args.args[0], 1)

    def test_429_stops_current_job_but_new_job_can_retry(self):
        import requests
        from pdf2zh.google_transport import GoogleTranslateTransport
        limited = requests.Response()
        limited.status_code = 429
        limited.headers['Retry-After'] = '3600'
        success = requests.Response()
        success.status_code = 200
        success._content = '[[["你好"]]]'.encode()
        with patch('pdf2zh.google_rate_limit.STATE_PATH', self.path), \
                patch('pdf2zh.google_transport.browser_response', return_value=None), \
                patch('pdf2zh.google_rate_limit.time.sleep'), \
                patch('pdf2zh.google_transport.requests.Session') as session:
            session.return_value.get.side_effect = [limited, limited, limited, success]
            job = GoogleTranslateTransport('en', 'zh')
            for _ in range(2):
                with self.assertRaises(GoogleRateLimitError):
                    job.translate('Hello')
            self.assertEqual(session.return_value.get.call_count, 3)
            self.assertEqual(GoogleTranslateTransport('en', 'zh').translate('Hello'), '你好')
            self.assertEqual(session.return_value.get.call_count, 4)
