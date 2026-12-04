import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pdf2zh.google_browser import BrowserJobs, browser_response


class TestBrowserJobs(unittest.TestCase):
    def test_waiting_browser_is_woken_by_new_work(self):
        jobs = BrowserJobs()
        jobs.poll()
        with ThreadPoolExecutor() as pool:
            poll = pool.submit(jobs.poll, 2.5)
            started = time.monotonic()
            pending = pool.submit(jobs.submit, {'text': 'hello'}, 2)
            job = poll.result(timeout=1)
            self.assertLess(time.monotonic() - started, 1)
            self.assertEqual(job['text'], 'hello')
            self.assertIsNone(jobs.poll())
            jobs.complete(job['id'], {'status': 200})
            self.assertEqual(pending.result(), {'status': 200})

    def test_idle_poll_is_bounded(self):
        jobs = BrowserJobs()
        start = time.monotonic()
        self.assertIsNone(jobs.poll(.02))
        self.assertGreaterEqual(time.monotonic() - start, .015)

    def test_requires_live_browser(self):
        with self.assertRaisesRegex(RuntimeError, '刷新'):
            BrowserJobs().submit({'text': 'hello'})

    def test_single_delivery_and_result(self):
        jobs = BrowserJobs()
        jobs.poll()
        with ThreadPoolExecutor() as pool:
            future = pool.submit(jobs.submit, {'text': 'hello'}, 1)
            job = None
            for _ in range(100):
                job = jobs.poll()
                if job:
                    break
                time.sleep(.001)
            self.assertEqual(job['text'], 'hello')
            self.assertIsNone(jobs.poll())  # another tab cannot duplicate it
            self.assertTrue(jobs.complete(job['id'], {'status': 200}))
            self.assertFalse(jobs.complete(job['id'], {'status': 429}))
            self.assertEqual(future.result(), {'status': 200})
        self.assertEqual(jobs.jobs, {})

    def test_timed_out_job_is_never_replayed(self):
        jobs = BrowserJobs()
        jobs.poll()
        with self.assertRaises(TimeoutError):
            jobs.submit({'text': 'hello'}, .001)
        self.assertIsNone(jobs.poll())
        self.assertFalse(jobs.complete('expired', {}))

    def test_cli_without_browser_keeps_existing_transport(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(browser_response('hello', 'en', 'zh'))

    def test_bridge_returns_http_status_and_retry_after(self):
        with patch.dict(os.environ, {'PDF2ZH_GOOGLE_BROWSER_URL':'http://127.0.0.1:1234',
                                     'PDF2ZH_GOOGLE_BROWSER_TOKEN':'local-test'}), \
                patch('pdf2zh.google_browser.requests.Session') as session:
            client = session.return_value.__enter__.return_value
            client.post.return_value.json.return_value = {'status':429, 'body':'limited', 'headers':{'Retry-After':'900'}}
            response = browser_response('hello', 'en', 'zh')
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers['Retry-After'], '900')
            self.assertFalse(client.trust_env)

    def test_disconnected_browser_does_not_fall_back_to_python_google(self):
        from pdf2zh.google_transport import GoogleTranslateTransport
        from contextlib import contextmanager
        @contextmanager
        def gate():
            yield {}
        with patch('pdf2zh.google_transport.GoogleRequestGate') as limiter, \
                patch('pdf2zh.google_transport.browser_response', side_effect=RuntimeError('browser closed')), \
                patch('pdf2zh.google_transport.requests.Session') as session:
            limiter.return_value.request.side_effect = gate
            with self.assertRaisesRegex(RuntimeError, 'browser closed'):
                GoogleTranslateTransport('en','zh').translate('Hello')
            session.assert_not_called()
