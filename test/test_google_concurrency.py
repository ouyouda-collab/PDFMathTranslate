import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import requests
from pdf2zh.google_rate_limit import AdaptiveGoogleGate
from pdf2zh.google_transport import GoogleTranslateTransport


def response(status, text='译文'):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps([[[text]]]).encode()
    return r


class TestGoogleConcurrency(unittest.TestCase):
    def test_actual_transport_overlaps_four_requests_without_mixing_text(self):
        active = peak = 0
        lock = threading.Lock()
        barrier = threading.Barrier(4)
        def network(text, source, target):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            barrier.wait(timeout=3)
            with lock:
                active -= 1
            return response(200, '译文:' + text)
        job = GoogleTranslateTransport('en', 'zh', max_workers=4)
        with patch('pdf2zh.google_transport.browser_response', side_effect=network):
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(job.translate, map(str, range(8))))
        self.assertEqual(peak, 4)
        self.assertEqual(results, ['译文:' + str(i) for i in range(8)])

    def test_rate_limit_wave_halves_once_and_next_batch_retains_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            gate = AdaptiveGoogleGate(4, path)
            gate.limited(0)
            gate.limited(0)
            self.assertEqual(gate.limit, 2)
            next_batch = AdaptiveGoogleGate(4, path)
            self.assertEqual(next_batch.limit, 2)
            next_batch.limited(0)
            self.assertEqual(next_batch.limit, 1)
            next_batch.limited(1)
            self.assertEqual(next_batch.limit, 1)

    def test_failed_paragraph_retried_at_lower_concurrency(self):
        job = GoogleTranslateTransport('en', 'zh', max_workers=4)
        with patch('pdf2zh.google_transport.browser_response',
                   side_effect=[response(429), response(429), response(200)]) as network,                 patch('pdf2zh.google_transport.time.sleep'):
            self.assertEqual(job.translate('hello'), '译文')
        self.assertEqual(job.gate.limit, 1)
        self.assertEqual(network.call_count, 3)

    def test_reduced_gate_limits_new_requests_to_two(self):
        gate = AdaptiveGoogleGate(4)
        gate.limited(0)
        active = peak = 0
        lock = threading.Lock()
        def work(_):
            nonlocal active, peak
            with gate.request():
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(.02)
                with lock:
                    active -= 1
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(work, range(12)))
        self.assertEqual(peak, 2)

    def test_stop_releases_waiters(self):
        gate = AdaptiveGoogleGate(1)
        with ThreadPoolExecutor() as pool:
            with gate.request():
                waiting = pool.submit(lambda: self._enter(gate))
                gate.stop(RuntimeError('stopped'))
                with self.assertRaisesRegex(RuntimeError, 'stopped'):
                    waiting.result(timeout=1)

    @staticmethod
    def _enter(gate):
        with gate.request():
            raise AssertionError('request sent after stop')
