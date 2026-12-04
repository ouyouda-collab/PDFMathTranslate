import asyncio
import threading
import unittest
from unittest.mock import Mock, patch
from pdf2zh.checkpoints import _translate_batch
from pdf2zh.kernel.precise import PreciseTranslationError
from pdf2zh.kernel.protocol import TranslateRequest

class TestBatchRecovery(unittest.TestCase):
    def setUp(self):
        self.request = TranslateRequest(files=['input.pdf'], service='openai', thread=4)
        self.error = PreciseTranslationError(1, 'APIConnectionError: Connection error.')

    @patch('pdf2zh.checkpoints.time.sleep')
    def test_reconnects_same_batch_with_single_worker(self, sleep):
        kernel = Mock()
        kernel.translate.side_effect = [self.error, ['success']]
        progress = Mock()
        self.assertEqual(_translate_batch(kernel, self.request, progress, None), ['success'])
        retry = kernel.translate.call_args.args[0]
        self.assertEqual(retry.files, self.request.files)
        self.assertEqual(retry.thread, 1)
        self.assertEqual(self.request.thread, 4)
        self.assertIn('重试 1/2', progress.call_args.args[0]['stage'])

    @patch('pdf2zh.checkpoints.time.sleep')
    def test_watchdog_timeout_recovers_from_same_checkpoint(self, sleep):
        kernel = Mock()
        kernel.translate.side_effect = [TimeoutError('worker stalled'), ['success']]
        self.assertEqual(_translate_batch(kernel, self.request, None, None), ['success'])
        self.assertEqual(kernel.translate.call_args.args[0].thread, 1)

    @patch('pdf2zh.checkpoints.time.sleep')
    def test_recovery_is_bounded(self, sleep):
        kernel = Mock()
        kernel.translate.side_effect = self.error
        with self.assertRaises(PreciseTranslationError):
            _translate_batch(kernel, self.request, None, None)
        self.assertEqual(kernel.translate.call_count, 3)

    @patch('pdf2zh.checkpoints.time.sleep')
    def test_server_outage_keeps_retrying_the_same_model_and_batch(self, sleep):
        self.request.envs = {'OPENAI_MODEL': 'original'}
        kernel = Mock()
        kernel.translate.side_effect = [PreciseTranslationError(1, f'HTTP {status}')
                                       for status in (500, 502, 503, 504)] + [['success']]
        self.assertEqual(_translate_batch(kernel, self.request, None, None), ['success'])
        for call in kernel.translate.call_args_list[1:]:
            retry = call.args[0]
            self.assertEqual((retry.files, retry.envs, retry.thread),
                             (self.request.files, self.request.envs, 1))
        self.assertEqual(sleep.call_count, 15 + 30 + 60 + 120)

    def test_authentication_error_is_not_retried(self):
        kernel = Mock()
        kernel.translate.side_effect = PreciseTranslationError(1, 'Error code: 401')
        with self.assertRaises(PreciseTranslationError):
            _translate_batch(kernel, self.request, None, None)
        self.assertEqual(kernel.translate.call_count, 1)

    @patch('pdf2zh.checkpoints.time.sleep')
    def test_cancel_during_server_backoff_prevents_the_next_request(self, sleep):
        event = threading.Event()
        sleep.side_effect = lambda _: event.set()
        kernel = Mock()
        kernel.translate.side_effect = PreciseTranslationError(1, 'HTTP 503')
        with self.assertRaises(asyncio.CancelledError):
            _translate_batch(kernel, self.request, None, event)
        self.assertEqual(kernel.translate.call_count, 1)

    def test_cancel_interrupts_recovery(self):
        event = threading.Event()
        event.set()
        kernel = Mock()
        kernel.translate.side_effect = self.error
        with self.assertRaises(asyncio.CancelledError):
            _translate_batch(kernel, self.request, None, event)
        self.assertEqual(kernel.translate.call_count, 1)
