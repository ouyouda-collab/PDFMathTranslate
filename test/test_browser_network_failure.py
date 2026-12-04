import os
import unittest
from unittest.mock import patch
import requests
from pdf2zh.google_browser import browser_response
from pdf2zh.google_transport import GoogleTranslateTransport
from pdf2zh.kernel.precise import PreciseTranslationError
from pdf2zh.gui_errors import describe_translation_error, should_pause_translation_queue


class BrowserNetworkFailure(unittest.TestCase):
    def test_browser_fetch_error_enters_bounded_retry_and_stops_remaining_work(self):
        with patch.dict(os.environ, {'PDF2ZH_GOOGLE_BROWSER_URL': 'http://127.0.0.1:1234',
                                     'PDF2ZH_GOOGLE_BROWSER_TOKEN': 'test'}), \
                patch('pdf2zh.google_browser.requests.Session') as session, \
                patch('pdf2zh.google_transport.time.sleep'):
            client = session.return_value.__enter__.return_value
            client.post.return_value.json.return_value = {'error': 'Google 浏览器请求失败：Failed to fetch'}
            job = GoogleTranslateTransport('en', 'zh')
            for text in ('first', 'second'):
                with self.assertRaises(requests.ConnectionError):
                    job.translate(text)
            self.assertEqual(client.post.call_count, 3)

    def test_progress_cannot_hide_cause_or_make_queue_continue(self):
        error = PreciseTranslationError(0, 'Error translating paragraph. Paragraph: private text Error: Google 浏览器请求失败：Failed to fetch\n' +
                                        '{"type":"progress_start","stage":"Subset font"}\n' * 500)
        self.assertTrue(should_pause_translation_queue(error))
        self.assertEqual(error.error_type, 'ConnectionError')
        message = describe_translation_error(error, 'Google')
        self.assertIn('Failed to fetch', message)
        self.assertNotIn('Subset font', message)
        self.assertNotIn('private text', str(error))

    def test_document_error_does_not_pause_other_books(self):
        self.assertFalse(should_pause_translation_queue(RuntimeError('第 87 页未检测到有效译文')))

    def test_wrapped_connection_and_timeout_pause_queue(self):
        for name in ('ConnectionError', 'Timeout', 'ProxyError', 'SSLError'):
            self.assertTrue(should_pause_translation_queue(PreciseTranslationError(1, name + ': unavailable')))

    def test_fetch_failure_reduces_concurrency_before_recovery(self):
        response = requests.Response()
        response.status_code = 200
        response._content = '[[["译文"]]]'.encode()
        with patch('pdf2zh.google_transport.browser_response', side_effect=[requests.ConnectionError('Failed to fetch'), response]), patch('pdf2zh.google_transport.time.sleep'):
            job = GoogleTranslateTransport('en', 'zh', max_workers=4)
            self.assertEqual(job.translate('hello'), '译文')
            self.assertEqual(job.gate.limit, 2)

    def test_failed_book_is_visible_before_completed_books(self):
        from pdf2zh.directory_queue import summary
        text = summary({'state': 'paused', 'total': 38, 'books': {
            'completed.pdf': {'status': 'done'},
            'failed.pdf': {'status': 'failed', 'error': 'Failed to fetch'}}})
        self.assertLess(text.index('failed.pdf'), text.index('completed.pdf'))
