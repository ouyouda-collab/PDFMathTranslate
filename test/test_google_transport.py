import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import requests

from pdf2zh.google_transport import GoogleTranslateTransport


def response(data, status=200, headers=None):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(data).encode()
    result.headers.update(headers or {})
    return result


class TestGoogleTransport(unittest.TestCase):
    def setUp(self):
        from contextlib import contextmanager
        @contextmanager
        def request():
            yield {}
        gate = patch("pdf2zh.google_transport.GoogleRequestGate")
        self.gate = gate.start().return_value
        self.gate.request.side_effect = request
        self.addCleanup(gate.stop)

    @patch("pdf2zh.google_transport.requests.Session")
    def test_readest_endpoint_parameters_and_segment_order(self, session):
        session.return_value.get.return_value = response([[["你好", "Hello"], ["世界", "world"]]])
        transport = GoogleTranslateTransport("en", "zh-CN")
        self.assertEqual(transport.translate("Hello world"), "你好世界")
        args, kwargs = session.return_value.get.call_args
        self.assertEqual(args[0], "https://translate.googleapis.com/translate_a/single")
        self.assertEqual(kwargs["params"], {"client": "gtx", "dt": "t", "sl": "en", "tl": "zh-cn", "q": "Hello world"})
        self.assertEqual(kwargs["timeout"], (10, 30))
        self.assertFalse(kwargs["allow_redirects"])
        adapter = session.return_value.mount.call_args.args[1]
        self.assertIsNone(adapter.max_retries.status)
        self.assertEqual(adapter.max_retries.total, 0)

    @patch("pdf2zh.google_transport.requests.Session")
    def test_long_text_is_not_silently_truncated(self, session):
        session.return_value.get.return_value = response([[["译文"]]])
        text = "paragraph text " * 1000
        GoogleTranslateTransport("en", "zh").translate(text)
        chunks = [call.kwargs["params"]["q"] for call in session.return_value.get.call_args_list]
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk) <= 4500 for chunk in chunks))

    @patch("pdf2zh.google_transport.requests.Session")
    def test_bad_and_empty_responses_are_not_cached_as_translations(self, session):
        for data in [{}, [], [None], [[[]]], [[[None]]], [[[""]]]]:
            with self.subTest(data=data):
                session.return_value.get.return_value = response(data)
                with self.assertRaises(ValueError):
                    GoogleTranslateTransport("en", "zh").translate("Hello")

    @patch("pdf2zh.google_transport.requests.Session")
    def test_blank_text_does_not_make_a_request(self, session):
        self.assertEqual(GoogleTranslateTransport("en", "zh").translate(" \n"), " \n")
        session.assert_not_called()

    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_transient_server_errors_recover_through_paced_attempts(self, browser, sleep):
        browser.side_effect = [response({}, 500), response({}, 503), response([[["译文"]]])]
        self.assertEqual(GoogleTranslateTransport("en", "zh").translate("hello"), "译文")
        self.assertEqual(browser.call_count, 3)
        self.assertEqual(self.gate.request.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4])

    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_exhausted_server_errors_stop_job_and_allow_manual_restart(self, browser, sleep):
        browser.return_value = response({}, 502)
        transport = GoogleTranslateTransport("en", "zh")
        for text in ("first paragraph", "next paragraph"):
            with self.assertRaisesRegex(requests.HTTPError, "自动重试 2 次"):
                transport.translate(text)
        self.assertEqual(browser.call_count, 3)
        browser.return_value = response([[["恢复"]]])
        self.assertEqual(GoogleTranslateTransport("en", "zh").translate("hello"), "恢复")

    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_429_during_retry_stops_without_cooldown(self, browser, sleep):
        browser.side_effect = [response({}, 500), response({}, 429), response({}, 429)]
        job = GoogleTranslateTransport("en", "zh")
        for _ in range(2):
            with self.assertRaisesRegex(requests.HTTPError, "Google HTTP 429"):
                job.translate("hello")
        self.assertEqual(browser.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_nontransient_http_errors_are_not_retried(self, browser, sleep):
        for status in (400, 401, 403, 404, 501):
            browser.reset_mock()
            browser.return_value = response({}, status)
            with self.assertRaises(requests.HTTPError):
                GoogleTranslateTransport("en", "zh").translate("hello")
            self.assertEqual(browser.call_count, 1)
        sleep.assert_not_called()

    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_subprocess_retains_retry_exhaustion_in_ui(self, browser, sleep):
        from pdf2zh.kernel.precise import PreciseTranslationError
        from pdf2zh.gui_errors import describe_translation_error
        browser.return_value = response({}, 500)
        with self.assertRaises(requests.HTTPError) as caught:
            GoogleTranslateTransport("en", "zh").translate("hello")
        error = PreciseTranslationError(0, "Error translating paragraph: " + str(caught.exception) + "\n" + "progress\n" * 500)
        message = describe_translation_error(error, "Google")
        self.assertIn("HTTP 500", message)
        self.assertIn("自动重试 2 次", message)
        self.assertIn("已保存进度保留", message)


if __name__ == "__main__":
    unittest.main()

class TestGoogleTransientTimeout(unittest.TestCase):
    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_timeout_retries_same_paragraph(self, browser, sleep):
        browser.side_effect = [requests.Timeout("browser timeout"), response([[["译文"]]])]
        job = GoogleTranslateTransport("en", "zh", max_workers=4)
        self.assertEqual(job.translate("paragraph"), "译文")
        self.assertEqual(browser.call_count, 2)
        self.assertEqual(job.gate.limit, 2)

    @patch("pdf2zh.google_transport.time.sleep")
    @patch("pdf2zh.google_transport.browser_response")
    def test_repeated_timeouts_stop_job_after_bounded_retries(self, browser, sleep):
        browser.side_effect = requests.Timeout("browser timeout")
        job = GoogleTranslateTransport("en", "zh")
        for _ in range(2):
            with self.assertRaises(requests.Timeout):
                job.translate("paragraph")
        self.assertEqual(browser.call_count, 3)
