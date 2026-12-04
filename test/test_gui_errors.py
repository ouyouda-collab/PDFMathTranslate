import unittest
from unittest.mock import Mock, patch

import requests

from pdf2zh.gui_errors import describe_translation_error, parse_page_range


class TestErrorDescriptions(unittest.TestCase):
    def test_coreml_save_failure_explains_local_model_problem(self):
        message = describe_translation_error(RuntimeError(
            'Translation subprocess initialization error: Saving the CoreML model failed'
        ), 'OpenAI')
        self.assertIn('本地 CoreML', message)
        self.assertIn('磁盘空间', message)
        self.assertNotIn('请检查输入和配置', message)

    def test_scanned_pdf_is_not_a_google_service_failure(self):
        message = describe_translation_error(RuntimeError("Scanned PDF detected."), "Google")
        self.assertIn("图片页", message)
        self.assertNotIn("限流", message)

    def http_error(self, status):
        response = requests.Response()
        response.status_code = status
        return requests.HTTPError("provider error", response=response)

    def test_google_rate_limit_explains_remedy(self):
        message = describe_translation_error(self.http_error(429), "Google")
        self.assertIn("429", message)
        self.assertIn("可随时点击 Translate 手动重试", message)

    def test_wrapped_rate_limit_keeps_cause(self):
        error = RuntimeError("translation failed")
        error.__cause__ = self.http_error(429)
        self.assertIn("429", describe_translation_error(error, "OpenAI"))

    def test_precise_subprocess_provider_error_is_not_missing_installation(self):
        import json
        from pdf2zh.kernel.precise import PreciseTranslationError

        event = json.dumps({"type": "error", "message": "subprocess initialization error: RetryError",
                            "details": "requests.exceptions.HTTPError: 429 Client Error: Too Many Requests"})
        error = PreciseTranslationError(1, event + "\n" + "traceback line\n" * 50)
        self.assertEqual(error.status_code, 429)
        message = describe_translation_error(error, "Google")
        self.assertIn("429", message)
        self.assertIn("可随时点击 Translate 手动重试", message)
        self.assertNotIn("安装", message)

    def test_precise_timeout_and_unknown_failure_are_not_missing_installation(self):
        from pdf2zh.kernel.precise import PreciseTranslationError

        timeout = describe_translation_error(PreciseTranslationError(1, "requests.exceptions.ReadTimeout: timeout"), "Google")
        self.assertIn("超时", timeout)
        unknown = describe_translation_error(PreciseTranslationError(1, "ValueError: unexpected PDF layout"), "Google")
        self.assertIn("unexpected PDF layout", unknown)
        self.assertNotIn("完成 precise 内核安装", unknown)

    def test_auth_model_and_server_errors(self):
        for status, text in [(401, "密钥"), (403, "权限"), (404, "MODEL"), (503, "暂时异常")]:
            with self.subTest(status=status):
                self.assertIn(text, describe_translation_error(self.http_error(status), "OpenAI"))

    def test_wrapped_invalid_model_has_actionable_message(self):
        from pdf2zh.kernel.precise import PreciseTranslationError
        error = PreciseTranslationError(1, "Translation subprocess initialization error: Error code: 400 - invalid model ID")
        message = describe_translation_error(error, "OpenAI")
        self.assertIn("模型 ID 无效", message)
        self.assertIn("修改 MODEL", message)
        self.assertNotIn("Traceback", message)

    def test_quota_is_not_described_as_request_frequency(self):
        error = self.http_error(429)
        error.args = ("insufficient_quota",)
        self.assertIn("额度不足", describe_translation_error(error, "OpenAI"))

    def test_network_ocr_and_missing_kernel_errors(self):
        cases = [
            (requests.Timeout(), "超时"),
            (requests.ConnectionError(), "无法连接"),
            (RuntimeError("OCR failed: tessdata missing"), "OCR"),
            (RuntimeError("submodule not found"), "fast"),
            (RuntimeError("Babeldoc translation error: cannot fwrite: No space left on device"), "磁盘空间不足"),
        ]
        for error, text in cases:
            with self.subTest(error=error):
                self.assertIn(text, describe_translation_error(error, "Google"))

    def test_error_does_not_echo_credentials_or_url(self):
        error = ValueError("bad sk-testsecret https://example.com/?key=secret api_key=another-secret custom-key")
        message = describe_translation_error(error, "OpenAI", secrets=["custom-key"])
        for secret in ["sk-testsecret", "example.com", "another-secret", "custom-key"]:
            self.assertNotIn(secret, message)


class TestPageRanges(unittest.TestCase):
    def test_valid_ranges_and_duplicates(self):
        self.assertEqual(parse_page_range("12-17", 112), list(range(11, 17)))
        self.assertEqual(parse_page_range("1，3,3,6-7", 10), [0, 2, 5, 6])

    def test_bad_and_out_of_bounds_ranges(self):
        for value in ["", "abc", "1,", "0", "3-1", "113", "1-999999999999"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_page_range(value, 112)


class TestFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pdf2zh import gui
        cls.gui = gui

    def run_feedback(self, error=None):
        state = {"session_id": "test-session"}
        self.gui.cancellation_event_map["test-session"] = Mock()

        @self.gui.with_translation_feedback
        def translate(service, state):
            if error:
                raise error
            return ("mono", "preview", "dual", True, True, True)

        with patch.object(self.gui.logger, "exception"):
            updates = list(translate("Google", state))
        self.assertIsNone(state["session_id"])
        self.assertNotIn("test-session", self.gui.cancellation_event_map)
        self.assertTrue(all(len(update) == 7 for update in updates))
        return updates

    def test_error_remains_visible_on_page(self):
        response = requests.Response()
        response.status_code = 429
        updates = self.run_feedback(requests.HTTPError(response=response))
        self.assertIn("429", updates[-1][-1]["value"])
        self.assertTrue(updates[-1][-1]["visible"])
        self.assertFalse(updates[-1][0]["visible"])

    def test_progress_is_visible_before_translation_finishes(self):
        import threading
        from contextvars import ContextVar
        context = ContextVar("feedback_test", default="missing")
        context.set("request-context")
        release = threading.Event()

        @self.gui.with_translation_feedback
        def translate(service, state):
            self.assertEqual(context.get(), "request-context")
            state["live_progress"] = "正在处理第 291-295 页"
            state["resume_info"] = "已自动保存 290/452 页。"
            if not release.wait(5):
                raise RuntimeError("test worker was not released")
            return ("mono", "preview", "dual", True, True, True)

        updates = translate("OpenAI", {})
        next(updates)
        try:
            live = next(updates)
            self.assertIn("291-295", live[-1]["value"])
            self.assertIn("290/452", live[-1]["value"])
            self.assertTrue(all(value == self.gui.gr.skip() for value in live[:6]))
        finally:
            release.set()
        self.assertIn("处理完成", list(updates)[-1][-1]["value"])

    def test_success_and_cancelled_status(self):
        import asyncio
        self.assertIn("处理完成", self.run_feedback()[-1][-1]["value"])
        self.assertIn("取消", self.run_feedback(asyncio.CancelledError())[-1][-1]["value"])

    def test_gradio_input_error_is_readable(self):
        updates = self.run_feedback(self.gui.gr.Error("请先上传文件"))
        self.assertIn("请先上传文件", updates[-1][-1]["value"])

    def test_success_keeps_untranslated_page_notice(self):
        @self.gui.with_translation_feedback
        def translate(service, state):
            state["resume_info"] = "第 96 页已保留原页，未翻译图片文字。"
            return ("mono", "preview", "dual", True, True, True)
        updates = list(translate("Google", {}))
        self.assertIn("未翻译图片文字", updates[-1][-1]["value"])

    def test_failed_translation_shows_saved_progress(self):
        @self.gui.with_translation_feedback
        def translate(service, state):
            state["resume_info"] = "已自动保存 5/92 页。再次点击 Translate 即可续译。"
            raise TimeoutError("network timeout")

        with patch.object(self.gui.logger, "exception"):
            updates = list(translate("Google", {}))
        self.assertIn("超时", updates[-1][-1]["value"])
        self.assertIn("5/92", updates[-1][-1]["value"])
        self.assertIn("即可续译", updates[-1][-1]["value"])


if __name__ == "__main__":
    unittest.main()
