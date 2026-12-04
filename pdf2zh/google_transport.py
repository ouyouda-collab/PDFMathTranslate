"""Google JSON translation transport, using the endpoint also used by Readest."""

import logging
import os
import threading
import time

import requests
from requests.adapters import HTTPAdapter
from pdf2zh.google_rate_limit import AdaptiveGoogleGate as GoogleRequestGate, GoogleRateLimitError
from pdf2zh.google_browser import browser_response


logger = logging.getLogger(__name__)
RETRYABLE_STATUS = {500, 502, 503, 504}


class GoogleTranslateTransport:
    endpoint = "https://translate.googleapis.com/translate_a/single"
    def __init__(self, source: str, target: str, max_workers=1, state_path=None):
        self.source = (source or "auto").lower()
        self.target = target.lower()
        self._local = threading.local()
        self._job_error = None
        self.gate = GoogleRequestGate(max_workers, state_path or os.environ.get("PDF2ZH_GOOGLE_CONCURRENCY_STATE"))

    @staticmethod
    def _chunks(text: str):
        # Preserve long paragraphs instead of silently discarding everything after 5000 chars.
        while len(text) > 4500:
            cut = max(text.rfind(" ", 0, 4500), text.rfind("\n", 0, 4500))
            cut = cut + 1 if cut > 0 else 4500
            yield text[:cut]
            text = text[cut:]
        if text:
            yield text

    def _request(self, text: str) -> str:
        for attempt in range(3):
            try:
                return self._attempt(text, final_attempt=attempt == 2)
            except requests.RequestException as error:
                status = getattr(error.response, "status_code", None)
                transient = status in RETRYABLE_STATUS | {429} or isinstance(error, (requests.Timeout, requests.ConnectionError))
                if not transient or self._job_error is not None:
                    raise
                if attempt == 2:
                    self._job_error = error
                    self.gate.stop(error)
                    raise
                delay = 2 ** (attempt + 1)
                logger.warning("Google request %s; retry %s/2 in %ss", status or type(error).__name__, attempt + 1, delay)
                time.sleep(delay)

    def _attempt(self, text: str, final_attempt: bool) -> str:
        if self._job_error is not None:
            raise self._job_error
        with self.gate.request() as generation:
            # Stop queued paragraphs after a rate limit or exhausted server retries.
            if self._job_error is not None:
                raise self._job_error
            try:
                response = browser_response(text, self.source, self.target)
            except (requests.ConnectionError, requests.Timeout) as error:
                # Browser fetch may hide HTTP status (e.g. a response without
                # CORS headers). Reduce pressure without claiming it was a 429.
                self.gate.limited(generation, reason=type(error).__name__)
                raise
            if response is None:
                if not hasattr(self._local, "session"):
                    self._local.session = requests.Session()
                    self._local.session.mount(
                        "https://", HTTPAdapter(max_retries=0),
                    )
                response = self._local.session.get(
                    self.endpoint,
                    params={"client": "gtx", "dt": "t", "sl": self.source, "tl": self.target, "q": text},
                    timeout=(10, 30),
                    allow_redirects=False,
                )
            if response.status_code == 429:
                self.gate.limited(generation)
                error = GoogleRateLimitError(response)
                if final_attempt:
                    self._job_error = error
                    self.gate.stop(error)
                raise error
            if response.status_code in RETRYABLE_STATUS and final_attempt:
                self._job_error = requests.HTTPError(
                    f"Google HTTP {response.status_code}：自动重试 2 次后仍失败，本次翻译已停止。已保存进度保留，可再次点击 Translate 继续。",
                    response=response,
                )
                self.gate.stop(self._job_error)
                raise self._job_error
            response.raise_for_status()
            if 300 <= response.status_code < 400:
                raise requests.HTTPError("Google translation returned an unexpected redirect.", response=response)
            data = response.json()
            if not isinstance(data, list) or not data or not isinstance(data[0], list):
                raise ValueError("Google 返回了无效的翻译数据，请稍后重试。")
            segments = data[0]
            if not segments or any(
                not isinstance(segment, list) or not segment or not isinstance(segment[0], str)
                for segment in segments
            ):
                raise ValueError("Google 返回了无效的翻译段落，请稍后重试。")
            result = "".join(segment[0] for segment in segments)
            if not result.strip():
                raise ValueError("Google 返回了空译文，请稍后重试。")
            return result

    def translate(self, text: str) -> str:
        if not text.strip():
            return text
        return " ".join(self._request(chunk) for chunk in self._chunks(text))
