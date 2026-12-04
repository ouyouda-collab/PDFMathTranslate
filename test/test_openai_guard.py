import contextlib
import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import httpx
import openai
from tenacity import retry, stop_after_attempt

from pdf2zh.kernel.openai_guard import CompletionTransport, guard_translator, streamed_completion, StreamInterruptedError
from pdf2zh.kernel.precise import PreciseKernel, PreciseTranslationError
from pdf2zh.kernel.protocol import TranslateRequest
from pdf2zh.gui_errors import describe_translation_error


class TestOpenAIGuard(unittest.TestCase):
    def test_configured_concurrency_is_available_to_real_requests(self):
        rendezvous = threading.Barrier(8, timeout=3)

        class Translator:
            def __init__(self, settings):
                self.timeout = None
                self.client = Mock()

            def do_translate(self, text):
                rendezvous.wait()
                return text

            do_llm_translate = do_translate

        guard_translator(Translator, openai.APIError)
        engine = Translator(NS(translation=NS(pool_max_workers=8, qps=8)))
        with contextlib.redirect_stderr(io.StringIO()), ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(engine.do_translate, range(8))), list(range(8)))

    def engine(self, request, timeout=None):
        class Translator:
            def __init__(self):
                self.timeout = timeout
                self.client = Mock()

            @retry(stop=stop_after_attempt(100))
            def do_translate(self, text):
                return request(text)

            do_llm_translate = do_translate

        guard_translator(Translator, openai.APIError, (openai.APIConnectionError,))
        guard_translator(Translator, openai.APIError)
        return Translator()

    def test_term_quota_error_is_emitted_once_with_status(self):
        response = httpx.Response(429, request=httpx.Request('POST', 'https://example.test'))
        error = openai.RateLimitError('insufficient_quota', response=response, body={})
        request = Mock(side_effect=error)
        engine = self.engine(request)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(openai.RateLimitError):
            engine.do_llm_translate('terms')
        request.assert_called_once()
        event = json.loads(stderr.getvalue().splitlines()[-1])
        self.assertEqual(event['status_code'], 429)
        self.assertTrue(event['fatal'])
        propagated = PreciseTranslationError(1, stderr.getvalue().splitlines()[-1])
        self.assertIn('额度不足', describe_translation_error(propagated, 'OpenAI'))

    def test_default_timeout_and_single_retry_preserve_success(self):
        engine = self.engine(Mock(return_value='译文'))
        engine.client.with_options.assert_not_called()  # already using the copied client
        self.assertEqual(engine.do_translate('text'), '译文')

    def test_client_receives_bounded_defaults_and_explicit_timeout(self):
        client = Mock()
        with patch('test.test_openai_guard.Mock', return_value=client):
            self.engine(lambda text: text)
        client.with_options.assert_called_once_with(timeout=120.0, max_retries=0)
        client = Mock()
        with patch('test.test_openai_guard.Mock', return_value=client):
            self.engine(lambda text: text, timeout='120')
        client.with_options.assert_called_once_with(timeout=120.0, max_retries=0)

    def test_timeout_retries_once_and_reduces_concurrency(self):
        error = openai.APITimeoutError(request=httpx.Request('POST', 'https://example.test'))
        request = Mock(side_effect=[error, '译文'])
        engine = self.engine(request)
        with contextlib.redirect_stderr(io.StringIO()), patch('pdf2zh.kernel.openai_guard.time.sleep'):
            self.assertEqual(engine.do_translate('text'), '译文')
        self.assertEqual(request.call_count, 2)
        self.assertEqual(engine._pdf2zh_gate.limit, 1)

    def test_persistent_timeout_has_finite_attempts(self):
        error = openai.APITimeoutError(request=httpx.Request('POST', 'https://example.test'))
        request = Mock(side_effect=error)
        engine = self.engine(request)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), patch('pdf2zh.kernel.openai_guard.time.sleep'), self.assertRaises(openai.APITimeoutError):
            engine.do_llm_translate('text')
        self.assertEqual(request.call_count, 2)
        self.assertTrue(json.loads(stderr.getvalue().splitlines()[-1])['fatal'])

    def chunk(self, content=None, finish=None, usage=None):
        return NS(usage=usage, choices=[NS(index=0, delta=NS(content=content), finish_reason=finish)])

    def test_stream_reassembles_complete_text_and_usage(self):
        usage = NS(total_tokens=12)
        stream = Mock()
        stream.__iter__ = Mock(return_value=iter([
            self.chunk('中'), self.chunk('文'), self.chunk(finish='stop'), NS(choices=[], usage=usage),
        ]))
        create = Mock(return_value=stream)
        with contextlib.redirect_stderr(io.StringIO()):
            result = streamed_completion(create, model='test', messages=[], extra_headers={'X-Test': 'kept'})
        self.assertEqual(result.choices[0].message.content, '中文')
        self.assertIs(result.usage, usage)
        self.assertTrue(create.call_args.kwargs['stream'])
        self.assertEqual(create.call_args.kwargs['extra_headers'], {'X-Test': 'kept', 'Connection': 'close'})
        stream.close.assert_called_once()

    def test_interrupted_stream_never_returns_partial_translation(self):
        stream = Mock()
        stream.__iter__ = Mock(return_value=iter([self.chunk('部分')]))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(StreamInterruptedError):
            streamed_completion(Mock(return_value=stream), model='test')
        stream.close.assert_called_once()

    def test_transport_failure_during_stream_retries_whole_paragraph(self):
        broken = Mock()
        def chunks():
            yield self.chunk('不能保存的部分')
            raise httpx.RemoteProtocolError('incomplete chunked read')
        broken.__iter__ = Mock(side_effect=chunks)
        complete = Mock()
        complete.__iter__ = Mock(side_effect=lambda: iter([
            self.chunk('完整译文'), self.chunk(finish='stop'),
        ]))
        create = Mock(side_effect=[broken, complete])
        engine = self.engine(lambda text: streamed_completion(create, model='test').choices[0].message.content)
        with contextlib.redirect_stderr(io.StringIO()), patch('pdf2zh.kernel.openai_guard.time.sleep') as sleep:
            self.assertEqual(engine.do_translate('text'), '完整译文')
        self.assertEqual(create.call_count, 2)
        self.assertEqual(engine._pdf2zh_gate.limit, 1)
        broken.close.assert_called_once()
        complete.close.assert_called_once()
        sleep.assert_called_once_with(2)

    def test_persistent_stream_failure_remains_recoverable_across_worker_boundary(self):
        stream = Mock()
        stream.__iter__ = Mock(side_effect=httpx.ReadError('connection reset'))
        create = Mock(return_value=stream)
        engine = self.engine(lambda text: streamed_completion(create, model='test'))
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), patch('pdf2zh.kernel.openai_guard.time.sleep'), self.assertRaises(StreamInterruptedError):
            engine.do_translate('text')
        self.assertEqual(create.call_count, 2)
        event = json.loads(stderr.getvalue().splitlines()[-1])
        self.assertEqual(event['cause_type'], 'ReadError')
        propagated = PreciseTranslationError(1, json.dumps(event))
        self.assertEqual(propagated.error_type, 'ConnectionError')
        self.assertIn('无法连接', describe_translation_error(propagated, 'OpenAI'))

    def test_transport_diagnostics_redact_credentials_and_urls(self):
        error = openai.APIConnectionError(request=httpx.Request('POST', 'https://example.test'))
        error.__cause__ = httpx.ConnectError(
            'connection reset https://proxy.test/?key=private sk-testsecret api_key=another-secret'
        )
        engine = self.engine(Mock(side_effect=error))
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), patch('pdf2zh.kernel.openai_guard.time.sleep'), self.assertRaises(openai.APIConnectionError):
            engine.do_translate('text')
        self.assertIn('ConnectError', stderr.getvalue())
        for secret in ('proxy.test', 'private', 'sk-testsecret', 'another-secret'):
            self.assertNotIn(secret, stderr.getvalue())

    def test_stream_connection_failure_retries_plain_and_keeps_future_calls_plain(self):
        error = openai.APIConnectionError(request=httpx.Request('POST', 'https://example.test'))
        response = NS(choices=[NS(message=NS(content='完整译文'))], usage=NS(total_tokens=9))
        class Translator:
            def __init__(self):
                self.timeout = None
                self.client = Mock()

            def do_translate(self, text):
                return self.client.chat.completions.create(model='test', messages=[{'role':'user','content':text}])

            do_llm_translate = do_translate

        guard_translator(Translator, openai.APIError, (openai.APIConnectionError,))
        client = Mock()
        client.with_options.return_value = client
        create = client.chat.completions.create
        create.side_effect = [error, response, response]
        with patch('test.test_openai_guard.Mock', return_value=client):
            engine = Translator()
        with contextlib.redirect_stderr(io.StringIO()), patch('pdf2zh.kernel.openai_guard.time.sleep'):
            self.assertIs(engine.do_translate('first'), response)
            self.assertIs(engine.do_translate('second'), response)
        self.assertEqual([c.kwargs['stream'] for c in create.call_args_list], [True, False, False])
        self.assertNotIn('stream_options', create.call_args_list[1].kwargs)
        self.assertEqual(engine._pdf2zh_gate.limit, 1)

    def test_plain_mode_survives_next_worker_without_changing_request(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)/'transport.json'
            first = CompletionTransport(Mock(), state_path=state)
            first.disable_stream()
            request = Mock(return_value='response')
            next_worker = CompletionTransport(request, state_path=state)
            self.assertEqual(next_worker(model='same-model', messages=['same-text']), 'response')
            request.assert_called_once_with(model='same-model', messages=['same-text'], stream=False,
                                            extra_headers={'Connection': 'close'})

    def test_explicit_plain_setting_skips_stream_even_without_fallback(self):
        request = Mock(return_value='response')
        transport = CompletionTransport(request, stream=False)
        self.assertEqual(transport(model='test', stream_options={'include_usage': True},
                                   extra_headers={'X-Test': 'kept', 'Connection': 'keep-alive'}), 'response')
        request.assert_called_once_with(model='test', stream=False,
                                        extra_headers={'X-Test': 'kept', 'Connection': 'close'})

    def test_state_write_failure_does_not_prevent_plain_retry(self):
        transport = CompletionTransport(Mock(return_value='response'), state_path='/missing/transport.json')
        with patch.object(Path, 'write_text', side_effect=PermissionError), contextlib.redirect_stderr(io.StringIO()):
            transport.disable_stream()
        self.assertEqual(transport(model='test'), 'response')

    def test_recovery_reduces_default_reasoning_for_supported_models_and_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)/'transport.json'
            first = CompletionTransport(Mock(), model='gpt-6-luna', state_path=state)
            first.disable_stream()
            request = Mock(return_value='response')
            next_worker = CompletionTransport(request, model='gpt-6-luna', state_path=state)
            self.assertEqual(next_worker(model='gpt-6-luna', messages=['same-text']), 'response')
            request.assert_called_once_with(model='gpt-6-luna', messages=['same-text'], stream=False,
                                            reasoning_effort='none', extra_headers={'Connection': 'close'})
            self.assertEqual(json.loads(state.read_text()), {'stream':False, 'reasoning_effort':'none'})

    def test_recovery_keeps_explicit_reasoning_and_does_not_send_it_to_unsupported_models(self):
        for model, options in [('gpt-6-luna', {'reasoning_effort':'low'}), ('other-model', {})]:
            with self.subTest(model=model):
                create = Mock(return_value='response')
                transport = CompletionTransport(create, model=model)
                transport.disable_stream()
                self.assertEqual(transport(model=model, **options), 'response')
                create.assert_called_once_with(model=model, stream=False,
                                               extra_headers={'Connection': 'close'}, **options)

    def test_worker_stops_immediately_on_fatal_event(self):
        proc = Mock()
        proc.stderr = iter([json.dumps({
            'type': 'error', 'fatal': True, 'message': 'API unavailable',
            'details': 'APIConnectionError',
        })])
        with patch.object(PreciseKernel, 'ensure_venv'), \
             patch('pdf2zh.kernel.precise.subprocess.Popen', return_value=proc), \
             patch('pdf2zh.kernel.precise.WorkerGuard'), \
             patch('pdf2zh.kernel.precise.stop_worker') as stop:
            with self.assertRaises(PreciseTranslationError) as caught:
                PreciseKernel().translate(TranslateRequest(files=['test.pdf'], service='openai'))
        stop.assert_called_once_with(proc)
        proc.wait.assert_called_once()
        self.assertEqual(caught.exception.error_type, 'ConnectionError')


if __name__ == '__main__':
    unittest.main()
