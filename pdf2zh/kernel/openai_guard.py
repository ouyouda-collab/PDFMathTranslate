"""Keep API failures visible before BabelDOC catches term/paragraph errors."""
import functools
import json
import os
import re
import sys
import time
import threading
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from types import SimpleNamespace

import httpx


class StreamInterruptedError(ConnectionError):
    pass


class RequestGate:
    def __init__(self, limit):
        self.limit = limit
        self.active = 0
        self.condition = threading.Condition()

    @contextmanager
    def request(self):
        with self.condition:
            self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1
        try:
            yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    def reduce(self):
        with self.condition:
            self.limit = 1
            self.condition.notify_all()


def streamed_completion(create, **kwargs):
    """Accumulate complete output; partial streams never reach the cache."""
    kwargs['stream'] = True
    kwargs['stream_options'] = {'include_usage': True}
    # A long book outlives many upstream/proxy keep-alive connections. Avoid
    # reusing a socket that the peer has silently closed between paragraphs.
    kwargs['extra_headers'] = {**(kwargs.get('extra_headers') or {}), 'Connection': 'close'}
    stream = create(**kwargs)
    text, usage = [], None
    request_id = uuid.uuid4().hex
    received, reported = 0, 0.0
    finished = False
    try:
        for chunk in stream:
            usage = getattr(chunk, 'usage', None) or usage
            for choice in chunk.choices:
                if choice.index != 0:
                    continue
                content = choice.delta.content
                if content:
                    text.append(content)
                    received += len(content)
                    now = time.monotonic()
                    if now - reported >= 1:
                        print(json.dumps({'type': 'request_progress', 'request_id': request_id,
                                          'received': received}), file=sys.stderr, flush=True)
                        reported = now
                if choice.finish_reason is not None:
                    finished = True
        if not finished:
            raise StreamInterruptedError('OpenAI 响应流中断，未收到完成标记；本次部分译文未保存。')
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=''.join(text)))], usage=usage)
    except httpx.TransportError as error:
        # The SDK wraps failures while opening a request, but transport errors
        # raised while iterating its response stream can escape unwrapped.
        # Discard partial output and retry the complete paragraph in both cases.
        raise StreamInterruptedError(
            f'OpenAI 响应流连接中断（{type(error).__name__}），本次部分译文未保存。'
        ) from error
    finally:
        stream.close()


class CompletionTransport:
    """Remember a lower-latency fallback when the endpoint disconnects."""

    def __init__(self, create, stream=True, state_path=None, model=None):
        self.create = create
        self.stream = stream
        self.state_path = Path(state_path) if state_path else None
        self.model = model
        self.reasoning_effort = None

    def __call__(self, **kwargs):
        self._load_state()
        # These models support `none` and otherwise default to medium reasoning.
        # Keep explicit caller settings; lower latency only after a connection
        # failure, without substituting a different model.
        if self.reasoning_effort and self.model in ('gpt-6-luna', 'gpt-6-sol'):
            kwargs.setdefault('reasoning_effort', self.reasoning_effort)
        if self.stream:
            return streamed_completion(self.create, **kwargs)
        kwargs['stream'] = False
        kwargs.pop('stream_options', None)
        kwargs['extra_headers'] = {**(kwargs.get('extra_headers') or {}), 'Connection': 'close'}
        return self.create(**kwargs)

    def _load_state(self):
        if self.state_path:
            try:
                state = json.loads(self.state_path.read_text())
                if state.get('stream') is False:
                    self.stream = False
                if state.get('reasoning_effort') == 'none':
                    self.reasoning_effort = 'none'
            except (OSError, ValueError, AttributeError):
                pass

    def disable_stream(self):
        changed = self.stream
        self.stream = False
        if self.model in ('gpt-6-luna', 'gpt-6-sol'):
            self.reasoning_effort = 'none'
        if self.state_path:
            temporary = self.state_path.with_name(f'.{self.state_path.name}.{uuid.uuid4().hex}.tmp')
            try:
                state = {'stream': False}
                if self.reasoning_effort:
                    state['reasoning_effort'] = self.reasoning_effort
                temporary.write_text(json.dumps(state))
                temporary.replace(self.state_path)
            except OSError:
                # Failure to persist a preference must not discard a translation.
                print('OpenAI 非流式模式已启用，但无法保存传输设置。', file=sys.stderr, flush=True)
            finally:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
        return changed


def guard_translator(translator_class, api_error, transient_errors=()):
    if translator_class.__dict__.get("_pdf2zh_guarded", False):
        return
    original_init = translator_class.__init__

    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Two 120s attempts fit inside the worker's 300s stall budget. Streaming
        # resets the read timer as output arrives, unlike waiting for full text.
        self.client = self.client.with_options(
            timeout=float(self.timeout) if self.timeout else 120.0,
            max_retries=0,
        )
        settings = args[0] if args else kwargs.get('settings')
        translation = getattr(settings, 'translation', None)
        workers = getattr(translation, 'pool_max_workers', None) or getattr(translation, 'qps', 1)
        self._pdf2zh_gate = RequestGate(max(1, int(workers)))
        create = self.client.chat.completions.create
        stream = os.environ.get('PDF2ZH_OPENAI_STREAM', os.environ.get('OPENAI_STREAM', 'true'))
        self._pdf2zh_completion = CompletionTransport(
            create, stream=stream.lower() != 'false',
            state_path=os.environ.get('PDF2ZH_OPENAI_TRANSPORT_STATE'),
            model=getattr(self, 'model', None),
        )
        self.client.chat.completions.create = self._pdf2zh_completion

    translator_class.__init__ = initialize

    def guard_method(method):
        # The upstream decorators retry RateLimitError up to 100 times. Let
        # this wrapper own one transport retry, for both terms and body text.
        request = getattr(method, "__wrapped__", method)

        @functools.wraps(method)
        def translate(self, *args, **kwargs):
            started = time.monotonic()
            chars = len(str(args[0])) if args else 0
            print(f"OpenAI request started: {method.__name__}, chars={chars}", file=sys.stderr, flush=True)
            try:
                for attempt in range(2):
                    try:
                        with self._pdf2zh_gate.request():
                            result = request(self, *args, **kwargs)
                        break
                    except (api_error, StreamInterruptedError) as error:
                        # Restart the whole stream once on a transport failure.
                        # SDK retries are disabled so budgets cannot multiply.
                        if attempt or not isinstance(error, transient_errors + (StreamInterruptedError,)):
                            raise
                        self._pdf2zh_gate.reduce()
                        changed = self._pdf2zh_completion.disable_stream()
                        if self._pdf2zh_completion.reasoning_effort == 'none':
                            message = 'OpenAI 连接失败，原模型改用低延迟非流式响应，并发降至 1，自动重试 1/1。'
                            print(json.dumps({'type': 'progress_update', 'stage': message}), file=sys.stderr, flush=True)
                        elif changed:
                            message = 'OpenAI 流式连接失败，改用非流式响应，并发降至 1，自动重试 1/1。'
                            print(json.dumps({'type': 'progress_update', 'stage': message}), file=sys.stderr, flush=True)
                        else:
                            message = 'OpenAI 非流式请求连接失败或超时，并发降至 1，自动重试 1/1。'
                        print(message, file=sys.stderr, flush=True)
                        time.sleep(2)
                print(f"OpenAI request completed: {method.__name__}, chars={chars}, seconds={time.monotonic() - started:.1f}", file=sys.stderr, flush=True)
                # Non-streaming requests have no token events. Completed work
                # must still reset the watchdog while queued paragraphs drain.
                print(json.dumps({'type': 'request_progress',
                                  'request_id': uuid.uuid4().hex, 'received': 1}),
                      file=sys.stderr, flush=True)
                return result
            except (api_error, StreamInterruptedError) as error:
                print(f"OpenAI request failed: {method.__name__}, chars={chars}, seconds={time.monotonic() - started:.1f}, error={type(error).__name__}", file=sys.stderr, flush=True)
                if error.__cause__ is not None:
                    cause = error.__cause__
                    detail = str(cause)
                    key = getattr(self.client, 'api_key', None)
                    if isinstance(key, str) and key:
                        detail = detail.replace(key, '[redacted]')
                    detail = re.sub(r'https?://\S+|sk-[A-Za-z0-9_-]+', '[redacted]', detail)
                    detail = re.sub(r'(?i)(authorization|api[_-]?key|token|password)\s*[:=]\s*[^\n,;]+', r'\1=[redacted]', detail)
                    print(f'OpenAI transport cause: {type(cause).__name__}: {detail[:300]}', file=sys.stderr, flush=True)
                print(json.dumps({
                    "type": "error", "fatal": True,
                    "message": str(error),
                    "details": (f"ConnectionError ({type(error).__name__})"
                                if isinstance(error, StreamInterruptedError)
                                else type(error).__name__),
                    "status_code": getattr(error, "status_code", None),
                    "attempts": attempt + 1,
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                    # Class names give useful transport diagnostics without
                    # logging request headers, credentials, or proxy URLs.
                    "cause_type": type(error.__cause__).__name__ if error.__cause__ else None,
                }), file=sys.stderr, flush=True)
                raise

        return translate

    for name in ("do_translate", "do_llm_translate"):
        setattr(translator_class, name, guard_method(getattr(translator_class, name)))
    translator_class._pdf2zh_guarded = True


def install():
    import openai
    from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator

    guard_translator(OpenAITranslator, openai.APIError, (openai.APIConnectionError,))
