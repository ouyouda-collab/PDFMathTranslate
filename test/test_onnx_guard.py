import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pdf2zh.kernel.onnx_guard import install


class TestOnnxGuard(unittest.TestCase):
    def runtime(self, initialize):
        class Session:
            def __init__(self, *args, **kwargs):
                initialize(*args, **kwargs)
        return SimpleNamespace(InferenceSession=Session, get_available_providers=lambda: [
            'CoreMLExecutionProvider', 'CPUExecutionProvider'])

    def run_session(self, initialize, free=10**10, **kwargs):
        runtime = self.runtime(initialize)
        with patch.dict(sys.modules, onnxruntime=runtime), patch(
            'pdf2zh.kernel.onnx_guard.shutil.disk_usage', return_value=SimpleNamespace(free=free)
        ):
            install()
            guarded = runtime.InferenceSession
            install()
            self.assertIs(runtime.InferenceSession, guarded)
            runtime.InferenceSession(b'model', **kwargs)

    def test_coreml_failure_retries_cpu_without_provider_options(self):
        initialize = Mock(side_effect=[RuntimeError('Saving the CoreML model failed'), None])
        self.run_session(initialize, providers=[('CoreMLExecutionProvider', {})])
        self.assertEqual(initialize.call_count, 2)
        self.assertEqual(initialize.call_args.kwargs['providers'], ['CPUExecutionProvider'])
        self.assertIsNone(initialize.call_args.kwargs['provider_options'])

    def test_low_disk_skips_compilation(self):
        initialize = Mock()
        self.run_session(initialize, free=100)
        initialize.assert_called_once()
        self.assertEqual(initialize.call_args.kwargs['providers'], ['CPUExecutionProvider'])

    def test_healthy_coreml_is_preserved(self):
        initialize = Mock()
        self.run_session(initialize, providers=['CoreMLExecutionProvider'])
        initialize.assert_called_once()
        self.assertEqual(initialize.call_args.kwargs['providers'], ['CoreMLExecutionProvider'])

    def test_cpu_errors_propagate_without_retry(self):
        initialize = Mock(side_effect=RuntimeError('bad model'))
        with self.assertRaisesRegex(RuntimeError, 'bad model'):
            self.run_session(initialize, providers=['CPUExecutionProvider'])
        initialize.assert_called_once()

    def test_cpu_retry_failure_propagates(self):
        initialize = Mock(side_effect=[RuntimeError('CoreML failed'), ValueError('bad model')])
        with self.assertRaisesRegex(ValueError, 'bad model'):
            self.run_session(initialize)
        self.assertEqual(initialize.call_count, 2)
