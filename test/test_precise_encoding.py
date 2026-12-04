import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from pdf2zh.kernel.precise import PreciseKernel, PreciseTranslationError
from pdf2zh.kernel.protocol import TranslateRequest

class TestPreciseEncoding(unittest.TestCase):
    def run_worker(self, fail=False):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / 'worker.py'
            script.write_text("import sys\nsys.stdin.read()\nsys.stderr.buffer.write(b'PDF warning: \\xae\\xff\\n')\nsys.stderr.flush()\nprint('{\"results\": []}')\nsys.exit(" + str(int(fail)) + ")\n")
            with patch.object(PreciseKernel, 'ensure_venv'), patch('pdf2zh.kernel.precise._venv_python', return_value=sys.executable), patch('pdf2zh.kernel.precise._WORKER_SCRIPT', script):
                return PreciseKernel().translate(TranslateRequest(files=['test.pdf']))

    def test_non_utf8_diagnostics_do_not_kill_successful_worker(self):
        self.assertEqual(self.run_worker(), [])

    def test_non_utf8_diagnostics_preserve_actual_worker_failure(self):
        with self.assertRaises(PreciseTranslationError) as error:
            self.run_worker(True)
        self.assertIn('PDF warning', str(error.exception))
