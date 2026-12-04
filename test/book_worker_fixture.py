"""Offline PDF engine for exercising the real local book subprocess and checkpoints."""
import os
from pathlib import Path
import sys
import time
import subprocess
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2zh import book_worker
from pdf2zh.kernel import KernelRegistry
from test.test_checkpoints import FakeKernel


class OfflineKernel(FakeKernel):
    def ensure_venv(self):
        pass

    def translate(self, request, callback=None, cancellation_event=None):
        from pymupdf import Document
        with Document(request.files[0]) as pdf:
            label = pdf[0].get_text().split()[0]
        controls = Path(os.environ["PDF2ZH_TEST_CONTROL"])
        (controls / (label + ".started")).write_text(str(os.getpid()))
        with (controls / (label + ".batches")).open("a") as log:
            log.write(str(Path(request.output).name) + "\n")
        # A descendant holding the process pipe would prevent the next book
        # starting if cancel only killed the top-level interpreter.
        holds = [controls / (label + ".hold"), controls / f"{label}.{Path(request.output).name}.hold"]
        if any(path.exists() for path in holds):
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(50)"])
            (controls / (label + ".child")).write_text(str(child.pid))
            try:
                while any(path.exists() for path in holds):
                    time.sleep(.04)
            finally:
                child.terminate()
                child.wait()
        return super().translate(request, callback, cancellation_event)


if __name__ == "__main__":
    with patch.object(KernelRegistry, "get", side_effect=lambda name: OfflineKernel(name)):
        book_worker.main()
