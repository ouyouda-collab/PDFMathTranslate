"""Keep CoreML compilation failures from aborting precise translation."""

import logging
import os
import shutil
import sys
import tempfile

logger = logging.getLogger(__name__)
_MIN_COMPILE_SPACE = 512 * 1024 * 1024


def install():
    import onnxruntime

    original = onnxruntime.InferenceSession
    if getattr(original, "_pdf2zh_coreml_guard", False):
        return

    class GuardedSession(original):
        _pdf2zh_coreml_guard = True

        def __init__(self, path_or_bytes, sess_options=None, providers=None,
                     provider_options=None, **kwargs):
            selected = providers if providers is not None else onnxruntime.get_available_providers()
            uses_coreml = any(
                (p[0] if isinstance(p, tuple) else p) == "CoreMLExecutionProvider"
                for p in selected
            )
            if uses_coreml:
                # Each checkpoint starts a fresh process. CoreML leaves its
                # native compiled copies in the macOS temp directory, so a
                # long book would compile the same model hundreds of times.
                checkpoint_worker = sys.platform == "darwin" and os.environ.get("PDF2ZH_BOOK_WORKER") == "1"
                try:
                    low_space = shutil.disk_usage(tempfile.gettempdir()).free < _MIN_COMPILE_SPACE
                except OSError:
                    low_space = False
                if low_space or checkpoint_worker:
                    logger.info("Using CPU layout inference to avoid temporary CoreML compilation")
                    providers, provider_options = ["CPUExecutionProvider"], None
                    uses_coreml = False
            try:
                super().__init__(path_or_bytes, sess_options, providers=providers,
                                 provider_options=provider_options, **kwargs)
            except Exception:
                if not uses_coreml:
                    raise
                logger.warning("CoreML initialization failed; retrying layout model on CPU", exc_info=True)
                super().__init__(path_or_bytes, sess_options, providers=["CPUExecutionProvider"],
                                 provider_options=None, **kwargs)

    onnxruntime.InferenceSession = GuardedSession
