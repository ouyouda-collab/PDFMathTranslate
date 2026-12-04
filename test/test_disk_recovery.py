import asyncio
import errno
import os
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pdf2zh.disk_recovery import clear_caches, retry_disk_write


class DiskRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pip = self.root / "pip"

    def file(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")
        return path

    def test_only_rebuildable_cache_files_are_removed(self):
        folder = self.pip / "wheels" / "aa/bb/cc" / ("a" * 50)
        expired = self.file(folder / "old.whl")
        protected = [self.file(folder / "new.whl"), self.file(self.root / "inputs/original.pdf"),
                     self.file(self.root / "books/译本-双语.pdf"),
                     self.file(self.root / ".checkpoints/pages-1-5/mono.pdf"),
                     self.file(self.root / ".checkpoints/progress.json")]
        link = folder / "linked.whl"
        link.symlink_to(protected[1])
        body = self.pip / "http-v2" / "a/a/a/a/a" / ("a"*56 + ".body")
        body.parent.mkdir(parents=True)
        with zipfile.ZipFile(body, 'w') as archive:
            archive.writestr("pkg.dist-info/WHEEL", "Wheel-Version: 1.0")
        other = self.file(body.with_name("a"*55 + "b.body"))
        protected.append(other)
        for path in (expired, body, other):
            os.utime(path, (1, 1))
        model = self.root / "onnxruntime-12345678-1234-1234-1234-123456789abc-1234-abcdef.model.mlmodelc"
        compiled = self.file(model / "model.espresso.weights")
        protected.append(self.file(model / "user-document.pdf"))
        with patch("pdf2zh.disk_recovery.tempfile.gettempdir", return_value=str(self.root)), \
             patch("pdf2zh.disk_recovery.user_cache_dir", return_value=str(self.pip)), \
             patch("pdf2zh.disk_recovery.os.kill", side_effect=ProcessLookupError):
            self.assertGreater(clear_caches({self.root}), 0)
        self.assertFalse(expired.exists())
        self.assertFalse(body.exists())
        if os.name == "posix":
            self.assertFalse(compiled.exists())
        self.assertTrue(link.is_symlink())
        self.assertTrue(all(p.read_bytes() == b"keep" for p in protected))

    def test_live_model_and_other_volume_are_skipped(self):
        model = self.root / f"onnxruntime-12345678-1234-1234-1234-123456789abc-{os.getpid()}-abab.model.mlmodelc"
        binary = self.file(model / "model.espresso.weights")
        with patch("pdf2zh.disk_recovery.tempfile.gettempdir", return_value=str(self.root)), \
             patch("pdf2zh.disk_recovery.user_cache_dir", return_value=str(self.pip)):
            self.assertEqual(clear_caches({self.root}), 0)
            with patch("pdf2zh.disk_recovery.os.kill", side_effect=ProcessLookupError):
                other = Mock()
                other.stat.return_value.st_dev = -1
                self.assertEqual(clear_caches({other}), 0)
        self.assertTrue(binary.exists())

    def test_waits_until_external_space_returns_and_can_cancel(self):
        event = threading.Event()
        full = OSError(errno.ENOSPC, "full", str(self.root))
        op = Mock(side_effect=[full, "complete"])
        with patch("pdf2zh.disk_recovery.clear_caches", return_value=0), \
             patch("pdf2zh.disk_recovery.time.monotonic", side_effect=[0, 1, 31, 32]), \
             patch("pdf2zh.disk_recovery.time.sleep"), \
             patch("pdf2zh.disk_recovery.shutil.disk_usage", side_effect=[
                 SimpleNamespace(free=0), SimpleNamespace(free=2**30)]):
            self.assertEqual(retry_disk_write(op, self.root, Mock(), event), "complete")
        with patch("pdf2zh.disk_recovery.clear_caches", return_value=0), \
             patch("pdf2zh.disk_recovery.time.sleep", side_effect=lambda _: event.set()):
            with self.assertRaises(asyncio.CancelledError):
                retry_disk_write(Mock(side_effect=full), self.root, Mock(), event)

    def test_permission_error_does_not_trigger_cleanup(self):
        with patch("pdf2zh.disk_recovery.clear_caches") as clean, self.assertRaises(PermissionError):
            retry_disk_write(Mock(side_effect=PermissionError(errno.EACCES, "disk full.pdf")),
                             self.root, Mock())
        clean.assert_not_called()
