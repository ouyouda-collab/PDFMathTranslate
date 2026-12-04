from pathlib import Path
import tempfile
import unittest
from pdf2zh.local_output import source_path, save_beside_source

class TestLocalOutput(unittest.TestCase):
    def test_save_both_outputs_and_preserve_existing_editions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / '原书.pdf'
            original.write_bytes(b'original')
            mono, dual = root/'output1', root/'output2'
            mono.write_bytes(b'translated');dual.write_bytes(b'bilingual')
            legacy = root/'原书-mono.pdf'
            legacy.write_bytes(b'legacy translation')
            existing = root/'原书-仅中文.pdf'
            existing.write_bytes(b'older translation')
            saved = save_beside_source(original, [('mono',mono),('dual',dual)])
            self.assertEqual(saved[0].name,'原书-仅中文-1.pdf')
            self.assertEqual(saved[1].name,'原书-双语.pdf')
            self.assertEqual(saved[0].read_bytes(),b'translated')
            self.assertEqual(existing.read_bytes(),b'older translation')
            self.assertEqual(original.read_bytes(),b'original')
            self.assertEqual(legacy.read_bytes(), b'legacy translation')
            self.assertEqual(save_beside_source(original,[('mono',mono),('dual',dual)]),saved)
            self.assertFalse(list(root.glob('.pdf2zh-*')))

    def test_destination_disk_full_retries_only_the_unpublished_copy(self):
        import errno
        import shutil
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, mono, dual = (root / n for n in ('book.pdf', 'mono.pdf', 'dual.pdf'))
            for path in (original, mono, dual):
                path.write_bytes(path.name.encode())
            copy = shutil.copyfileobj
            attempts = []
            def copy_once(incoming, stream):
                attempts.append(Path(incoming.name).name)
                if len(attempts) == 2:
                    stream.write(b'partial')
                    raise OSError(errno.ENOSPC, "no space")
                copy(incoming, stream)
            with patch('pdf2zh.local_output.shutil.copyfileobj', side_effect=copy_once), \
                 patch('pdf2zh.disk_recovery.clear_caches', return_value=100):
                saved = save_beside_source(original, zip(('mono', 'dual'), (mono, dual)), notify=lambda m: None)
            self.assertEqual(attempts, ['mono.pdf', 'dual.pdf', 'dual.pdf'])
            self.assertEqual([p.read_bytes() for p in saved], [mono.read_bytes(), dual.read_bytes()])
            self.assertEqual(original.read_bytes(), b'book.pdf')
            self.assertFalse(list(root.glob('.pdf2zh-*')))

    def test_reject_wrong_source_and_accept_matching_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'book.pdf'
            upload = Path(directory)/'upload.pdf'
            source.write_bytes(b'book');upload.write_bytes(b'other')
            with self.assertRaises(ValueError):source_path(str(source),upload)
            upload.write_bytes(b'book')
            self.assertEqual(source_path('"'+str(source)+'"',upload),source.resolve())

    def test_auto_discovery_requires_unique_matching_contents(self):
        from pdf2zh.local_output import find_original
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            upload=root/'book.pdf';upload.write_bytes(b'book')
            library=root/'library';library.mkdir()
            self.assertIsNone(find_original(upload,library))
            folder=library/'nested';folder.mkdir()
            original=folder/'book.pdf';original.write_bytes(b'wrong')
            self.assertIsNone(find_original(upload,library))
            original.write_bytes(b'book')
            self.assertEqual(find_original(upload,library),original.resolve())
            (library/'book.pdf').write_bytes(b'book')
            with self.assertRaisesRegex(ValueError,'多个'):
                find_original(upload,library)
