import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from pdf2zh.directory_queue import discover_pdfs, run_queue


class TestDirectoryQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.books = self.root / 'books'
        self.books.mkdir()
        for name in ('book10.pdf', 'book2.pdf', 'book1.pdf'):
            (self.books / name).write_bytes(name.encode())
        self.calls = []
        self.cancel = threading.Event()

    def translate(self, path, index, total):
        self.calls.append(path.name)
        result = [path.with_name(path.stem + '-' + suffix + '.pdf') for suffix in ('仅中文', '双语')]
        for output in result:
            output.write_bytes(b'translated ' + path.read_bytes())
        return result

    def run_queue(self, **kwargs):
        return run_queue(str(self.books), {'service': 'mock'}, kwargs.pop('translate_one', self.translate),
                         self.cancel, lambda *args: None, str,
                         lambda error: isinstance(error, ConnectionError),
                         storage=self.root/'state', **kwargs)

    def test_sorted_inputs_exclude_translations_and_subfolders(self):
        for name in ('book-mono.pdf', 'book-dual-2.pdf', 'book-仅中文.pdf',
                     'book-双语-修复版.pdf', 'book.zh.mono.pdf', '.hidden.pdf'):
            (self.books/name).write_bytes(b'old')
        (self.books/'nested').mkdir()
        (self.books/'nested'/'nested.pdf').write_bytes(b'nested')
        (self.books/'linked.pdf').symlink_to(self.books/'book1.pdf')
        _, files = discover_pdfs(str(self.books))
        self.assertEqual([p.name for p in files], ['book1.pdf', 'book2.pdf', 'book10.pdf'])

    def test_sequential_success_and_restart_skips_completed(self):
        report = self.run_queue()
        self.assertEqual(self.calls, ['book1.pdf', 'book2.pdf', 'book10.pdf'])
        self.assertEqual(report['state'], 'finished')
        self.calls.clear()
        report = self.run_queue()
        self.assertEqual(self.calls, [])
        self.assertTrue(all(r['reused'] for r in report['books'].values()))

    def test_bad_document_does_not_block_remaining_books(self):
        def translate(path, *args):
            if path.name == 'book2.pdf':
                raise ValueError('broken PDF')
            return self.translate(path, *args)
        report = self.run_queue(translate_one=translate)
        self.assertEqual(report['books']['book2.pdf']['status'], 'failed')
        self.assertEqual(self.calls, ['book1.pdf', 'book10.pdf'])

    def test_service_failure_pauses_queue(self):
        def translate(path, *args):
            self.calls.append(path.name)
            raise ConnectionError('offline')
        report = self.run_queue(translate_one=translate)
        self.assertEqual(report['state'], 'paused')
        self.assertEqual(self.calls, ['book1.pdf'])

    def test_cancel_between_books_keeps_completed(self):
        def translate(path, *args):
            outputs = self.translate(path, *args)
            self.cancel.set()
            return outputs
        report = self.run_queue(translate_one=translate)
        self.assertEqual(report['state'], 'cancelled')
        self.assertEqual(self.calls, ['book1.pdf'])
        self.cancel.clear()
        self.calls.clear()
        self.run_queue()
        self.assertEqual(self.calls, ['book2.pdf', 'book10.pdf'])

    def test_cancel_in_book_preserves_previous_success(self):
        def translate(path, *args):
            if path.name == 'book2.pdf':
                raise asyncio.CancelledError()
            return self.translate(path, *args)
        report = self.run_queue(translate_one=translate)
        self.assertEqual(report['state'], 'cancelled')
        self.assertEqual(report['books']['book1.pdf']['status'], 'done')

    def test_changed_source_or_output_invalidates_completion(self):
        self.run_queue()
        self.calls.clear()
        (self.books/'book1.pdf').write_bytes(b'new source')
        (self.books/'book2-双语.pdf').unlink()
        self.run_queue()
        self.assertEqual(self.calls, ['book1.pdf', 'book2.pdf'])

    def test_ignore_cache_reprocesses_and_no_secret_in_report(self):
        self.run_queue()
        self.calls.clear()
        self.run_queue(ignore_cache=True)
        self.assertEqual(len(self.calls), 3)
        secret = 'private-api-key'
        run_queue(str(self.books), {'token': secret}, self.translate, self.cancel,
                  lambda *args: None, str, lambda error: False, storage=self.root/'state')
        self.assertFalse(any(secret in p.read_text() for p in (self.root/'state').glob('*.json')))
