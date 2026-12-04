from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pymupdf import Document
from pdf2zh.translation_validation import validate_translation
from pdf2zh.kernel.precise import _check_worker_errors, PreciseTranslationError
from pdf2zh.checkpoints import translate_with_checkpoints
from pdf2zh.kernel.protocol import TranslateRequest
from test.test_checkpoints import FakeKernel


class TestTranslationValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.pdf('source', ('This is a long English paragraph about technology and science. ' * 8) + '中国')

    def pdf(self, name, text):
        path = self.root / (name + '.pdf')
        with Document() as doc:
            page = doc.new_page()
            page.insert_textbox(page.rect + (30, 30, -30, -30), text, fontname='china-s', fontsize=10)
            doc.save(path)
        return path

    def test_original_chinese_characters_do_not_count_as_translation(self):
        with self.assertRaisesRegex(RuntimeError, '未检测到有效译文'):
            validate_translation(self.source, self.source, self.source, 'en', 'zh')

    def test_real_chinese_output_passes(self):
        mono = self.pdf('mono', '这是一段关于科技与科学的中文译文。')
        validate_translation(self.source, mono, mono, 'en', 'zh')

    def test_two_overprinted_chinese_lines_fail_even_if_extractable(self):
        with Document() as doc:
            p = doc.new_page()
            p.insert_text((40, 90), '第一段译文需要完整显示', fontname='china-s', fontsize=10)
            p.insert_text((40, 93), '第二段文字印在同一位置', fontname='china-s', fontsize=10)
            path = self.root / 'overprint.pdf'
            doc.save(path)
        with self.assertRaisesRegex(RuntimeError, '正文.*重叠'):
            validate_translation(self.source, path, path, 'en', 'zh')

    def test_english_output_with_changed_spacing_is_rejected(self):
        with Document(self.source) as doc:
            text = doc[0].get_text()
        mono = self.pdf('mono', text.replace(' ', '\n'))
        with self.assertRaises(RuntimeError):
            validate_translation(self.source, mono, mono, 'en', 'zh')

    def test_image_only_and_short_titles_are_not_false_failures(self):
        for text in ('', 'WIRED 2026'):
            path = self.pdf('short', text)
            validate_translation(path, path, path, 'en', 'zh')

    def test_dual_without_chinese_is_rejected(self):
        mono = self.pdf('mono', '科技与科学的中文译文')
        with self.assertRaisesRegex(RuntimeError, '双语'):
            validate_translation(self.source, mono, self.source, 'en', 'zh')

    def test_swallowed_paragraph_error_is_failure_even_with_zero_exit(self):
        with self.assertRaises(PreciseTranslationError):
            _check_worker_errors(0, 'Error translating paragraph. Error: HTTP 429')
        _check_worker_errors(0, 'PDF warning: minor rendering issue')

    def test_bad_old_checkpoint_is_not_reused(self):
        request = TranslateRequest(files=[str(self.source)], output=str(self.root / 'output'))
        # Simulate old code saving English-only output as successful.
        with patch('pdf2zh.checkpoints.validate_translation'):
            translate_with_checkpoints(FakeKernel(), request)
        retry = FakeKernel()
        with self.assertRaisesRegex(RuntimeError, '未检测到有效译文'):
            translate_with_checkpoints(retry, request)
        self.assertEqual(len(retry.calls), 1)
        import json
        manifest = next((self.root / 'output/.checkpoints').glob('*/progress.json'))
        self.assertEqual(json.loads(manifest.read_text())['completed'], {})

class TestPhotoCredits(unittest.TestCase):
    def test_credit_exception_does_not_cover_article_body(self):
        from pymupdf import Document
        from pdf2zh.translation_validation import is_photo_credit_page
        with Document() as doc:
            p = doc.new_page()
            p.insert_text((20, 20), "AUTHOR / GETTY; " * 10, fontsize=4)
            self.assertTrue(is_photo_credit_page(p))
            p.insert_text((20, 60), "This is ordinary article prose and it must be translated.", fontsize=12)
            self.assertFalse(is_photo_credit_page(p))


class TestBulletLayout(unittest.TestCase):
    def test_translated_text_outside_the_page_is_rejected(self):
        from pdf2zh.translation_validation import validate_page_bounds
        with Document() as source, Document() as translated:
            p=source.new_page(width=200,height=200)
            p.insert_text((20,60),'Original text',fontsize=10)
            q=translated.new_page(width=200,height=200)
            q.insert_text((20,60),'正常的译文',fontname='china-s',fontsize=10)
            validate_page_bounds(p,q,394)
            q.insert_text((180,100),'这段译文超出了页面边界',fontname='china-s',fontsize=10)
            with self.assertRaisesRegex(RuntimeError,'第 395 页译文超出'):
                validate_page_bounds(p,q,394)

    def test_collapsed_list_is_rejected_and_preserved_markers_pass(self):
        from pdf2zh.translation_validation import validate_bullet_rows
        with Document() as source, Document() as correct, Document() as collapsed:
            original = source.new_page()
            translated = correct.new_page()
            broken = collapsed.new_page()
            for i, title in enumerate(('Management commentary', 'Press releases', 'Investor presentations')):
                y = 100 + i * 20
                for page in (original, translated):
                    page.insert_text((40, y), '■', fontname='china-s', fontsize=10)
                    page.insert_text((60, y), title, fontsize=10)
                broken.insert_text((40+i*120, 100), '■', fontname='china-s', fontsize=10)
            validate_bullet_rows(original, translated, 251)
            with self.assertRaisesRegex(RuntimeError, '第 252 页列表条目'):
                validate_bullet_rows(original, broken, 251)
