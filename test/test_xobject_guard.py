"""Exercise the real BabelDOC typesetter with missing and nested scopes."""
import unittest
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace

from pdf2zh.kernel.xobject_guard import install, restore_xobject_id


class XObjectGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            available = importlib.util.find_spec('babeldoc.format.pdf.document_il')
        except ModuleNotFoundError:
            available = None
        if available is None:
            raise unittest.SkipTest('requires the isolated precise venv')
        import babeldoc.const
        cls.cache = tempfile.TemporaryDirectory()
        cls.original_cache = babeldoc.const.CACHE_FOLDER
        babeldoc.const.CACHE_FOLDER = Path(cls.cache.name)

    @classmethod
    def tearDownClass(cls):
        import babeldoc.const
        from babeldoc.translator.cache import db
        db.close()
        babeldoc.const.CACHE_FOLDER = cls.original_cache
        cls.cache.cleanup()

    def test_real_typesetter_regression(self):
        import pymupdf
        from babeldoc.format.pdf.document_il import (
            PdfParagraph, PdfParagraphComposition, PdfSameStyleUnicodeCharacters,
            PdfStyle,
        )
        from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting

        typesetter = Typesetting.__new__(Typesetting)
        font = pymupdf.Font('helv')
        typesetter.font_mapper = SimpleNamespace(map=lambda *args: font)
        paragraph = PdfParagraph(pdf_paragraph_composition=[
            PdfParagraphComposition(pdf_same_style_unicode_characters=
                PdfSameStyleUnicodeCharacters(unicode='Translated text',
                    pdf_style=PdfStyle(font_id='f1', font_size=12)))])
        original = Typesetting.create_typesetting_units
        if not getattr(original, '_pdf2zh_xobject_guard', False):
            with self.assertRaisesRegex(AssertionError, 'Xobj id must'):
                typesetter.create_typesetting_units(paragraph, {'f1': object()})
        install()
        install()
        units = typesetter.create_typesetting_units(paragraph, {'f1': object()})
        self.assertEqual(''.join(u.unicode for u in units), 'Translated text')
        self.assertTrue(all(u.xobj_id == -1 for u in units))
        for scope in (0, 42):
            paragraph.xobj_id = scope
            units = typesetter.create_typesetting_units(paragraph,
                {scope: {'f1': object()}})
            self.assertTrue(all(u.xobj_id == scope for u in units))

        # The translator replaced every original glyph; only its font name
        # still ties the paragraph to the embedded form.
        paragraph.xobj_id = None
        units = typesetter.create_typesetting_units(paragraph,
            {25: {'f2': object()}, 42: {'f1': object()}})
        self.assertTrue(all(u.xobj_id == 42 for u in units))
        paragraph.xobj_id = None
        with self.assertRaises(KeyError):
            typesetter.create_typesetting_units(paragraph,
                {25: {'f1': object()}, 42: {'f1': object()}})

    def test_recover_nested_source_scope(self):
        from babeldoc.format.pdf.document_il import (
            PdfCharacter, PdfFormula, PdfParagraph, PdfParagraphComposition,
        )
        paragraph = PdfParagraph(pdf_paragraph_composition=[
            PdfParagraphComposition(pdf_formula=PdfFormula(pdf_character=[
                PdfCharacter(xobj_id=42)]))])
        restore_xobject_id(paragraph)
        self.assertEqual(paragraph.xobj_id, 42)

    def test_ambiguous_source_scopes_fail(self):
        from babeldoc.format.pdf.document_il import (
            PdfCharacter, PdfLine, PdfParagraph, PdfParagraphComposition,
        )
        paragraph = PdfParagraph(pdf_paragraph_composition=[
            PdfParagraphComposition(pdf_line=PdfLine(pdf_character=[
                PdfCharacter(xobj_id=1), PdfCharacter(xobj_id=2)]))])
        with self.assertRaisesRegex(ValueError, 'multiple resource scopes'):
            restore_xobject_id(paragraph)
