import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pdf2zh.kernel.ocr_skew import install
from pdf2zh.translation_validation import _missing_skewed_ocr


class TestOCRSkew(unittest.TestCase):
    def test_parser_accepts_both_baselines_and_preserves_geometry(self):
        class Parser:
            def on_lt_char(self, char):
                return char.matrix, char.bbox

        module = SimpleNamespace(ILCreater=Parser)
        with patch.dict(sys.modules, {'babeldoc.format.pdf.document_il.frontend.il_creater': module}):
            install()
            install()
        for font, angle, expected in [('ABCDEF+GlyphLessFont', .86, 0),
                                      ('GlyphLessFont', -.52, 0),
                                      ('GlyphLessFont', 35, 35),
                                      ('Times-Roman', .86, .86)]:
            slope = math.tan(math.radians(angle))
            matrix = (1, slope, -slope, 1, 30, 45)
            char = SimpleNamespace(fontname=font, matrix=matrix, bbox=(30, 45, 38, 55))
            parsed, box = Parser().on_lt_char(char)
            self.assertAlmostEqual(math.degrees(math.atan2(parsed[1], parsed[0])), expected)
            self.assertEqual(box, char.bbox)
            self.assertIs(char.matrix, matrix)

    def test_translated_running_title_does_not_cover_missing_scan_prose(self):
        lines = [{'dir': (1, math.tan(math.radians(angle))),
                  'spans': [{'font': 'GlyphLessFont', 'text': 'The car was parked across the street.'}]}
                 for angle in [.86, .92] * 10]
        source = Mock()
        source.get_text.return_value = {'blocks': [{'lines': lines}]}
        self.assertTrue(_missing_skewed_ocr(source, '吉姆的梦想'))
        self.assertFalse(_missing_skewed_ocr(source, '汽车停在街对面。' * 20))
