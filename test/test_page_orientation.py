import unittest
from pymupdf import Document
from pdf2zh.kernel.page_orientation import normalize_sideways_pages


class TestPageOrientation(unittest.TestCase):
    def make_page(self, rotation):
        doc = Document()
        page = doc.new_page(width=600, height=800)
        for index in range(10):
            point = (100 + index * 20, 650) if rotation == 90 else (100, 100 + index * 20)
            page.insert_text(point, 'This is an English paragraph with sideways text.', rotate=rotation)
        return doc

    def test_sideways_prose_is_baked_to_horizontal_coordinates(self):
        with self.make_page(90) as doc:
            before = doc[0].get_text()
            self.assertEqual(normalize_sideways_pages(doc), [0])
            self.assertEqual(doc[0].rotation, 0)
            self.assertEqual(doc[0].rect.width, 800)
            self.assertEqual(doc[0].get_text(), before)
            for block in doc[0].get_text('dict')['blocks']:
                for line in block.get('lines', []):
                    self.assertEqual(line['dir'], (1.0, 0.0))
            self.assertEqual(normalize_sideways_pages(doc), [])

    def test_normal_prose_and_rotated_sidebar_are_unchanged(self):
        with self.make_page(0) as doc:
            doc[0].insert_text((570, 600), 'SIDE NOTE', rotate=90)
            self.assertEqual(normalize_sideways_pages(doc), [])
            self.assertEqual(doc[0].rect.width, 600)

    def test_blank_page_is_unchanged(self):
        with Document() as doc:
            doc.new_page()
            self.assertEqual(normalize_sideways_pages(doc), [])

class TestEditorialFonts(unittest.TestCase):
    def test_wired_editorial_font_is_not_math_or_code(self):
        import base64
        from pdf2zh.kernel.prose_fonts import is_editorial_font
        self.assertTrue(is_editorial_font('ABCDEF+WiredMono-Bold'))
        encoded = base64.b64encode(b'ABCDEF+WiredMono-Regular').decode()
        self.assertTrue(is_editorial_font('BASE64:' + encoded))
        self.assertFalse(is_editorial_font('ABCDEF+DejaVuSansMono'))
        self.assertFalse(is_editorial_font('ABCDEF+CambriaMath'))

class TestObliquePages(unittest.TestCase):
    def test_same_ocr_tilt_with_different_word_widths(self):
        from pymupdf import Matrix, Point
        with Document() as doc:
            page = doc.new_page()
            text = "The slightly tilted scan contains readable English prose."
            for i, width in enumerate([0.907, 1.1333] * 3):
                point = Point(50, 100 + i * 24)
                page.insert_text(point, text, morph=(point, Matrix(width, -.01 * width, .01, 1, 0, 0)))
            self.assertEqual(normalize_sideways_pages(doc), [0])
            self.assertEqual(doc[0].get_text().count(text), 6)
            self.assertEqual(normalize_sideways_pages(doc), [])

    def test_oblique_article_is_horizontal_without_losing_prose(self):
        import math
        from pymupdf import Matrix, Point
        with Document() as doc:
            page = doc.new_page(width=600, height=800)
            text = "This article has a tilted title and a complete English introduction."
            for i in range(4):
                point = Point(80, 130+i*30)
                page.insert_text(point, text, morph=(point, Matrix(4)))
            self.assertEqual(normalize_sideways_pages(doc), [0])
            self.assertEqual(len(doc), 1)
            self.assertEqual(doc[0].get_text().count(text), 4)
            for b in doc[0].get_text("dict")["blocks"]:
                for line in b.get("lines", []):
                    self.assertLess(abs(line["dir"][1]), .001)
            self.assertEqual(normalize_sideways_pages(doc), [])
