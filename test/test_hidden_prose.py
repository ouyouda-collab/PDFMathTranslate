import unittest
from pymupdf import Document, Pixmap, Rect, csRGB
from pdf2zh.kernel.hidden_prose import normalize_hidden_prose


class TestHiddenProse(unittest.TestCase):
    def test_stroked_copy_requires_matching_filled_glyphs(self):
        with Document() as doc:
            page = doc.new_page()
            for mode in (1, 0):
                page.insert_text((50, 100), 'A repeated answer', render_mode=mode)
            page.insert_text((50, 120), 'A separate answer')
            outlined = doc.new_page()
            outlined.insert_text((50, 100), 'Outline only', render_mode=1)
            self.assertEqual(normalize_hidden_prose(doc), [0])
            self.assertEqual(doc[0].get_text().splitlines(), ['A repeated answer', 'A separate answer'])
            self.assertEqual(doc[1].get_text().strip(), 'Outline only')
            self.assertEqual(normalize_hidden_prose(doc), [])

    def test_duplicate_ocr_equation_on_full_page_scan_is_unchanged(self):
        with Document() as doc:
            page = doc.new_page(width=600, height=800)
            image = Pixmap(csRGB, Rect(0, 0, 60, 80))
            image.clear_with(255)
            page.insert_image(page.rect, pixmap=image)
            for row in range(6):
                point = (40, 100 + row * 30)
                page.insert_text(point, 'A scanned page with its original invisible OCR layer.', render_mode=3)
            for _ in range(2):
                page.insert_text((160, 600), '= (1 + p)', render_mode=3)
            before = doc.tobytes(no_new_id=True)
            self.assertEqual(normalize_hidden_prose(doc), [])
            self.assertEqual(doc.tobytes(no_new_id=True), before)

    def test_duplicate_hidden_overlay_is_rebuilt_once(self):
        with Document() as doc:
            p=doc.new_page(width=600,height=800)
            texts=["An article title with important information.",
                   "This is a paragraph that must appear only once.",
                   "Another line contains the rest of the introduction."]
            for i,text in enumerate(texts):
                point=(50,100+i*60)
                p.insert_text(point,text,fontsize=12,render_mode=3)
                p.insert_text(point,text,fontsize=12)
            self.assertEqual(normalize_hidden_prose(doc),[0])
            for text in texts:
                self.assertEqual(doc[0].get_text().count(text),1)
            self.assertEqual(normalize_hidden_prose(doc),[])

    def test_normal_visible_article_is_unchanged(self):
        with Document() as doc:
            p=doc.new_page()
            p.insert_text((50,100),"Normal article text must remain untouched.")
            before=doc.tobytes(no_new_id=True)
            self.assertEqual(normalize_hidden_prose(doc),[])
            self.assertEqual(doc.tobytes(no_new_id=True),before)

    def test_single_hidden_ocr_layer_is_not_automatically_rebuilt(self):
        with Document() as doc:
            p=doc.new_page()
            for i in range(4):
                p.insert_text((50,100+i*30),"A single hidden OCR layer is not a duplicate.",render_mode=3)
            self.assertEqual(normalize_hidden_prose(doc),[])
