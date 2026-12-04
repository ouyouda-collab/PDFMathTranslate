import unittest
from types import SimpleNamespace as NS

from pymupdf import Document, Matrix, Pixmap, Rect, csRGB

from pdf2zh.kernel.ocr_background import protect_vector_art
from pdf2zh.kernel.structured_lists import _layout_origin


class OCRBackgroundTests(unittest.TestCase):
    def make_mask(self):
        return NS(box=NS(x=40, y=36, x2=130, y2=155))

    def test_native_logo_above_url_survives_on_a_cropped_sheet(self):
        with Document() as doc:
            page = doc.new_page(width=200, height=240)
            page.set_cropbox(Rect(10, 20, 190, 220))
            page.draw_rect((42, 85, 82, 125), fill=(0, 0, 0))
            page.insert_text((40, 176), 'example.org', fontsize=10)
            dx, top = _layout_origin(page)
            r = page.search_for('example.org')[0]
            paragraph = NS(layout_id=1, xobj_id=-1, box=NS(
                x=r.x0-dx, y=top-r.y1, x2=r.x1-dx, y2=top-r.y0))
            mask = self.make_mask()
            before = page.get_pixmap(matrix=Matrix(2, 2), clip=(42, 85, 82, 125)).samples
            protect_vector_art(page, [paragraph], [mask], (dx, top))
            box = mask.box
            white = Rect(dx+box.x, top-box.y2, dx+box.x2, top-box.y)
            self.assertTrue(white.contains(r))
            page.draw_rect(white, color=None, fill=(1, 1, 1))
            self.assertEqual(page.get_pixmap(matrix=Matrix(2, 2), clip=(42, 85, 82, 125)).samples, before)

    def test_raster_scan_retains_its_original_mask(self):
        with Document() as doc:
            page = doc.new_page(width=200, height=220)
            scan = Pixmap(csRGB, (0, 0, 16, 16), False)
            scan.clear_with(255)
            page.insert_image(page.rect, pixmap=scan, keep_proportion=False)
            page.draw_rect((50, 80, 90, 120), fill=(0, 0, 0))
            page.insert_text((50, 175), 'example.org')
            paragraph = NS(layout_id=0, xobj_id=-1, box=NS(x=50, y=43, x2=116, y2=58))
            mask = self.make_mask()
            original = mask.box
            protect_vector_art(page, [paragraph], [mask], _layout_origin(page))
            self.assertIs(mask.box, original)
