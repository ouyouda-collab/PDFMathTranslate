import unittest
from pymupdf import Document, Rect
from pdf2zh.code_blocks import code_rectangles, restore_code_blocks


class TestCodeBlocks(unittest.TestCase):
    def test_white_numbered_listing_includes_comments_past_background(self):
        with Document() as doc:
            page = doc.new_page(width=400, height=500)
            page.draw_rect(Rect(30, 100, 160, 160), fill=(1, 1, 1))
            for index in range(3):
                page.insert_text((31, 115 + index * 14),
                                 f'{129 + index}    x = x + 1;    % Increment x',
                                 fontname='cour', fontsize=8)
            page.insert_text((30, 180), 'Ordinary prose')
            panel, = code_rectangles(page)
            self.assertGreater(panel.x1, 160)
            self.assertLess(panel.y1, 170)

    def test_shading_drawn_as_one_pen_stroke_per_code_line(self):
        with Document() as doc:
            page = doc.new_page(width=400, height=500)
            for y in (106, 118):
                page.draw_line((30,y), (370,y), color=(.9,.9,.9), width=12)
                page.insert_text((40,y+3), 'node = node.next;', fontname='cour', fontsize=8)
            self.assertEqual(code_rectangles(page), [Rect(30,100,370,124)])

    def test_preserves_code_and_translated_prose_in_both_outputs(self):
        with Document() as source, Document() as mono, Document() as dual:
            page = source.new_page(width=400,height=500)
            box = Rect(30,100,370,170)
            page.draw_rect(box, fill=(.92,.93,.95))
            page.insert_text((40,125), 'df = prices.pct_change()', fontname='cour', fontsize=11)
            page.insert_text((40,60), 'Source prose')
            translated = mono.new_page(width=400,height=500)
            translated.draw_rect(box, fill=(.92,.93,.95))
            translated.insert_text((40,125), 'BROKEN CODE')
            translated.insert_text((370,145), 'y_', fontsize=10)
            translated.insert_text((40,60), 'Translated prose')
            spread = dual.new_page(width=800,height=500)
            spread.show_pdf_page(Rect(0,0,400,500),source,0)
            spread.show_pdf_page(Rect(400,0,800,500),mono,0)
            self.assertEqual(len(code_rectangles(source[0])), 1)
            self.assertEqual(restore_code_blocks(source,mono,dual),1)
            for target, rect in [(mono[0],box),(dual[0],box+Rect(400,0,400,0))]:
                self.assertIn('df = prices.pct_change()',target.get_text(clip=rect))
                self.assertNotIn('BROKEN',target.get_text())
                self.assertNotIn('y_', target.get_text())
            self.assertIn('Translated prose', mono[0].get_text())
            self.assertIn('Translated prose', dual[0].get_text())
            self.assertNotIn('Source prose', mono[0].get_text())

    def test_note_with_mixed_fonts_is_not_code(self):
        with Document() as doc:
            page=doc.new_page()
            page.draw_rect(Rect(20,20,400,100),fill=(.9,.9,.9))
            page.insert_text((30,45),'Note: ordinary prose',fontname='tiro')
            page.insert_text((30,65),'variable_name',fontname='cour')
            self.assertEqual(code_rectangles(page),[])

    def test_code_panel_continuing_beyond_page_is_clipped_and_preserved(self):
        with Document() as doc:
            page = doc.new_page(width=400,height=500)
            page.draw_rect(Rect(30,400,370,650),fill=(.92,.93,.95))
            page.insert_text((40,430),'import warnings',fontname='cour')
            self.assertEqual(code_rectangles(page),[Rect(30,400,370,500)])
