import io
import unittest
import pymupdf
from PIL import Image
from pdf2zh.layout_repair import InlineTypesetter


class TestInlineTypesetter(unittest.TestCase):
    def setUp(self):
        self.fonts={name:pymupdf.Font('helv') for name in ('regular','bold','latin','latinbold','code')}
        self.typesetter=InlineTypesetter(self.fonts)

    def test_wrap_preserves_tail_and_keeps_every_atom_inside_region(self):
        box=pymupdf.Rect(20,20,180,120)
        text='A long explanatory sentence <F1> followed by the complete final tail.'
        image={'width':15,'ascent':10,'descent':2}
        size,placed=self.typesetter.layout(text,box,12,[image])
        self.assertIn('tail.', ''.join(atom.text for atom,*_ in placed))
        self.assertEqual(sum(atom.image is not None for atom,*_ in placed),1)
        for atom,x,y,w,up,down in placed:
            self.assertGreaterEqual(x,box.x0)
            self.assertLessEqual(x+w,box.x1+.01)
            self.assertGreaterEqual(y-up,box.y0-.01)
            self.assertLessEqual(y+down,box.y1+.01)

    def test_missing_or_duplicated_formula_is_rejected(self):
        image={'width':10,'ascent':10,'descent':0}
        for text in ['no formula here','<F1> and <F1>']:
            with self.assertRaises(ValueError):
                self.typesetter.layout(text,pymupdf.Rect(0,0,200,100),12,[image])

    def test_code_with_chinese_comments_uses_a_font_that_covers_them(self):
        fonts={**self.fonts,'regular':pymupdf.Font('china-s')}
        atoms=InlineTypesetter(fonts).atoms('`name中文`')
        self.assertEqual(''.join(a.text for a in atoms),'name中文')
        self.assertTrue(all(fonts[a.font].has_glyph(ord(c)) for a in atoms for c in a.text))

    def test_url_annotation_does_not_include_following_chinese_explanation(self):
        fonts={**self.fonts,'regular':pymupdf.Font('china-s')}
        atoms=InlineTypesetter(fonts).atoms('https://example.org/path——说明')
        self.assertEqual({a.href for a in atoms if a.href},{'https://example.org/path'})

    def test_formula_mask_preserves_background_instead_of_a_black_box(self):
        def png(image):
            stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()
        mask=Image.new('L',(10,10),0)
        for y in range(10):mask.putpixel((5,y),255)
        image={'width':20,'ascent':20,'descent':0,
               'data':png(Image.new('RGB',(10,10),'black')),'mask':png(mask)}
        with pymupdf.open() as doc:
            page=doc.new_page(width=100,height=100)
            page.draw_rect(page.rect,fill=(.8,.9,1),color=None)
            layout=self.typesetter.layout('<F1>',pymupdf.Rect(20,20,80,80),12,[image])
            self.typesetter.paint(page,layout,[image])
            pix=page.get_pixmap()
            self.assertEqual(pix.pixel(22,22)[:3],(204,229,255))
            self.assertLess(sum(pix.pixel(31,25)[:3]),500)

    def test_too_small_region_fails_instead_of_losing_text(self):
        with self.assertRaises(ValueError):
            self.typesetter.layout('A long sentence that must stay complete.',pymupdf.Rect(0,0,8,8),12,min_size=9)
