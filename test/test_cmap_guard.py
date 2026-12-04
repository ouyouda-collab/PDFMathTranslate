import unittest
from pathlib import Path

import pymupdf

from pdf2zh.kernel.cmap_guard import isolate_font_cmaps, repair_generated_cmaps


class CMapGuardTests(unittest.TestCase):
    def test_shared_streams_are_isolated_before_pruning(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            # The isolation logic only needs valid font dictionaries and a
            # shared stream; it must preserve those stream bytes exactly.
            a = page.insert_font(fontname='china-s')
            b = page.insert_font(fontname='china-t')
            stream = doc.get_new_xref()
            doc.update_object(stream, '<<>>')
            doc.update_stream(stream, b'original full mapping')
            for xref in (a, b):
                doc.xref_set_key(xref, 'ToUnicode', f'{stream} 0 R')
            from unittest.mock import patch
            fonts = [(a, 'ttf', 'Type0', 'A', 'A.ttf', 'Identity-H'),
                     (b, 'ttf', 'Type0', 'B', 'B.ttf', 'Identity-H')]
            with patch.object(pymupdf.Page, 'get_fonts', return_value=fonts):
                isolate_font_cmaps(doc, {'A', 'B'})
            targets = [int(doc.xref_get_key(xref, 'ToUnicode')[1].split()[0]) for xref in (a, b)]
            self.assertNotEqual(*targets)
            doc.update_stream(targets[0], b'only first font glyphs')
            self.assertEqual(doc.xref_stream(targets[1]), b'original full mapping')

    def test_repair_recovers_text_without_changing_pixels(self):
        fonts = Path.home() / '.cache/babeldoc/fonts'
        path = fonts / 'SourceHanSerifCN-Regular.ttf'
        if not path.is_file():
            self.skipTest('requires the installed precise font assets')
        with pymupdf.open() as doc:
            page = doc.new_page()
            resource = path.name
            xref = page.insert_font(fontname=resource, fontfile=str(path))
            page.insert_text((40, 80), '目录 蒙特卡罗模拟 1234567890', fontname=resource)
            expected = page.get_text()
            pixels = page.get_pixmap().samples
            old = int(doc.xref_get_key(xref, 'ToUnicode')[1].split()[0])
            doc.update_stream(old, b'/CIDInit /ProcSet findresource begin 12 dict begin begincmap endcmap end end')
            damaged = doc.tobytes()
        with pymupdf.open(stream=damaged, filetype='pdf') as doc:
            self.assertNotEqual(doc[0].get_text(), expected)
            self.assertEqual(repair_generated_cmaps(doc, fonts), 1)
            repaired = doc.tobytes()
        with pymupdf.open(stream=repaired, filetype='pdf') as doc:
            self.assertEqual(doc[0].get_text().replace('\xa0', ' '), expected.replace('\xa0', ' '))
            self.assertEqual(doc[0].get_pixmap().samples, pixels)
