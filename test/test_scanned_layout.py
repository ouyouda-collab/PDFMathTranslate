import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from pdf2zh.scanned_layout import (
    ProseOverlap,
    contents_cells,
    is_ocr_scan,
    restore_blank_scan_bullets,
    restore_scanned_charts,
    validate_ocr_contents,
    validate_scan_panel,
    validate_scanned_charts,
    validate_scanned_code,
    validate_scanned_fractions,
    validate_visible_overlap,
)


class ScannedLayoutTests(unittest.TestCase):
    def document(self):
        doc = fitz.open()
        self.addCleanup(doc.close)
        doc.new_page(width=300, height=350)
        return doc

    def test_hidden_ocr_needs_a_page_image(self):
        doc = self.document()
        p = doc[0]
        p.insert_text((20, 60), "hidden", render_mode=3)
        self.assertFalse(is_ocr_scan(p))
        pix = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 100, 100), False)
        pix.clear_with(255)
        p.insert_image(p.rect, pixmap=pix, overlay=False)
        self.assertTrue(is_ocr_scan(p))

    def test_missing_number_glued_to_leader(self):
        source, target = self.document(), self.document()
        for i in range(4):
            for doc in (source, target):
                prefix = f"1.{i} " if doc is source or i != 2 else "    "
                doc[0].insert_text(
                    (20, 60 + i * 24), prefix + "Title ............... " + str(20 + i)
                )
        with self.assertRaisesRegex(RuntimeError, "目录"):
            validate_ocr_contents(source[0], target[0], 0)
        validate_ocr_contents(source[0], source[0], 0)

    def test_dotted_table_with_grouped_quantities_is_not_contents(self):
        page = self.document()[0]
        for i, value in enumerate(("80", "960", "4,160", "41,932,800", "2,516,000,000")):
            page.insert_text((20, 60 + i * 24), f"Duration ....... {value}")
        self.assertEqual(contents_cells(page), [])

    def test_split_leader_uses_the_printed_folio_at_end_of_row(self):
        page = self.document()[0]
        for i in range(4):
            y = 55 + i * 24
            page.insert_text((20, y), "Chapter title ..... 0")
            page.insert_text((250, y), str(34 + i))
        self.assertEqual([value for value, _ in contents_cells(page)],
                         ["34", "35", "36", "37"])

    def test_restore_printed_bullet_with_invisible_text_in_both_outputs(self):
        source, mono, dual = self.document(), self.document(), fitz.open()
        self.addCleanup(dual.close)
        raster = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 300, 350), False)
        raster.clear_with(255)
        source[0].insert_image(source[0].rect, pixmap=raster)
        for page in (source[0], mono[0]):
            page.insert_text((40, 120), "•", fontname="japan", render_mode=3)
        source[0].draw_circle((42.5, 116.5), 1.8, fill=(0, 0, 0))
        spread = dual.new_page(width=600, height=350)
        spread.show_pdf_page(fitz.Rect(0, 0, 300, 350), source, 0)
        spread.show_pdf_page(fitz.Rect(300, 0, 600, 350), mono, 0)
        restore_blank_scan_bullets(source, mono, dual)
        for page, dx in ((mono[0], 0), (dual[0], 300)):
            clip = fitz.Rect(40 + dx, 113, 46 + dx, 120)
            self.assertLess(min(page.get_pixmap(clip=clip).samples), 150)

    def test_mixed_short_label_and_number_collide_but_ocr_does_not(self):
        for mode in (0, 3):
            pg = self.document()[0]
            pg.insert_text((30, 80), "漏抗", fontname="china-s", fontsize=11)
            pg.insert_text((32, 81), "0.0078", fontsize=11, render_mode=mode)
            if mode:
                validate_visible_overlap(pg, 0)
            else:
                with self.assertRaisesRegex(ProseOverlap, "重叠") as raised:
                    validate_visible_overlap(pg, 13)
                self.assertEqual(raised.exception.page_number, 13)
                self.assertEqual(raised.exception.location, (32, 80, 52))

    def test_searchable_but_invisible_contents_number_fails(self):
        source, target = self.document(), self.document()
        for doc in (source, target):
            page = doc[0]
            page.insert_text((20, 30), "Contents")
            for i in range(4):
                y = 60 + i * 20
                page.insert_text((20, y), f"1.{i}")
                page.insert_text((60, y), "Chapter title")
                page.insert_text((250, y), str(20 + i),
                                 render_mode=3 if doc is target and i == 2 else 0)
        self.assertIn("22", target[0].get_text())
        with self.assertRaisesRegex(RuntimeError, "可见字形"):
            validate_ocr_contents(source[0], target[0], 0)

    def test_scan_code_statement_loss(self):
        source, target = self.document(), self.document()
        for i in range(3):
            source[0].insert_text((20, 70 + 20 * i), f'fprintf(f{i}, "%d", n);')
            target[0].insert_text((20, 70 + 20 * i), "输出格式", fontname="china-s")
        with self.assertRaisesRegex(RuntimeError, "程序清单"):
            validate_scanned_code(source[0], target[0], 0)
        validate_scanned_code(source[0], source[0], 0)

    def test_visible_marker_without_its_wrapped_item(self):
        from pdf2zh.translation_validation import validate_bullet_rows

        original, damaged = self.document(), self.document()
        source, target = original[0], damaged[0]
        pix = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 100, 100), False)
        pix.clear_with(255)
        source.insert_image(source.rect, pixmap=pix)
        source.insert_text((20, 30), 'OCR', render_mode=3)
        for y in (70, 120):
            for page in (source, target):
                page.insert_text((20, y), '●', fontname='china-s', fontsize=14)
            source.insert_text((40, y), 'The first line')
            source.insert_text((40, y + 14), 'continues here.')
        target.insert_text((40, 70), '译文', fontname='china-s')
        with self.assertRaisesRegex(RuntimeError, "原条目对齐"):
            validate_bullet_rows(source, target, 0)
        target.insert_text((62, 120), '译文', fontname='china-s')
        validate_bullet_rows(source, target, 0)

    def test_erased_curve(self):
        source, target = self.document(), self.document()
        for d in (source, target):
            pg = d[0]
            pg.draw_rect((60, 70, 240, 180), width=1.5)
            pg.insert_text((62, 197), "Fig. 3.1 Magnetization curve")
        pg = source[0]
        for x in range(75, 240, 15):
            pg.draw_line((x, 72), (x, 178), width=1)
        pg.draw_line((61, 170), (238, 75), width=2)
        with self.assertRaisesRegex(RuntimeError, "曲线"):
            validate_scanned_charts(source[0], target[0], 0)
        validate_scanned_charts(source[0], source[0], 0)

    def test_chart_recovery_keeps_caption_and_original_panel(self):
        source, mono = self.document(), self.document()
        page = source[0]
        raster = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 100, 100), False)
        raster.clear_with(255)
        page.insert_image(page.rect, pixmap=raster)
        page.insert_text((40, 195), "Fig. 1.2", render_mode=3)
        page.draw_rect((40, 70, 240, 175), width=1.5)
        for x in range(55, 240, 15):
            page.draw_line((x, 71), (x, 174), width=1)
        mono[0].insert_text((40, 196), "图中曲线", fontname="china-s")
        with tempfile.TemporaryDirectory() as root:
            paths = [
                Path(root) / name for name in ("source.pdf", "mono.pdf", "dual.pdf")
            ]
            source.save(paths[0])
            mono.save(paths[1])
            with fitz.open() as dual:
                spread = dual.new_page(width=600, height=350)
                spread.show_pdf_page(fitz.Rect(0, 0, 300, 350), source, 0)
                spread.show_pdf_page(fitz.Rect(300, 0, 600, 350), mono, 0)
                dual.save(paths[2])
            repaired, paired = restore_scanned_charts(*paths, [0])
            self.assertNotEqual(repaired, paths[1])
            with fitz.open(repaired) as single, fitz.open(paired) as dual:
                self.assertIn("图中曲线", single[0].get_text())
                validate_scanned_charts(page, single[0], 0)
                validate_scan_panel(single[0], dual, 1, 0, 0)
                self.assertEqual(
                    page.get_pixmap().samples,
                    dual[0].get_pixmap(clip=page.rect).samples,
                )
            self.assertEqual(
                restore_scanned_charts(paths[0], repaired, paired, [0]),
                (repaired, paired),
            )

    def test_dropped_decimal_denominator_and_valid_inline_fraction(self):
        src, bad, good = self.document(), self.document(), self.document()
        page = src[0]
        page.insert_text((40, 90), "a = b =")
        page.insert_text((100, 85), "0.25", fontsize=10)
        page.insert_text((100, 97), "0.50", fontsize=10)
        page.draw_line((99, 87.5), (121, 87.5), width=1)
        for doc, text in ((bad, "漏抗 0.25"), (good, "漏抗 0.25/0.50")):
            doc[0].insert_text((30, 90), text, fontname="china-s", fontsize=12)
        with self.assertRaisesRegex(RuntimeError, "分数"):
            validate_scanned_fractions(page, bad[0], 0)
        validate_scanned_fractions(page, good[0], 0)

    def test_dual_missing_ink_with_matching_searchable_text(self):
        mono = self.document()
        mono[0].draw_rect((40, 40, 95, 95), fill=(0, 0, 0))
        mono[0].insert_text((40, 120), "same OCR", render_mode=3)
        dual = fitz.open()
        self.addCleanup(dual.close)
        p = dual.new_page(width=600, height=350)
        p.insert_text((340, 120), "same OCR", render_mode=3)
        with self.assertRaisesRegex(RuntimeError, "印刷内容"):
            validate_scan_panel(mono[0], dual, 1, 0, 0)
        p.show_pdf_page(fitz.Rect(300, 0, 600, 350), mono, 0)
        validate_scan_panel(mono[0], dual, 1, 0, 0)
