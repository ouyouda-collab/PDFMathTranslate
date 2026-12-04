import json
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from pdf2zh.kernel.cover_layout import colliding_headings, repair_cover


class CoverLayoutTest(unittest.TestCase):
    def test_colliding_translated_title_and_subtitle_on_a_spread(self):
        with tempfile.TemporaryDirectory() as folder:
            source, mono, dual = (Path(folder) / (s + ".pdf") for s in ("src", "zh", "spread"))
            with fitz.open() as d:
                p = d.new_page(width=400, height=600)
                p.insert_text((40, 81), "Ada Author", fontsize=16)
                p.insert_text((40, 220), "Accounting 2", fontsize=44)
                p.insert_text((40, 270), "Chart of accounts 2025", fontsize=24)
                d.new_page().insert_text((40, 50), "Second page")
                d.save(source)
            with fitz.open() as d:
                p = d.new_page(width=400, height=600)
                p.insert_text((40, 220), "会计核算", fontname="china-s", fontsize=44)
                p.insert_text((70, 230), "科目表", fontname="china-s", fontsize=24)
                d.new_page().insert_text((40, 50), "正文", fontname="china-s")
                self.assertTrue(colliding_headings(d[0]))
                d.save(mono)
            with fitz.open(source) as s, fitz.open(mono) as m, fitz.open() as d:
                p = d.new_page(width=800, height=600)
                p.show_pdf_page(fitz.Rect(0, 0, 400, 600), s, 0)
                p.show_pdf_page(fitz.Rect(400, 0, 800, 600), m, 0)
                d.new_page()
                d.save(dual)
            labels = {"0": "Ada Author", "1": "会计核算 2", "2": "2025 年会计科目表"}
            self.assertTrue(repair_cover(source, mono, dual, lambda _: json.dumps(labels)))
            with fitz.open(mono) as m, fitz.open(dual) as d:
                self.assertFalse(colliding_headings(m[0]))
                self.assertIn("Ada Author", m[0].get_text())
                self.assertIn("正文", m[1].get_text())
                for doc in (m, d):
                    self.assertIn("会计核算", doc[0].get_text().replace(" ", ""))
                self.assertIn("Chart of accounts", d[0].get_text())
            self.assertFalse(repair_cover(source, mono, dual, lambda _: self.fail("unnecessary API call")))
