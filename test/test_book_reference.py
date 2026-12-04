import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from pymupdf import Document

from pdf2zh.book_reference import ParagraphReferences, cache_key, save_glossary, use_reference, with_reference
from pdf2zh.checkpoints import translate_with_checkpoints
from pdf2zh.kernel.protocol import TranslateRequest
from test.test_checkpoints import FakeKernel


class TestBookReference(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.csv = self.root / "terms.csv"
        self.csv.write_text('原词,译词\nbank,信贷银行\nnet income,净利润\n', encoding="utf-8-sig")

    def test_uploaded_snapshot_and_reference_follow_layout_not_execution_order(self):
        glossary = save_glossary(self.csv, self.root, "zh")
        self.csv.write_text("source,target\nbank,河岸\n")
        self.assertNotEqual(save_glossary(self.csv, self.root, "zh"), glossary)
        state = self.root / "references.json"
        state.write_text(json.dumps({"previous": "", "glossary": glossary}))
        book = ParagraphReferences(state)
        inputs = ["The lender approved.", "The Bank reported net\nincome.",
                  "The river overflowed.", "The Bank reported net\nincome."]
        refs = [book.advance(s) for s in inputs]
        self.assertEqual(refs[1]["指定术语"], {"bank": "信贷银行", "net income": "净利润"})
        self.assertEqual(refs[1]["上一段原文"], inputs[0])
        self.assertEqual(refs[3]["上一段原文"], inputs[2])
        self.assertNotIn("指定术语", book.advance("A riverbank."))
        def translate(i):
            with use_reference(refs[i]):
                return with_reference(inputs[i]), cache_key(inputs[i])
        with ThreadPoolExecutor(2) as pool:
            late, early = pool.map(translate, (3, 1))
        self.assertIn(inputs[2], late[0])
        self.assertIn(inputs[0], early[0])
        self.assertNotEqual(late[1], early[1])
        self.assertEqual(with_reference("unrelated book"), "unrelated book")

    def test_conflicting_terms_rejected(self):
        self.csv.write_text("source,target\nBank,银行\nbank,岸\n")
        with self.assertRaisesRegex(ValueError, "多个译词"):
            save_glossary(self.csv, self.root, "zh")

    def test_resume_uses_previous_completed_batch_even_with_empty_page(self):
        source = self.root / "book.pdf"
        with Document() as pdf:
            for s in ["First.", "Second.", "", "Fourth."]:
                pdf.new_page().insert_text((50, 50), s)
            pdf.save(source)
        calls = []
        class Kernel(FakeKernel):
            def translate(self, request, **kwargs):
                book = ParagraphReferences(request.envs["BOOK_REFERENCE_FILE"])
                with Document(request.files[0]) as pdf:
                    for page in pdf:
                        for block in page.get_text("blocks"):
                            calls.append((block[4].strip(), book.previous))
                            book.advance(block[4])
                book.save_tail()
                return super().translate(request, **kwargs)
        req = TranslateRequest([str(source)], envs={"BOOK_REFERENCE_VERSION":"1"},
                               output=str(self.root / "out"))
        with self.assertRaises(TimeoutError):
            translate_with_checkpoints(Kernel(fail_on=2), req, batch_size=1)
        calls.clear()
        translate_with_checkpoints(Kernel(), req, batch_size=1)
        self.assertEqual(calls, [("Second.", "First."), ("Fourth.", "Second.")])
