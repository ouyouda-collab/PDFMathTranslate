"""Run with the precise venv; no model, API calls, or downloaded assets needed."""
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class PreciseListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            available = importlib.util.find_spec('babeldoc.format.pdf.document_il')
        except ModuleNotFoundError:
            available = None
        if not available:
            raise unittest.SkipTest('requires the isolated precise venv')
        import babeldoc.const
        cls.cache = tempfile.TemporaryDirectory()
        cls.original_cache = babeldoc.const.CACHE_FOLDER
        babeldoc.const.CACHE_FOLDER = Path(cls.cache.name)
        from babeldoc.format.pdf.document_il.midend.paragraph_finder import ParagraphFinder
        cls.finder = ParagraphFinder.__new__(ParagraphFinder)
        cls.finder.translation_config = SimpleNamespace(
            formular_font_pattern=None, split_short_lines=False,
            short_line_split_factor=.5, merge_alternating_line_numbers=True,
            ocr_workaround=False, debug=False)

    @classmethod
    def tearDownClass(cls):
        import babeldoc.const
        babeldoc.const.CACHE_FOLDER = cls.original_cache
        from babeldoc.translator.cache import db
        db.close()
        cls.cache.cleanup()

    def chars(self, text, x, y):
        from babeldoc.format.pdf.document_il import Box, PdfCharacter, PdfStyle, VisualBbox
        return [PdfCharacter(char_unicode=c, box=Box(x+i*5,y,x+(i+1)*5,y+10),
                             visual_bbox=VisualBbox(Box(x+i*5,y,x+(i+1)*5,y+10)),
                             pdf_style=PdfStyle(font_id='f1',font_size=10),
                             xobj_id=-1, render_order=i, vertical=False)
                for i,c in enumerate(text)]

    def page(self, lines):
        from babeldoc.format.pdf.document_il import Box, Page, PageLayout
        chars=[]
        for row,line in enumerate(lines):
            y=700-row*20
            if isinstance(line,tuple):
                # Actual failure: the PDF paints the right-hand leaders first.
                chars += self.chars(line[1],250,y)+self.chars(line[0],40,y)
            else:
                chars += self.chars(line,40,y)
        return Page(page_number=0,pdf_character=chars,
                    page_layout=[PageLayout(Box(0,0,600,800),id=1,class_name='plain text')])

    def test_real_parser_reproduction_and_fixed_row_order(self):
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        page=self.page([('Preface', '. . . . 10'),('The chapters','. . . . 16'),
                        ('Acknowledgements','. . . . 18')])
        self.finder.process_page(page)
        self.assertEqual(len(page.pdf_paragraph),1)  # upstream bug reproduced
        split_list_paragraphs(self.finder,page)
        self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph],
                         ['Preface','The chapters','Acknowledgements'])
        fixed=''.join(c.char_unicode for c in page.pdf_character)
        self.assertIn('10',fixed)
        self.assertIn('16',fixed)
        self.assertIn('18',fixed)

    def test_index_rows_are_independent_with_their_references(self):
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        texts=[f'Entry {chr(65+i)} {10+i}, 25-6' for i in range(10)]
        page=self.page(texts)
        self.finder.process_page(page)
        self.assertEqual(len(page.pdf_paragraph),1)
        split_list_paragraphs(self.finder,page)
        self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph],
                         [f'Entry {chr(65+i)}' for i in range(10)])
        fixed = ''.join(c.char_unicode for c in page.pdf_character)
        for i in range(10):
            self.assertIn(f'{10+i}, 25-6', fixed)

    def test_multiline_index_references_keep_their_glyph_positions(self):
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        rows = ['First subject, xvii, 227,', '238, 247, 250',
                'Second subject, 195–', '197, 199,', '201']
        page = self.page(rows)
        def positions(chars):
            return [(c.char_unicode, c.box.x, c.box.y) for c in chars]
        expected = []
        titles = ['First subject,', '', 'Second subject,', '', '']
        for i, (line, title) in enumerate(zip(rows, titles)):
            expected.extend(positions(self.chars(line, 40, 700 - i * 20)[len(title):]))
        self.finder.process_page(page)
        split_list_paragraphs(self.finder, page, 'index')
        self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph],
                         ['First subject,', 'Second subject,'])
        self.assertCountEqual(positions(page.pdf_character), expected)

    def test_prose_geometry_and_compositions_unchanged(self):
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        page=self.page(['An ordinary paragraph continues', 'on a second line without references.'])
        self.finder.process_page(page)
        original=copy.deepcopy(page)
        split_list_paragraphs(self.finder,page)
        self.assertEqual(page,original)

    def test_overwide_inferred_region_cannot_place_translation_outside_page(self):
        from pymupdf import Font
        from babeldoc.format.pdf.document_il import Box, Cropbox, Page, PdfParagraph, PdfStyle
        from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting, TypesettingUnit
        from pdf2zh.kernel.typesetting_guard import install
        font=Font('china-s')
        style=PdfStyle(font_id='base',font_size=10)
        engine=Typesetting.__new__(Typesetting)
        engine.translation_config = SimpleNamespace()
        engine.is_cjk=True
        engine.font_mapper=SimpleNamespace(base_font=font)
        page=Page(page_number=0,cropbox=Cropbox(Box(0,0,600,800)))
        units=[TypesettingUnit(unicode='字',font=font,font_size=10,style=style,xobj_id=-1)
               for _ in range(120)]
        original=getattr(Typesetting._find_optimal_scale_and_layout,'__wrapped__',
                         Typesetting._find_optimal_scale_and_layout)
        broken=PdfParagraph(box=Box(40,50,650,100),debug_id='overflow')
        original(engine,broken,page,units,apply_layout=True)
        self.assertGreater(max(c.pdf_character.box.x2 for c in broken.pdf_paragraph_composition),600)
        install();install()
        repaired=PdfParagraph(box=Box(40,50,650,100),debug_id='bounded')
        engine._find_optimal_scale_and_layout(repaired,page,units,apply_layout=True)
        self.assertEqual(len(repaired.pdf_paragraph_composition),120)
        self.assertLessEqual(max(c.pdf_character.box.x2 for c in repaired.pdf_paragraph_composition),595)

    def test_bullets_and_fragmented_introduction_preserve_every_glyph(self):
        from unittest.mock import patch
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        rows = [dict(bbox=(40,90,350,100), spans=[dict(text='A sentence introducing this list',
                    bbox=(40,90,350,100),size=10)])]
        entries = []
        paragraphs = []
        all_chars = []
        for text,x in [('A sentence ',40),('introducing this list',95)]:
            chars=self.chars(text,x,700);all_chars+=chars
            p=PdfParagraph(pdf_paragraph_composition=[self.finder.create_line(chars)])
            self.finder.update_paragraph_data(p,update_unicode=True);paragraphs.append(p)
        list_lines=[]
        for i,text in enumerate(['Management commentary','Press releases','Investor presentations']):
            y=113+i*20
            row=dict(bbox=(40,y-10,300,y),spans=[dict(text='•',bbox=(40,y-10,45,y),size=10),
                     dict(text=text,bbox=(60,y-10,300,y),size=10)])
            rows.append(row);entries.append(dict(lines=[row],marker=row['spans'][0]['bbox'],index=i+1))
            chars=self.chars('• ',40,800-y)+self.chars(text,60,800-y);all_chars+=chars
            list_lines.append(self.finder.create_line(chars))
        p=PdfParagraph(pdf_paragraph_composition=list_lines)
        self.finder.update_paragraph_data(p,update_unicode=True);paragraphs.append(p)
        page=Page(page_number=0,pdf_paragraph=paragraphs)
        source=SimpleNamespace(rect=SimpleNamespace(height=800), rotation=0,
                               transformation_matrix=SimpleNamespace(e=0, f=800))
        with patch('pdf2zh.kernel.structured_lists.bullet_entries',return_value=(rows,entries)):
            split_list_paragraphs(self.finder,page,source=source)
        self.assertEqual(sorted(p.unicode.strip() for p in page.pdf_paragraph),sorted([
            'A sentence introducing this list','Management commentary','Press releases','Investor presentations']))
        self.assertEqual(''.join(c.char_unicode for c in page.pdf_character),'• • • ')
        retained=page.pdf_character+[c for p in page.pdf_paragraph for comp in p.pdf_paragraph_composition
                                    for c in comp.pdf_line.pdf_character]
        self.assertEqual(len(retained),len(all_chars))
        self.assertEqual(len({id(c) for c in retained}),len(all_chars))

    def test_link_only_contents_entries_remain_separate_paragraphs(self):
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        texts = ['Preface', 'Acquiring Financial Data', 'Data Preprocessing',
                 'Visualizing Financial Time Series', 'Asset Allocation']
        page = self.page(texts)
        self.finder.process_page(page)
        self.assertEqual(len(page.pdf_paragraph), 1)  # actual upstream merge
        split_list_paragraphs(self.finder, page, 'linked_contents')
        self.assertEqual([p.unicode for p in page.pdf_paragraph], texts)

    def test_dense_index_rows_restore_source_geometry_before_sorting(self):
        from pymupdf import Document
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        texts = [f'Subject {chr(65+i)}, {30+i}' for i in range(10)]
        with Document() as source:
            original = source.new_page(width=600, height=800)
            chars = []
            for i, text in enumerate(texts):
                original.insert_text((40, 100+i*10), text, fontsize=10)
                chars += self.chars(text, 40, 700-i*10)
            # Simulate upstream combining tightly spaced rows into one line.
            paragraph = PdfParagraph(pdf_paragraph_composition=[self.finder.create_line(chars)])
            self.finder.update_paragraph_data(paragraph, update_unicode=True)
            page = Page(page_number=0, pdf_paragraph=[paragraph])
            split_list_paragraphs(self.finder, page, 'index', original)
            self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph],
                             [f'Subject {chr(65+i)},' for i in range(10)])
            restored = [c for p in page.pdf_paragraph for comp in p.pdf_paragraph_composition
                        for c in comp.pdf_line.pdf_character] + page.pdf_character
            self.assertEqual(len(restored), len(chars))
            self.assertEqual(len({id(c) for c in restored}), len(chars))

    def test_positioned_index_words_without_painted_spaces(self):
        from pymupdf import Document
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import split_list_paragraphs

        with Document() as source:
            original = source.new_page(width=600, height=800)
            lines = []
            for i, word in enumerate(('centre', 'chain')):
                # The extractor infers a word break from the inter-glyph gap.
                from pymupdf import get_text_length
                ref_x = 40 + get_text_length(word, fontsize=10) + 2.8
                chars = []
                for x, token in ((40, word), (ref_x, '220')):
                    original.insert_text((x, 100 + 12*i), token, fontsize=10)
                    chars.extend(self.chars(token, x, 700 - 12*i))
                lines.append(self.finder.create_line(chars))
            paragraph = PdfParagraph(pdf_paragraph_composition=lines)
            self.finder.update_paragraph_data(paragraph, update_unicode=True)
            page = Page(page_number=0, pdf_paragraph=[paragraph])
            split_list_paragraphs(self.finder, page, 'index', original)
            self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph], ['centre', 'chain'])
            self.assertEqual(''.join(c.char_unicode for c in page.pdf_character), '220220')

    def test_detached_index_references_stay_with_their_source_row_and_column(self):
        from pymupdf import Document, Font
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import detached_index_rows, page_list_kind, split_list_paragraphs

        with Document() as source:
            original = source.new_page(width=600, height=800)
            original.insert_text((40, 50), 'Index', fontsize=16)
            font = Font('cour')
            glyphs, titles, fixed = [], [], []

            def draw(text, x, y):
                original.insert_text((x, y), text, fontname='cour', fontsize=10)
                chars = self.chars(text, x, 800 - y)
                for j, char in enumerate(chars):
                    for box in (char.box, char.visual_bbox.box):
                        box.x, box.x2 = x + j * 6, x + (j + 1) * 6
                glyphs.extend(chars)
                return chars

            for column, x in enumerate((40, 320)):
                for row in range(4):
                    y = 100 + row * 16
                    title = f'Term {chr(65 + 4 * column + row)}'
                    titles.append(title)
                    draw(title, x, y)
                    ref = '29,' if row == 3 else f'{10 + row}, 14'
                    fixed.extend(draw(ref, x + font.text_length(title, fontsize=10) + 9, y))
                    if row == 3:
                        fixed.extend(draw('32', x + 9, y + 12))
            self.assertEqual(page_list_kind(original), 'index')
            self.assertEqual(len(detached_index_rows(original)), len(titles))
            # Upstream paragraph discovery merged both columns and their references.
            paragraph = PdfParagraph(pdf_paragraph_composition=[self.finder.create_line(glyphs)])
            self.finder.update_paragraph_data(paragraph, update_unicode=True)
            page = Page(page_number=0, pdf_paragraph=[paragraph])
            split_list_paragraphs(self.finder, page, 'index', original)
            self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph], titles)
            self.assertCountEqual(map(id, page.pdf_character), map(id, fixed))

    def test_installed_placeholder_parser_cleans_no_placeholder_branch(self):
        from pdf2zh.kernel.placeholder_guard import install
        from babeldoc.format.pdf.document_il.midend.il_translator import ILTranslator
        install();install()
        translator=ILTranslator.__new__(ILTranslator)
        source=ILTranslator.TranslateInput('become entangled',[],None)
        result=translator.parse_translate_output(source,"逐渐<style id='1'>纠缠")
        self.assertEqual(result[0].pdf_same_style_unicode_characters.unicode,'逐渐纠缠')

    def test_detached_contents_cells_rebuild_titles_and_keep_numbers_fixed(self):
        from pymupdf import Document
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import split_list_paragraphs
        with Document() as source:
            original = source.new_page(width=600, height=800)
            original.insert_text((40, 40), 'Contents', fontsize=18)
            paragraphs = []
            all_chars = []
            for i in range(8):
                y = 100 + i * 17
                for text, x in ((f'2.{i}' + ('.' if i == 0 else ''), 40), (f'Accounting topic {chr(65+i)}', 90),
                                (str(20+i), 520)):
                    original.insert_text((x, y), text, fontsize=10)
                    chars = self.chars(text, x, 800-y)
                    if x == 40 and text.endswith('.'):
                        from pymupdf import Font
                        advances = Font('helv').char_lengths(text, fontsize=10)
                        for j, char in enumerate(chars):
                            for box in (char.box, char.visual_bbox.box):
                                box.x = x + sum(advances[:j])
                                box.x2 = x + sum(advances[:j+1])
                    all_chars.extend(chars)
                    para = PdfParagraph(pdf_paragraph_composition=[self.finder.create_line(chars)])
                    self.finder.update_paragraph_data(para, update_unicode=True)
                    paragraphs.append(para)
            page = Page(page_number=0, pdf_paragraph=paragraphs)
            split_list_paragraphs(self.finder, page, 'linked_contents', original)
            self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph],
                             [f'Accounting topic {chr(65+i)}' for i in range(8)])
            self.assertTrue(all(p.box.x2 == 514 for p in page.pdf_paragraph))
            fixed = ''.join(c.char_unicode for c in page.pdf_character)
            for i in range(8):
                self.assertIn(f'2.{i}' + ('.' if i == 0 else ''), fixed)
                self.assertIn(str(20+i), fixed)
            retained = page.pdf_character + [c for p in page.pdf_paragraph
                                            for comp in p.pdf_paragraph_composition
                                            for c in comp.pdf_line.pdf_character]
            self.assertEqual(len(retained), len(all_chars))
            self.assertEqual(len({id(c) for c in retained}), len(all_chars))

    def test_tall_formula_does_not_capture_next_contents_folio(self):
        from pymupdf import Document
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import _split_source_rows
        with Document() as doc:
            source = doc.new_page(width=600, height=800)
            formula = (130, 90, 144, 110)
            folio = (520, 102, 535, 112)
            rows = [
                dict(bbox=(90, 90, 535, 110), spans=[
                    dict(text='Formula', bbox=formula),
                    dict(text='255', bbox=(520, 90, 535, 100))]),
                dict(bbox=(90, 102, 535, 112), spans=[
                    dict(text='Title', bbox=(90, 102, 115, 112)),
                    dict(text='256', bbox=folio)], fixed_boxes=[folio]),
            ]
            chars = self.chars('Title', 90, 688) + self.chars('256', 520, 688)
            paragraph = PdfParagraph(pdf_paragraph_composition=[self.finder.create_line(chars)])
            self.finder.update_paragraph_data(paragraph, update_unicode=True)
            page = Page(page_number=0, pdf_paragraph=[paragraph])
            _split_source_rows(self.finder, page, source, rows)
            self.assertEqual(''.join(c.char_unicode for c in page.pdf_character), '256')
            self.assertEqual([p.unicode.strip() for p in page.pdf_paragraph], ['Title'])

    def test_wrapped_contents_titles_keep_source_line_order_and_number_positions(self):
        from pymupdf import Document
        from babeldoc.format.pdf.document_il import Page, PdfParagraph
        from pdf2zh.kernel.structured_lists import split_list_paragraphs, linked_contents_rows
        with Document() as source:
            original = source.new_page(width=600, height=800)
            original.insert_text((40,40),'Contents',fontsize=18)
            paragraphs = []
            for i in range(4):
                y = 100+i*40
                for text,x,baseline in ((f'2.{i}',40,y), (f'Accounting topic {chr(65+i)} ',90,y),
                                        ('continued title ',90,y+12), (str(20+i),520,y+12)):
                    original.insert_text((x,baseline),text,fontsize=10)
                    chars = self.chars(text,x,800-baseline)
                    para = PdfParagraph(pdf_paragraph_composition=[self.finder.create_line(chars)])
                    self.finder.update_paragraph_data(para,update_unicode=True)
                    paragraphs.append(para)
            rows = linked_contents_rows(original)
            self.assertEqual(len(rows),4)
            self.assertTrue(all(len(r['lines'])==2 for r in rows))
            page = Page(page_number=0,pdf_paragraph=paragraphs)
            split_list_paragraphs(self.finder,page,'linked_contents',original)
            for i,paragraph in enumerate(page.pdf_paragraph):
                self.assertIn(f'Accounting topic {chr(65+i)}',paragraph.unicode)
                self.assertIn('continued title',paragraph.unicode)
                self.assertEqual(len(paragraph.pdf_paragraph_composition),2)
                self.assertEqual(paragraph.box.x,90)


if __name__=='__main__':
    unittest.main()
