import unittest
from pymupdf import Document

from pdf2zh.kernel.structured_lists import LEADER, REFERENCE, entry_groups, list_kind, page_list_kind
from pdf2zh.kernel.placeholder_guard import strip_generated_style_tags
from pdf2zh.translation_validation import validate_structured_page


class StructuredListTests(unittest.TestCase):
    def test_bare_reference_numbers_cross_digit_boundary(self):
        from pdf2zh.kernel.structured_lists import _bibliography_rows
        from pymupdf import get_text_length

        with Document() as doc:
            page = doc.new_page()
            page.insert_text((40, 40), "4 Preparative Chemistry")
            for i, number in enumerate(range(97, 103)):
                x = 60 - get_text_length(str(number), fontsize=10)
                page.insert_text((x, 80 + i * 24), f"{number} Smith, J. (2020). Title.", fontsize=10)
            entries = _bibliography_rows(page)
            self.assertEqual([row['spans'][0]['text'].split()[0] for row in entries],
                             ["4", "97", "98", "99", "100", "101", "102"])

    def test_offset_ocr_contents_keeps_both_numbered_columns(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page(width=600)
            page.insert_text((360, 90), 'INHALTSVERZEICHNIS')
            for x in (70, 269):
                for i in range(3):
                    y = 130 + 15 * i
                    page.insert_text((x, y), f'2.{i + 1}', fontsize=8)
                    page.insert_text((x + 25, y), 'Title ....', fontsize=8)
                    page.insert_text((x + 170, y), str(130 + i), fontsize=8)
            rows = [r for r in linked_contents_rows(page) if r.get('fixed_boxes')]
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertLess(row['bbox'][2] - row['bbox'][0], 195)
                self.assertEqual(row['fixed_boxes'],
                                 [row['spans'][0]['bbox'], row['spans'][-1]['bbox']])

    def test_short_chapter_directory_above_abstract_ignores_opposite_column(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page(width=600)
            page.insert_text((40, 80), '22.9')
            for y, x, title in [(80, 78, 'Conclusions'), (98, 40, 'References')]:
                page.insert_text((x, y), title + ' . . . . .')
                page.insert_text((260, y), '842')
                page.insert_text((400, y), 'E = hf')
            page.insert_text((52, 132), 'Abstract')
            for y in (160, 180, 200):
                page.insert_text((52, y), 'An ordinary line of prose')
                page.insert_text((480, y), '10')
            rows = linked_contents_rows(page)
            self.assertEqual([r['spans'][-1]['text'] for r in rows], ['842', '842'])
            self.assertTrue(all(r['bbox'][2] < 300 and r['bbox'][3] < 120 for r in rows))

    def test_dotted_chapter_contents_with_two_columns_and_repeated_folios(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page(width=600)
            for col, x in enumerate((40, 320)):
                for i in range(3):
                    y = 100 + 18 * i
                    page.insert_text((x, y), f'{col+1}.{i+1}')
                    page.insert_text((x + 30, y), 'Title . . . . .')
                    page.insert_text((x + 220, y), '4')
            rows = linked_contents_rows(page)
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r['bbox'][2] - r['bbox'][0] < 250 for r in rows))
            self.assertTrue(all(len(r['fixed_boxes']) == 2 for r in rows))

    def test_contents_folio_on_first_line_of_hanging_title(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page()
            page.insert_text((50, 55), 'Contents')
            for title, y, folio in [('Activity one', 100, '15'), ('Activity two', 130, '19'),
                                    ('Activity three', 150, '22')]:
                page.insert_text((50, y), title)
                page.insert_text((515, y), folio)
            page.insert_text((100, 113), 'Continuation')
            first, second, _ = linked_contents_rows(page)
            self.assertEqual(first['spans'][-1]['text'], 'Continuation')
            self.assertEqual(first['fixed_boxes'], [first['spans'][1]['bbox']])
            self.assertEqual(second['spans'][0]['text'], 'Activity two')

    def test_volume_and_contributors_do_not_merge_inline_contents(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page()
            page.insert_text((80, 50), 'Contents')
            page.insert_text((80, 70), 'Volume 1')
            page.insert_text((40, 90), '1')
            page.insert_text((80, 90), 'Chapter')
            page.insert_text((130, 90), '1')
            page.insert_text((80, 106), 'Jane Doe and John Doe', fontname='tiit')
            for i in range(1, 4):
                y = 110 + i * 15
                page.insert_text((40, y), f'1.{i}')
                page.insert_text((80, y), 'Topic')
                page.insert_text((115, y), str(i), fontname='tiit')
            rows = linked_contents_rows(page)
            self.assertEqual([r['spans'][0]['text'] for r in rows],
                             ['Volume 1', '1', 'Jane Doe and John Doe', '1.1', '1.2', '1.3'])
            validate_structured_page(page, page, 0)

    def test_simple_chapter_contents_preserves_inline_folios(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page()
            page.insert_text((490, 28), 'vii')
            page.insert_text((50, 50), 'Contents')
            for i, folio in enumerate(('ix', '27', 'C-1'), start=1):
                y = 80 + 20 * i
                page.insert_text((50, y), str(i))
                page.insert_text((85, y), 'Chapter title', fontname='tiro')
                page.insert_text((165, y), folio)
            rows = linked_contents_rows(page)
            self.assertEqual(len(rows), 3)
            self.assertEqual([s['text'] for s in rows[0]['spans']], ['1', 'Chapter title', 'ix'])
            for row in rows:
                self.assertEqual(row['fixed_boxes'], [row['spans'][-1]['bbox'], row['spans'][0]['bbox']])
            validate_structured_page(page, page, 0)
            with Document(stream=doc.tobytes(), filetype='pdf') as changed:
                target = changed[0]
                target.add_redact_annot(target.search_for('C-1')[0])
                target.apply_redactions()
                with self.assertRaisesRegex(RuntimeError, '页码'):
                    validate_structured_page(page, target, 0)

    def test_figure_directory_groups_wrapped_captions_with_their_folios(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page()
            page.insert_text((48, 45), 'List of Figures')
            for i, y in enumerate((70, 90, 122), start=1):
                page.insert_text((48, y), f'Fig. 2.{i}')
                page.insert_text((105, y), 'Caption')
                if i == 2:
                    y += 14
                    page.insert_text((105, y), 'continued')
                page.insert_text((200, y), '...................')
                page.insert_text((300, y), str(70 + i))

            entries = linked_contents_rows(page)
            self.assertEqual([len(e['lines']) for e in entries], [1, 2, 1])
            for entry in entries:
                self.assertEqual(entry['fixed_boxes'], [entry['spans'][-1]['bbox']])
            validate_structured_page(page, page, 0)

    def test_graphical_bullets_anchor_each_symbol_definition(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        from pdf2zh.translation_validation import validate_bullet_rows

        with Document() as original, Document() as damaged:
            page, merged = original.new_page(), damaged.new_page()
            for i, symbol in enumerate(('A', 'B', 'C')):
                y = 80 + 24 * i
                for target in (page, merged):
                    target.draw_circle((45, y - 3), 1.7, color=None, fill=(0, 0, 0))
                page.insert_text((55, y), f'{symbol} = original definition')
            merged.insert_text((55, 80), 'A = first B = second C = third')
            entries = bullet_entries(page)[1]
            self.assertEqual(len(entries), 3)
            self.assertTrue(all('formula_end' in entry for entry in entries))
            validate_bullet_rows(page, page, 0)
            with self.assertRaisesRegex(RuntimeError, '符号定义'):
                validate_bullet_rows(page, merged, 0)

    def test_two_column_chapter_directory_keeps_decimal_paragraph_numbers(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows

        with Document() as doc:
            page = doc.new_page(width=480, height=680)
            for x, right, first in ((55, 205, 1), (250, 405, 5)):
                for index in range(4):
                    y = 110 + index * 22
                    page.insert_text((x, y), f'{index + 1}. Abgaben . . . . .', fontsize=9)
                    page.insert_text((right, y), f'18.{first + index}', fontsize=9)
            rows = linked_contents_rows(page)
            self.assertEqual(len(rows), 8)
            labels = [span['text'].strip() for row in rows for span in row['spans']
                      if span['bbox'] in row['fixed_boxes']]
            self.assertEqual(labels, [f'18.{i}' for i in range(1, 9)])

    def test_two_columns_with_inline_leaders_and_wrapped_titles(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            page = doc.new_page(width=540)
            for x, chapter in ((25, 2), (295, 3)):
                for i in range(3):
                    y = 50 + i * 32
                    page.insert_text((x, y), f'{chapter}.{i}')
                    page.insert_text((x + 30, y), 'Bending theory')
                    page.insert_text((x + 30, y + 13), f'for plates ........ {chapter * 100 + i}')
            rows = linked_contents_rows(page)
            self.assertEqual([r['spans'][-1]['text'] for r in rows],
                             ['200', '201', '202', '300', '301', '302'])
            for row in rows:
                self.assertEqual(len(row['lines']), 2)
                self.assertEqual(row['fixed_boxes'], [row['spans'][-1]['bbox'], row['spans'][0]['bbox']])
                self.assertFalse(row['bbox'][0] < 270 < row['bbox'][2])

    def test_two_column_contents_keep_folios_and_contributors_in_their_column(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            page = doc.new_page(width=440)
            page.insert_text((45, 35), 'Table of contents')
            for x, first in ((45, 10), (245, 40)):
                for i in range(3):
                    y = 80 + 55 * i
                    page.insert_text((x, y), 'Chapter title')
                    page.insert_text((x + 135, y), str(first + i))
                    page.insert_text((x, y + 14), 'continued')
                    page.insert_text((x + 10, y + 28), 'Author Name')
            rows = linked_contents_rows(page)
            titles = [r for r in rows if r.get('fixed_boxes')]
            self.assertEqual([r['lines'][0]['spans'][-1]['text'] for r in titles],
                             ['10', '11', '12', '40', '41', '42'])
            self.assertEqual([len(r['lines']) for r in titles], [2] * 6)
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(r['bbox'][2] < 220 or r['bbox'][0] > 220 for r in rows))
            validate_structured_page(page, page, 0)

    def test_citations_in_a_font_span_keep_their_hanging_indent(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        from pdf2zh.translation_validation import validate_bullet_rows
        from pymupdf import get_text_length
        with Document() as source, Document() as damaged:
            p = source.new_page()
            q = damaged.new_page()
            prefix = '[1]    '
            left = 40 + get_text_length(prefix)
            for i in range(3):
                y = 80 + 32 * i
                p.insert_text((40, y), f'[{i + 1}]    Author and title')
                p.insert_text((left, y + 13), 'Journal, year.')
                q.insert_text((40, y), f'[{i + 1}]')
            entries = bullet_entries(p)[1]
            self.assertEqual([e['marker_text'] for e in entries], ['[1]', '[2]', '[3]'])
            self.assertEqual([len(e['lines']) for e in entries], [2, 2, 2])
            validate_bullet_rows(p, p, 0)
            with self.assertRaisesRegex(RuntimeError, '正文未与编号对齐'):
                validate_bullet_rows(p, q, 0)

    def test_isolated_line_start_citation_is_not_a_list(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            p = doc.new_page()
            p.insert_text((40, 80), '[17] supports this claim.')
            self.assertFalse(bullet_entries(p)[1])

    def test_consecutive_inline_citations_at_wrapped_line_starts(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            for i, text in enumerate(('One study by Liu et al.', '[73] presented a sensor',
                                      'while another study', '[74] measured its response.')):
                page.insert_text((40, 80 + 14*i), text)
            self.assertFalse(bullet_entries(page)[1])

    def test_adjacent_bibliography_columns_stay_separate(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            for x, first in ((40, 1), (310, 3)):
                for i in range(2):
                    page.insert_text((x, 80 + 24*i), f'[{first+i}]    Author and title')
            entries = bullet_entries(page)[1]
            self.assertEqual([e['marker_text'] for e in entries], ['[1]', '[2]', '[3]', '[4]'])
            self.assertTrue(all(len(e['lines']) == 1 for e in entries))

    def test_right_column_bullets_alongside_prose(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            for y, title in [(100, 'Higher efficiency.'), (124, 'Shorter delivery time.')]:
                page.insert_text((40, y), 'Other column.')
                page.insert_text((250, y), '●', fontname='china-s', fontsize=14)
                page.insert_text((270, y), title)
            page.insert_text((40, 112), 'Separate paragraph.')
            page.insert_text((270, 112), 'Continued on this line.')
            entries = bullet_entries(page)[1]
            self.assertEqual([len(e['lines']) for e in entries], [2, 1])
            self.assertEqual([s['text'] for s in entries[0]['lines'][1]['spans']],
                             ['Continued on this line.'])
            self.assertEqual([[s['text'] for s in e['lines'][0]['spans']] for e in entries],
                             [['●', 'Higher efficiency.'], ['●', 'Shorter delivery time.']])

    def test_detached_numbers_with_outdented_continuation(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            page.insert_text((30, 60), '1.')
            page.insert_text((59, 60), 'First clue')
            page.insert_text((54, 74), 'continued here.')
            page.insert_text((30, 98), '2.')
            page.insert_text((54, 98), 'Next clue.')
            entries = bullet_entries(page, dotted_numbers=True)[1]
            self.assertEqual([(e['marker_text'], len(e['lines'])) for e in entries],
                             [('1.', 2), ('2.', 1)])

    def test_mixed_spacing_after_dotted_contents_leaders(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            page = doc.new_page(width=350)
            page.insert_text((25, 40), 'Contents')
            for i, separator in enumerate(['', ' ', '', ' ', '', ' ']):
                y = 65 + i * 14
                page.insert_text((30, y), f'1.{i + 1}')
                page.insert_text((65, y), 'A title' + '.' * 60 + separator + str(10 + i))
            rows = linked_contents_rows(page)
            self.assertEqual([r['spans'][-1]['text'] for r in rows],
                             [str(n) for n in range(10, 16)])
            validate_structured_page(page, page, 0)

    def test_contents_folios_follow_titles_at_different_positions(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            p = doc.new_page()
            p.insert_text((40, 40), 'Contents')
            p.insert_text((75, 70), 'Preface')
            p.insert_text((120, 70), 'xv')
            for i, title in enumerate(['Overview', 'Cloud computing', 'Resource management']):
                y = 100 + i * 17
                p.insert_text((40, y), f'1.{i+1}')
                p.insert_text((75, y), title)
                from pymupdf import get_text_length
                p.insert_text((85 + get_text_length(title), y), str(10+i))
            rows = linked_contents_rows(p)
            self.assertEqual(len(rows), 4)
            self.assertEqual([len(r['fixed_boxes']) for r in rows], [1, 2, 2, 2])
            validate_structured_page(p, p, 0)
            with Document() as damaged:
                damaged.insert_pdf(doc)
                page = damaged[0]
                page.add_redact_annot(rows[0]['fixed_boxes'][0])
                page.apply_redactions()
                with self.assertRaisesRegex(RuntimeError, '页码'):
                    validate_structured_page(p, page, 0)

    def test_wrapped_figure_caption_keeps_inline_panel_labels(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            page.insert_text((40, 90), 'Figure 2.3   Circuits for (a) motors and')
            page.insert_text((40, 102), '(b) generators with rectifiers.')
            self.assertEqual(bullet_entries(page)[1], [])

    def test_fixed_folio_with_inferred_space(self):
        with Document() as source, Document() as target:
            page = source.new_page()
            page.insert_text((40, 40), 'Contents')
            page.insert_text((500, 40), 'xiii  ')
            for i in range(4):
                y = 80 + i * 20
                page.insert_text((40, y), f'1.{i}')
                page.insert_text((85, y), 'A title')
                page.insert_text((500, y), str(21 + i))
            target.insert_pdf(source)
            copy = target[0]
            stream = copy.get_contents()[1]
            original = target.xref_stream(stream)
            target.update_stream(stream, original.replace(b'<786969692020>', b'<78> -160 <6969692020>'))
            self.assertIn('x iii', copy.get_text())
            validate_structured_page(page, copy, 0)
            target.update_stream(stream, original.replace(b'<786969692020>', b'<7820696969>'))
            with self.assertRaisesRegex(RuntimeError, '页码'):
                validate_structured_page(page, copy, 0)

    def test_phone_number_and_continued_inline_enumeration_are_prose(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            p = doc.new_page()
            p.insert_text((40, 90), '(978) 750-4470, or visit our website.')
            p.insert_text((40, 105), '(ii) sensors, (iii) management, and (iv) integration.')
            self.assertEqual(bullet_entries(p)[1], [])

    def test_parenthesized_variable_in_assignment_is_not_an_item(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            page.insert_text((40, 90), '(j) = longitude')
            page.insert_text((40, 120), '(a) First observation')
            page.insert_text((40, 140), '(b) Second observation')
            entries = bullet_entries(page)[1]
            self.assertEqual([entry['marker_text'] for entry in entries], ['(a)', '(b)'])

    def test_unnumbered_part_heading_is_not_joined_to_a_numbered_entry(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as source:
            p=source.new_page(width=600,height=800)
            p.insert_text((40,40),'Contents',fontsize=18)
            p.insert_text((40,80),'Part One',fontsize=15)
            for i in range(4):
                y=100+i*20
                p.insert_text((40,y),str(i+1),fontsize=10)
                p.insert_text((90,y),'An accounting topic',fontsize=10)
                p.insert_text((520,y),str(20+i),fontsize=10)
            rows=linked_contents_rows(p)
            self.assertEqual(len(rows),4)
            self.assertTrue(all(len(r['lines'])==1 for r in rows))

    def test_chapter_band_and_roman_folio_keep_their_own_cells(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            page = doc.new_page(width=600)
            page.insert_text((40, 40), 'Contents')
            page.insert_text((520, 40), 'ix')
            page.insert_text((40, 80), 'Chapter 6')
            page.insert_text((40, 95), 'Bookkeeping methods')
            page.insert_text((520, 95), '20')
            for i in range(3):
                y = 115 + i * 15
                page.insert_text((40, y), f'6.{i + 1}')
                page.insert_text((90, y), 'Another topic')
                page.insert_text((520, y), str(21 + i))
            rows = linked_contents_rows(page)
            self.assertEqual(rows[0]['fixed_boxes'], [rows[0]['spans'][-1]['bbox']])
            self.assertEqual([[s['text'] for s in r['spans']] for r in rows[1:3]],
                             [['Chapter 6'], ['Bookkeeping methods', '20']])
            validate_structured_page(page, page, 0)
            with Document() as damaged:
                damaged.insert_pdf(doc)
                target = damaged[0]
                target.add_redact_annot(rows[2]['spans'][0]['bbox'])
                target.apply_redactions()
                with self.assertRaisesRegex(RuntimeError, '目录条目'):
                    validate_structured_page(page, target, 0)

    def test_page_reference_merged_into_the_title_font_span(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as source:
            p = source.new_page(width=600,height=800)
            p.insert_text((40,40),'Contents',fontsize=18)
            for i in range(4):
                y=80+i*20
                p.insert_text((40,y),f'2.{i}',fontsize=10)
                p.insert_text((100,y),'Long title'+' '*60+str(120+i),
                              fontname='cour',fontsize=10)
            rows=linked_contents_rows(p)
            self.assertEqual(len(rows),4)
            self.assertEqual([r['spans'][-1]['text'] for r in rows],['120','121','122','123'])
            self.assertTrue(all(r['spans'][-1]['bbox'][0]>500 for r in rows))

    def test_contents_ignores_detached_whitespace_spans_and_running_footer(self):
        from unittest.mock import patch
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as source:
            p = source.new_page()
            p.insert_text((40, 40), 'Contents', fontsize=18)
            for i in range(8):
                y = 80+i*17
                p.insert_text((40,y),f'2.{i}',fontsize=10)
                p.insert_text((90,y),f'Accounting topic {chr(65+i)}',fontsize=10)
                p.insert_text((520,y),str(20+i),fontsize=10)
            p.insert_text((40,810),'Chapter 1',fontsize=8)
            p.insert_text((120,810),'Accounting standards',fontsize=8)
            p.insert_text((520,810),'17',fontsize=8)
            get_text = p.get_text
            fragmented = get_text('dict')
            for block in fragmented['blocks']:
                for line in block.get('lines',[]):
                    last = line['spans'][-1]
                    line['spans'].append({**last, 'text':' '})
            with patch.object(p,'get_text',side_effect=lambda *a,**kw:
                              fragmented if a == ('dict',) else get_text(*a,**kw)):
                self.assertEqual(len(linked_contents_rows(p)),8)

    def test_detached_contents_columns_survive_missing_batch_links(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as source, Document() as target:
            p, q = source.new_page(), target.new_page()
            p.insert_text((40, 40), 'Contents', fontsize=18)
            for i in range(8):
                y = 80 + i * 17
                for page in (p, q):
                    page.insert_text((40, y), f'2.{i}', fontsize=10)
                    page.insert_text((520, y), str(20+i), fontsize=10)
                p.insert_text((90, y), f'An accounting topic {chr(65+i)}', fontsize=10)
                q.insert_text((90, y), '会计主题', fontname='china-s', fontsize=10)
            self.assertEqual(page_list_kind(p), 'linked_contents')
            self.assertEqual(len(linked_contents_rows(p)), 8)
            validate_structured_page(p, q, 0)
            q.add_redact_annot((515, 65, 550, 85))
            q.apply_redactions()
            with self.assertRaisesRegex(RuntimeError, '目录页码'):
                validate_structured_page(p, q, 0)

    def test_contents_row_hints_preserve_a_continuation_at_batch_start(self):
        import json
        import tempfile
        from pathlib import Path
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with tempfile.TemporaryDirectory() as tmp, Document() as source, Document() as batch:
            source.new_page()
            source.new_page()
            source[0].insert_text((40,40),'Contents',fontsize=18)
            p = source[1]
            for i in range(8):
                y = 80+i*17
                p.insert_text((40,y),f'2.{i}.A',fontsize=10)
                p.insert_text((100,y),f'Accounting topic {chr(65+i)}',fontsize=10)
                p.insert_text((520,y),str(20+i),fontsize=10)
            hints = linked_contents_rows(p)
            self.assertEqual(len(hints),8)
            batch.insert_pdf(source,from_page=1,to_page=1)
            path = Path(tmp)/'input.pdf'
            batch.save(path)
            Path(str(path)+'.contents.json').write_text(json.dumps({'0':hints}))
            with Document(path) as reopened:
                self.assertEqual(len(linked_contents_rows(reopened[0])),8)
                validate_structured_page(reopened[0],reopened[0],1)

    def test_link_only_contents_rejects_the_merged_translation(self):
        from pymupdf import LINK_GOTO, Point, Rect
        with Document() as source, Document() as good, Document() as merged:
            p, q, r = source.new_page(), good.new_page(), merged.new_page()
            p.insert_text((40,40), 'Table of Contents', fontsize=18)
            for i in range(6):
                y = 80+i*30
                p.insert_text((40,y),f'Chapter heading {chr(65+i)}',fontsize=12)
                q.insert_text((40,y),'章节标题',fontname='china-s',fontsize=12)
                p.insert_link({'kind':LINK_GOTO,'from':Rect(40,y-14,200,y+3),
                               'page':0,'to':Point(0,0)})
            # Links need to be loaded from the PDF annotation objects.
            p = source.reload_page(p)
            self.assertEqual(page_list_kind(p), 'linked_contents')
            self.assertEqual(entry_groups(['Chapter A','Chapter B'],'linked_contents'),[[0],[1]])
            validate_structured_page(p,q,2)
            r.insert_textbox(Rect(40,65,400,140),'章节标题 '*6,fontname='china-s',fontsize=12)
            with self.assertRaisesRegex(RuntimeError,'目录条目失去逐行结构'):
                validate_structured_page(p,r,2)
            # Normal prose below the same heading must not be split into rows.
            with Document() as prose:
                ordinary = prose.new_page()
                ordinary.insert_text((40,40),'Table of Contents',fontsize=18)
                ordinary.insert_textbox(Rect(40,65,400,300),
                                        'An ordinary paragraph continues across several lines. '*8,fontsize=12)
                self.assertIsNone(page_list_kind(ordinary))

    def test_contents_remains_recognizable_when_batch_drops_outside_links(self):
        from pymupdf import LINK_GOTO, Point, Rect
        with Document() as source, Document() as batch:
            p = source.new_page()
            source.new_page()
            p = source[0]
            p.insert_text((40,40),'Table of Contents',fontsize=18)
            for i in range(6):
                y = 80+i*30
                p.insert_text((40,y),f'Chapter heading {chr(65+i)}',fontsize=12)
                p.insert_link({'kind':LINK_GOTO,'from':Rect(40,y-14,200,y+3),
                               'page':1,'to':Point(0,0)})
            batch.insert_pdf(source,from_page=0,to_page=0)
            self.assertEqual(batch[0].get_links(),[])
            self.assertEqual(page_list_kind(batch[0]),'linked_contents')

    def test_spaced_short_and_unicode_leaders(self):
        for text in ('Preface .  .  .  . 10', 'Preface .... 10', '前言 … … … iv'):
            self.assertIsNotNone(LEADER.search(text))
        self.assertEqual(list_kind(['Title . . . 10'] * 3), 'contents')

    def test_contents_with_indented_rows_in_shared_blocks_and_continuation(self):
        # Real books mix larger section headings and indented entries. PyMuPDF
        # may put adjacent rows in one block, even though they are distinct entries.
        with Document() as source:
            source.new_page()
            source.new_page()
            p, q = source[0], source[1]
            p.insert_text((200, 50), 'Contents', fontsize=20)
            for page in (p, q):
                page.insert_text((60, 100), 'Introduction\nPart One: Basic Strategies',
                                 fontsize=15, lineheight=25/15)
                for i in range(8):
                    page.insert_text((70, 150 + i * 18), f'Strategy {i}: Buy and hold', fontsize=10)
                page.insert_text((60, 300), 'Part Two: Advanced Strategies', fontsize=15)
                page.insert_text((70, 325), 'Strategy nine: Trend following', fontsize=10)
            from unittest.mock import patch
            get_text = p.get_text
            grouped = get_text('dict')
            grouped['blocks'] = [{'lines': [line for block in grouped['blocks']
                                           for line in block.get('lines', [])]}]
            with patch.object(p, 'get_text', side_effect=lambda *a, **kw:
                              grouped if a == ('dict',) else get_text(*a, **kw)):
                self.assertEqual(page_list_kind(p), 'linked_contents')
            self.assertEqual(page_list_kind(p), 'linked_contents')
            self.assertEqual(page_list_kind(q), 'linked_contents')
            validate_structured_page(p, p, 0)
            validate_structured_page(q, q, 1)
            # Closely spaced ordinary prose under a contents heading still fails
            # the row-spacing requirement, even with a short line length.
            q.insert_textbox((60, 350, 300, 550), 'An ordinary paragraph continues here. ' * 10, fontsize=10)
            self.assertIsNone(page_list_kind(q))

    def test_wrapped_titles_and_repeated_page_references(self):
        lines = ['A long chapter title:', 'a subtitle . . . 72',
                 'Introduction . . . 72', 'Questions . . . 105', 'Notes . . . 105']
        self.assertEqual(entry_groups(lines, 'contents'), [[0, 1], [2], [3], [4]])

    def test_index_roman_ranges_and_missing_separator(self):
        for value, expected in [('Gombrich, Ernst vi-vii, viii', 'vi-vii, viii'),
                                ('imagined 48, 53, 103, 171 176, 197', '48, 53, 103, 171 176, 197'),
                                ('museum studies ix-x, 105, 206', 'ix-x, 105, 206')]:
            self.assertEqual(REFERENCE.search(value)[0].strip(), expected)

    def test_scientific_index_preserves_figure_and_table_ranges(self):
        from pdf2zh.kernel.structured_lists import _row_reference
        rows = ['Index', 'A'] + [f'Entry, {140+i}—150, 143f, 218t—219t,'
                                  for i in range(10)]
        self.assertEqual(list_kind(rows), 'index')
        self.assertEqual(_row_reference(rows[-1], 'index')[0].strip(),
                         '149—150, 143f, 218t—219t')

    def test_type3_dash_does_not_move_index_row_into_previous_entries(self):
        from pdf2zh.kernel.structured_lists import index_line_box
        span = dict(text='111—113', size=12, origin=(180, 125), font='Unnamed-T3',
                    bbox=(180, 49, 235, 128))
        row = dict(bbox=(74, 49, 235, 128), dir=(1., 0.), spans=[span])
        left, top, right, bottom = index_line_box(row)
        self.assertEqual((left, right), (74, 235))
        self.assertTrue(114 < top < 117 and 126 < bottom < 129)
        title = dict(text='Stress wave', size=11, origin=(74, 125), font='NotoSerif',
                     bbox=(74, 113, 180, 128))
        mixed = dict(row, spans=[title, span])
        self.assertEqual(index_line_box(mixed), (74, 113, 235, 128))
        adjacent = dict(row, bbox=(74, 129, 235, 141),
                        spans=[dict(span, bbox=(74, 129, 235, 141), origin=(74, 138))])
        self.assertEqual(index_line_box(adjacent), adjacent['bbox'])

    def test_prose_and_bibliography_not_misclassified(self):
        self.assertIsNone(list_kind(['This is a long ordinary paragraph.'] * 20))
        self.assertIsNone(list_kind(['Smith (2024). Title. London: Publisher.'] * 20))
        self.assertIsNone(list_kind(['One observation 1920'] + ['Normal prose.'] * 20))
        self.assertEqual(list_kind(['entry 10, 12-14'] * 10 + ['Index', 'A']), 'index')

    def test_index_parameter_in_numbered_code_listing(self):
        lines = [text for i in range(1, 15) for text in (str(i), 'advance(node);')]
        self.assertIsNone(list_kind([*lines, '* @param', 'index', 'position in the list']))

    def test_style_control_leaks_removed_but_literal_source_preserved(self):
        self.assertEqual(strip_generated_style_tags("x/t</style。从而 u > 0", "x/t. Thus u > 0"),
                         "x/t。从而 u > 0")
        self.assertEqual(strip_generated_style_tags("逐渐<style id='1'>纠缠", 'became entangled'), '逐渐纠缠')
        self.assertEqual(strip_generated_style_tags('<style id="1">文字</style>', 'prose'), '文字')
        literal = "Use <style id='1'> in this example"
        self.assertEqual(strip_generated_style_tags(literal, literal), literal)

    def test_validation_rejects_merged_contents_and_index(self):
        for contents in (True, False):
            with Document() as source, Document() as bad:
                p=source.new_page(width=500,height=700)
                q=bad.new_page(width=500,height=700)
                for i in range(10):
                    text=f'Topic {chr(65+i)} ' + ('. . . . ' if contents else '') + str(20+i)
                    p.insert_text((40,60+i*25),text,fontsize=10)
                q.insert_textbox((40,60,450,650),'Topic 20 Topic 21 Topic 22 Topic 23 Topic 24 Topic 25 Topic 26 Topic 27 Topic 28 Topic 29',fontsize=10)
                validate_structured_page(p,p,0)
                with self.assertRaisesRegex(RuntimeError, '行结构'):
                    validate_structured_page(p,q,0)

    def test_letter_heading_is_not_merged_with_index_entry(self):
        self.assertEqual(entry_groups(['Entry 10', 'B', 'Another 12'], 'index'), [[0],[1],[2]])

    def test_detached_immutable_index_numbers_validate_in_original_rows(self):
        with Document() as source, Document() as translated:
            p, q = source.new_page(), translated.new_page()
            for i in range(10):
                y = 60+i*25
                p.insert_text((40,y), f'A long index subject {20+i}',fontsize=10)
                q.insert_text((40,y), '主题',fontname='china-s',fontsize=10)
                q.insert_text((125,y), str(20+i),fontsize=10)
            validate_structured_page(p,q,0)

    def test_cross_reference_keeps_wrapped_title_separate_from_next_entry(self):
        lines = ['ABC. See alternate title', 'continued here', 'Another entry, 12']
        self.assertEqual(entry_groups(lines, 'index', [40, 60, 40]), [[0, 1], [2]])

    def test_wrapped_index_with_standalone_reference_lines(self):
        lines = ['INDEX', '379', 'L']
        for i in range(12):
            lines.extend(['Long wrapped title', f'{200+i}–{210+i}, 240'])
        self.assertEqual(list_kind(lines), 'index')
        self.assertIsNotNone(REFERENCE.search('232–233, 233'))
        self.assertIsNotNone(REFERENCE.search('Expectations,340'))
        self.assertEqual(entry_groups(lines[3:], 'index'),
                         [[i, i+1] for i in range(0, 24, 2)])

    def test_localized_index_separators_keep_page_references(self):
        with Document() as source, Document() as translated:
            p = source.new_page()
            q = translated.new_page()
            for i in range(10):
                p.insert_text((40, 60 + i * 25), f'Subject heading, 20-22, {30+i}', fontsize=10)
                q.insert_text((40, 60 + i * 25), f'主题 20－22，{30+i}', fontname='china-s', fontsize=10)
            validate_structured_page(p, q, 0)
            with Document() as missing:
                r = missing.new_page()
                for i in range(10):
                    r.insert_text((40, 60 + i * 25), '主题 20－22，99', fontname='china-s', fontsize=10)
                with self.assertRaisesRegex(RuntimeError, '行结构'):
                    validate_structured_page(p, r, 0)

    def test_wrapped_index_references_are_matched_in_their_own_column(self):
        with Document() as source, Document() as translated, Document() as swapped:
            p, q, r = (doc.new_page() for doc in (source, translated, swapped))
            for x, offset, other in ((40, 0, 100), (300, 100, 0)):
                for i in range(8):
                    y = 60 + i * 35
                    p.insert_text((x, y), f'Subject heading, {offset + 20 + i}, 50-52', fontsize=10)
                    for page, start in ((q, offset), (r, other)):
                        page.insert_text((x, y - 10), f'主题，{start + 20 + i}、50－',
                                         fontname='china-s', fontsize=10)
                        page.insert_text((x, y), '52', fontsize=10)
            validate_structured_page(p, q, 0)
            with self.assertRaisesRegex(RuntimeError, '行结构'):
                validate_structured_page(p, r, 0)


class BulletEntriesTests(unittest.TestCase):
    def test_flush_numbered_items_above_bibliographic_footnotes(self):
        from pdf2zh.kernel.structured_lists import _bibliography_rows, bullet_entries

        with Document() as doc:
            page = doc.new_page(width=480, height=680)
            for i in range(12):
                page.insert_text((60, 65 + i * 11), 'Ordinary prose above the list.', fontsize=9)
            for i in range(3):
                y = 220 + i * 38
                page.insert_text((60, y), f'({i + 1}) A numbered paragraph', fontsize=9)
                page.insert_text((60, y + 11), 'continues at the left margin.', fontsize=9)
            for i in range(6):
                page.insert_text((60, 510 + i * 11), f'{17 + i} Smith, Journal (2019), 36.', fontsize=8)

            self.assertEqual(_bibliography_rows(page), [])
            entries = bullet_entries(page)[1]
            self.assertEqual([(entry['marker_text'], len(entry['lines'])) for entry in entries],
                             [('(1)', 2), ('(2)', 2), ('(3)', 2)])

    def test_parenthesized_negative_table_values_are_not_list_markers(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            p=doc.new_page()
            p.insert_text((40,100),'(500)',fontsize=10)
            p.insert_text((80,100),'1,000',fontsize=10)
            self.assertEqual(bullet_entries(p)[1],[])

    def test_numbered_marker_inside_a_font_span_and_wrapped_title(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            page.insert_text((40,100),'(a) First numbered item',fontsize=10)
            page.insert_text((55,112),'continues on another line',fontsize=10)
            page.insert_text((40,124),'(b) Second numbered item',fontsize=10)
            entries=bullet_entries(page)[1]
            self.assertEqual([e['marker_text'] for e in entries],['(a)','(b)'])
            self.assertEqual([len(e['lines']) for e in entries],[2,1])

    def test_nested_items_are_not_parent_continuation_lines(self):
        from pdf2zh.kernel.structured_lists import bullet_entries
        with Document() as doc:
            page = doc.new_page()
            for x,y,title in ((40,100,'Parent list item'),(60,124,'First nested item'),
                              (60,136,'Second nested item')):
                page.insert_text((x,y),'■',fontname='china-s',fontsize=10)
                page.insert_text((x+20,y),title,fontsize=10)
            page.insert_text((60,112),'Hanging continuation of the parent',fontsize=10)
            entries = bullet_entries(page)[1]
            self.assertEqual(len(entries),3)
            self.assertEqual([len(e['lines']) for e in entries],[2,1,1])


class ContinuedContentsGeometryTests(unittest.TestCase):
    def test_reference_stays_valid_when_extraction_joins_it_to_a_chinese_title(self):
        with Document() as source, Document() as translated:
            p=source.new_page(width=600,height=800)
            q=translated.new_page(width=600,height=800)
            for i in range(3):
                y=100+i*30
                for x,text in ((40,f'6.{i}'),(90,'Accounting topic'),(520,str(437+i))):
                    p.insert_text((x,y),text,fontsize=10)
                q.insert_text((40,y),f'6.{i}',fontsize=10)
                q.insert_text((90,y),'账'*42,fontname='china-s',fontsize=10)
                q.insert_text((510,y),'账',fontname='china-s',fontsize=8)
                q.insert_text((520,y),str(437+i),fontsize=10)
            validate_structured_page(p,q,0)

    def test_section_columns_without_a_repeated_contents_heading(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            p=doc.new_page(width=600,height=800)
            for i in range(6):
                for x,text in ((40,f'6.{i}'),(90,f'Accounting topic {i}'),(520,str(437+i))):
                    p.insert_text((x,100+i*20),text,fontsize=10)
            self.assertEqual(len(linked_contents_rows(p)),6)

    def test_question_index_without_a_repeated_heading(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            p=doc.new_page(width=600,height=800)
            for i in range(6):
                p.insert_text((40,100+i*20),f'Question 3-{20+i}: How should this be presented?',fontsize=10)
                p.insert_text((520,100+i*20),str(230+i),fontsize=10)
            self.assertEqual(len(linked_contents_rows(p)),6)

    def test_numbered_financial_table_is_not_a_contents_page(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            p=doc.new_page(width=600,height=800)
            for i in range(6):
                for x,text in ((40,f'1.{i}'),(90,'Cash and investments'),(400,'100'),(520,'200')):
                    p.insert_text((x,100+i*20),text,fontsize=10)
            self.assertEqual(linked_contents_rows(p),[])

    def test_two_column_prose_after_contents(self):
        with Document() as doc:
            doc.new_page(width=550, height=750)
            doc.new_page(width=550, height=750)
            doc[0].insert_text((40, 60), 'Contents')
            page = doc[1]
            page.insert_text((40, 60), 'Acknowledgments')
            for y in range(120, 300, 20):
                page.insert_text((40, y), 'We thank our many colleagues', fontsize=10)
                page.insert_text((285, y), 'for their help with this book.', fontsize=10)
            self.assertIsNone(page_list_kind(page))

    def test_running_contents_link_does_not_turn_next_pages_table_into_contents(self):
        from pdf2zh.kernel.structured_lists import linked_contents_rows
        with Document() as doc:
            doc.new_page()
            doc.new_page()
            previous, current = doc[0], doc[1]
            previous.insert_text((40, 40), 'Concrete specimens', fontsize=10)
            previous.insert_text((450, 40), 'Contents', fontsize=10)
            previous.insert_text((525, 40), '257', fontsize=10)
            for i in range(3):
                y = 100 + i * 20
                for x, text in ((40, f'SE{i + 1}'), (200, '170'), (320, '85'), (480, '50')):
                    current.insert_text((x, y), text, fontsize=10)
            self.assertEqual(linked_contents_rows(current), [])


if __name__ == '__main__':
    unittest.main()
