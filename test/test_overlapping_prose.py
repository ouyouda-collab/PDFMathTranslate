from types import SimpleNamespace as Node
import unittest
from unittest.mock import Mock

from pymupdf import Document
from pdf2zh.kernel.overlapping_prose import _rejoin_split_row, rejoin_prose


class OverlappingProseTests(unittest.TestCase):
    def test_split_ocr_words_rejoin_the_body_below_a_heading(self):
        with Document() as doc:
            source = doc.new_page(width=300, height=200)
            for y, value in [(42, 'Heading'), (55, 'There may come a time when a family decides'),
                             (68, 'to close its office.')]:
                source.insert_text((30, y), value, fontsize=10, render_mode=3)

            def item(chars):
                glyphs = []
                for char in chars:
                    x, t, r, b = char['bbox']
                    box = Node(x=x, x2=r, y=200-b, y2=200-t)
                    glyphs.append(Node(char_unicode=char['c'], visual_bbox=Node(box=box)))
                box = Node(x=glyphs[0].visual_bbox.box.x, x2=glyphs[-1].visual_bbox.box.x2,
                           y=box.y, y2=box.y2)
                return Node(pdf_line=Node(box=box, pdf_character=glyphs))

            rows = [line['spans'][0]['chars'] for b in source.get_text('rawdict')['blocks']
                    for line in b['lines']]
            heading, continuation = item(rows[0]), item(rows[2])
            def paragraph(*items):
                return Node(xobj_id=0, vertical=False, pdf_paragraph_composition=list(items))
            title = paragraph(heading, item(rows[1][:10]))
            middle = paragraph(item(rows[1][10:20]))
            body = paragraph(item(rows[1][20:]), continuation)
            page = Node(pdf_paragraph=[title, middle, body])
            finder = Mock()
            self.assertTrue(_rejoin_split_row(finder, page, source, (0, 200), (70, 59, 100)))
            self.assertEqual(page.pdf_paragraph, [title, body])
            self.assertEqual(title.pdf_paragraph_composition, [heading])
            self.assertEqual(body.pdf_paragraph_composition, [finder.create_line.return_value, continuation])
            chars, = finder.create_line.call_args.args
            self.assertEqual(''.join(c.char_unicode for c in chars), 'There may come a time when a family decides')

    def test_print_offsets_and_out_of_order_fragments(self):
        with Document() as doc:
            source = doc.new_page()
            for y, text in [(100, 'first line'), (126, 'last line'), (113, 'middle line')]:
                source.insert_text((60, y), text, fontsize=10)
            dx, top = -40, 710
            lines = []
            for block in source.get_text('rawdict')['blocks']:
                for line in block['lines']:
                    chars = []
                    for span in line['spans']:
                        for c in span['chars']:
                            l, t, r, b = c['bbox']
                            box = Node(x=l-dx, y=top-b, x2=r-dx, y2=top-t)
                            chars.append(Node(char_unicode=c['c'], visual_bbox=Node(box=box)))
                    lines.append(Node(pdf_line=Node(pdf_character=chars, box=box)))

            def para(items, object_id=0):
                boxes = [c.visual_bbox.box for line in items for c in line.pdf_line.pdf_character]
                box = Node(x=min(b.x for b in boxes), y=min(b.y for b in boxes),
                           x2=max(b.x2 for b in boxes), y2=max(b.y2 for b in boxes))
                return Node(box=box, xobj_id=object_id, unicode='source text', vertical=False,
                            pdf_paragraph_composition=items)

            main = para([lines[0], lines[1]])
            middle = para([lines[2]])
            diagram = para([lines[2]], object_id=1)
            page = Node(page_number=0, pdf_paragraph=[main, diagram, middle])
            finder = Mock()
            finder.create_line.side_effect = lambda chars: ''.join(c.char_unicode for c in chars)
            rejoin_prose(finder, page, [(60, 112, 85)], source, (dx, top))
            self.assertEqual(page.pdf_paragraph, [main, diagram])
            self.assertEqual(main.pdf_paragraph_composition, ['first line', 'middle line', 'last line'])
            finder.update_paragraph_data.assert_called_once_with(main, update_unicode=True)
