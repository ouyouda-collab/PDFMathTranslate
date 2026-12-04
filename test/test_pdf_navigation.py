import unittest
from pymupdf import Document, LINK_GOTO, Point, Rect
from pdf2zh.pdf_navigation import internal_links, restore_internal_links, set_bookmarks


class NavigationTests(unittest.TestCase):
    def test_bookmark_titles_preserve_nonbreaking_spaces(self):
        with Document() as output:
            output.new_page()
            toc = [[1, 'Chapter 1\u00a0Introduction', 1], [2, '术语', 1]]
            set_bookmarks(output, toc)
            with Document(stream=output.tobytes(), filetype='pdf') as reopened:
                self.assertEqual(reopened.get_toc(), toc)

    def test_reportlab_fit_destination_is_resolved_from_page_xref(self):
        with Document() as source:
            for _ in range(4):
                source.new_page(width=300,height=500)
            source[0].insert_link({'kind': LINK_GOTO, 'from': Rect(20,40,200,60),
                                   'page': 3, 'to': Point(0,0)})
            with Document(stream=source.tobytes(),filetype='pdf') as saved:
                xref=saved[0].get_links()[0]['xref']
                saved.xref_set_key(xref,'A','null')
                saved.xref_set_key(xref,'Dest',f'[{saved[3].xref} 0 R /Fit]')
                with Document(stream=saved.tobytes(),filetype='pdf') as fit:
                    links=list(internal_links(fit,fit[0]))
                    self.assertEqual(len(links),1)
                    self.assertEqual(links[0]['page'],3)

    def test_cross_batch_destinations_and_both_bilingual_halves(self):
        for alternating in (False, True):
            with Document() as source, Document() as mono, Document() as dual:
                for _ in range(4):
                    source.new_page(width=300, height=500)
                    mono.new_page(width=300, height=500)
                source[0].insert_link({'kind': LINK_GOTO, 'from': Rect(20, 40, 200, 60),
                                       'page': 3, 'to': Point(20, 100)})
                # reload so get_links sees the new annotations
                source = Document(stream=source.tobytes(), filetype='pdf')
                for _ in range(8 if alternating else 4):
                    dual.new_page(width=300 if alternating else 600, height=500)
                restore_internal_links(source, mono, dual)
                restore_internal_links(source, mono, dual)  # idempotent
                with Document(stream=mono.tobytes(), filetype='pdf') as m, \
                     Document(stream=dual.tobytes(), filetype='pdf') as d:
                    self.assertEqual(len(m[0].get_links()), 1)
                    self.assertEqual(m[0].get_links()[0]['page'], 3)
                    if alternating:
                        self.assertEqual(d[0].get_links()[0]['page'], 6)
                        self.assertEqual(d[1].get_links()[0]['page'], 7)
                    else:
                        self.assertEqual(len(d[0].get_links()), 2)
                        self.assertEqual(d[0].get_links()[1]['from'].x0, 320)
                        self.assertEqual(d[0].get_links()[1]['to'].x, 320)
