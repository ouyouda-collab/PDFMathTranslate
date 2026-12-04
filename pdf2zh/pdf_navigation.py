"""Restore internal links after batch assembly, when all destinations exist."""
import re
from pymupdf import LINK_GOTO, LINK_NAMED, Point, Rect


def set_bookmarks(document, toc):
    document.set_toc(toc)
    for (_, title, _), (_, saved_title, _, destination) in zip(toc, document.get_toc(simple=False)):
        if saved_title != title:
            # Some PyMuPDF versions write Latin-1 bytes for PDFDocEncoding.
            # Use a Unicode PDF string when that changes a title.
            encoded = title.encode('utf-16-be').hex()
            document.xref_set_key(destination['xref'], 'Title', f'<feff{encoded}>')


def internal_links(document, page, page_xrefs=None, named_destinations=None):
    """Resolve PDF destination names and direct /Fit destination arrays.

    Use the PDF's actual destination object, never guess that a named string
    such as '9' is a zero- or one-based page index.
    """
    page_xrefs = page_xrefs or {p.xref: p.number for p in document}
    for link in page.get_links():
        if link['kind'] == LINK_GOTO and isinstance(link.get('page'), int):
            if 0 <= link['page'] < len(document):
                yield link
        elif link['kind'] == LINK_NAMED and link.get('xref'):
            if name := link.get('nameddest'):
                if named_destinations is None:
                    named_destinations = document.resolve_names()
                destination = named_destinations.get(name, {})
                target = destination.get('page', -1)
                if 0 <= target < len(document):
                    point = Point(0, 0)
                    if 'to' in destination:
                        point = Point(destination['to']) * document[target].transformation_matrix
                    yield {**link, 'kind': LINK_GOTO, 'page': target, 'to': point,
                           'zoom': destination.get('zoom', 0)}
                    continue
            for key in ('Dest', 'A/D'):
                kind, value = document.xref_get_key(link['xref'], key)
                match = re.match(r'\[\s*(\d+)\s+0\s+R\b', value) if kind == 'array' else None
                if match and int(match[1]) in page_xrefs:
                    yield {**link, 'kind': LINK_GOTO,
                           'page': page_xrefs[int(match[1])], 'to': Point(0, 0)}
                    break


def restore_internal_links(source, mono, dual):
    if len(source) != len(mono) or len(dual) not in (len(source), 2 * len(source)):
        raise ValueError("Cannot restore navigation on mismatched documents")
    alternating = len(dual) == 2 * len(source)
    page_xrefs = {p.xref: p.number for p in source}
    named_destinations = source.resolve_names()
    for number, source_page in enumerate(source):
        links = list(internal_links(source, source_page, page_xrefs, named_destinations))
        if not links:
            continue
        targets = [(mono[number], 0, 1, 0)]
        if alternating:
            targets += [(dual[number * 2], 0, 2, 0), (dual[number * 2 + 1], 0, 2, 1)]
        else:
            targets += [(dual[number], 0, 1, 0), (dual[number], source_page.rect.width, 1, 0)]
        cleared = set()
        for page, offset, multiplier, parity in targets:
            key = (id(page.parent), page.number)
            if key not in cleared:
                for link in internal_links(page.parent, page):
                    page.delete_link(link)
                cleared.add(key)
            for link in links:
                rect = Rect(link['from']) + (offset, 0, offset, 0)
                destination = Point(link.get('to', (0, 0)))
                if offset:
                    destination.x += source[link['page']].rect.width
                page.insert_link({'kind': LINK_GOTO, 'from': rect,
                                  'page': link['page'] * multiplier + parity,
                                  'to': destination, 'zoom': link.get('zoom', 0)})
