"""Rejoin interleaved source paragraphs before formula extraction and translation."""

from itertools import combinations
import logging
import re

from pymupdf import Rect, TEXTFLAGS_RAWDICT, TEXT_PRESERVE_IMAGES


def _printed_lines(finder, paragraphs, source, origin):
    """Keep every IL glyph, using the source text layer for row and symbol order."""
    dx, top = origin
    boxes = [p.box for p in paragraphs]
    clip = Rect(min(b.x for b in boxes) + dx, top - max(b.y2 for b in boxes),
                max(b.x2 for b in boxes) + dx, top - min(b.y for b in boxes))
    raw = source.get_text('rawdict', clip=clip + (-3, -3, 3, 3),
                          flags=TEXTFLAGS_RAWDICT & ~TEXT_PRESERVE_IMAGES)
    rows = []
    for block in raw['blocks']:
        for line in block.get('lines', []):
            if line['dir'] != (1., 0.):
                continue
            chars = [c for span in line['spans'] for c in span['chars']]
            if chars:
                main = max(line['spans'], key=lambda span: len(span['chars']))
                rows.append((main['origin'][1], line['bbox'][0], chars))
    rows.sort(key=lambda row: row[:2])
    positions = []
    by_symbol = {}
    buckets = [[] for _ in rows]
    for row, (_, _, chars) in enumerate(rows):
        for index, char in enumerate(chars):
            l, t, r, b = char['bbox']
            position = (row, index, (l + r) / 2, (t + b) / 2)
            positions.append(position)
            by_symbol.setdefault(char['c'], []).append(position)
    if not positions:
        return []

    for paragraph in paragraphs:
        for item in paragraph.pdf_paragraph_composition:
            for char in item.pdf_line.pdf_character:
                box = char.visual_bbox.box
                x = dx + (box.x + box.x2) / 2
                y = top - (box.y + box.y2) / 2
                # Use source character order for stacked arrows and indices.
                # BabelDOC also inserts spaces with no source counterpart.
                choices = by_symbol.get(char.char_unicode, positions)
                row, index, _, _ = min(choices, key=lambda p: (x - p[2]) ** 2 + (y - p[3]) ** 2)
                buckets[row].append((index, char))
    return [finder.create_line([c for _, c in sorted(bucket, key=lambda pair: pair[0])])
            for bucket in buckets if bucket]


def _rejoin_split_row(finder, page, source, origin, site):
    """Recover one printed OCR prose line divided among nonoverlapping fragments."""
    from pdf2zh.scanned_layout import line_text, text_rows

    dx, top = origin
    left, baseline, right = site
    rows = []
    for line in text_rows(source):
        box = Rect(line['bbox'])
        if (not box.x0 <= (left + right) / 2 <= box.x1
                or abs(box.y1 - baseline) > 1.6 * box.height
                or len(re.findall(r'[A-Za-z]{2,}', line_text(line))) < 5):
            continue
        rows.append((abs(box.y1 - baseline), line))
    for _, line in sorted(rows, key=lambda row: row[0]):
        bounds = Rect(line['bbox'])
        fragments = []
        for paragraph in page.pdf_paragraph:
            items = paragraph.pdf_paragraph_composition
            if paragraph.vertical or not all(item.pdf_line for item in items):
                continue
            for index, item in enumerate(items):
                box = item.pdf_line.box
                if (bounds.x0 - 1 <= dx + box.x <= dx + box.x2 <= bounds.x1 + 1
                        and bounds.y0 + 1 <= top - (box.y + box.y2) / 2 <= bounds.y1 - 1):
                    fragments.append((paragraph, index, item))
        if (len({id(p) for p, _, _ in fragments}) < 2
                or len({p.xobj_id for p, _, _ in fragments}) != 1):
            continue
        chars = sorted((c for _, _, item in fragments for c in item.pdf_line.pdf_character),
                       key=lambda c: c.visual_bbox.box.x)
        # Exact text agreement rules out other columns, math annotations and
        # partial matches. Retain the original glyphs and all neighboring rows.
        if ''.join(''.join(c.char_unicode or '' for c in chars).split()) != ''.join(line_text(line).split()):
            continue
        # Prefer the paragraph that continues below this line. In particular,
        # the first few words may have been attached to the preceding heading.
        anchor, _, first = max(fragments, key=lambda f: (
            len(f[0].pdf_paragraph_composition) - f[1] - 1, f[1], len(f[2].pdf_line.pdf_character)))
        combined = finder.create_line(chars)
        claimed = {id(item) for _, _, item in fragments}
        empty = set()
        for paragraph in {id(p): p for p, _, _ in fragments}.values():
            items = []
            for item in paragraph.pdf_paragraph_composition:
                if paragraph is anchor and item is first:
                    items.append(combined)
                elif id(item) not in claimed:
                    items.append(item)
            paragraph.pdf_paragraph_composition = items
            if items:
                finder.update_paragraph_data(paragraph, update_unicode=True)
            else:
                empty.add(id(paragraph))
        page.pdf_paragraph = [p for p in page.pdf_paragraph if id(p) not in empty]
        finder._set_paragraph_render_order(page)
        return True
    return False


def _nearby_prose_rows(source, site):
    """Recover a single column of consecutive prose lines at a reported collision."""
    from pdf2zh.kernel.structured_lists import _contents_entry
    left, y, right = site
    center = (left + right) / 2
    lines = []
    for block in source.get_text('dict', flags=0)['blocks']:
        for line in block.get('lines', []):
            box = Rect(line['bbox'])
            text = ''.join(s['text'] for s in line['spans'])
            if (line['dir'] == (1., 0.) and box.x0 <= center <= box.x1
                    and len(re.findall(r'[A-Za-z]{2,}', text)) >= 4):
                lines.append((box, line, text))
    lines.sort(key=lambda item: item[0].y0)
    if not lines:
        return []
    i = min(range(len(lines)), key=lambda j: abs((lines[j][0].y0 + lines[j][0].y1) / 2 - y))
    if abs(lines[i][0].y1 - y) > 1.5 * lines[i][0].height:
        return []

    def adjacent(a, b):
        first, second = a[0], b[0]
        return (not re.match(r'^\s*(?:\d+[.)]|[A-Z][.])\s', b[2])
                and abs(first.x0 - second.x0) < 2 * first.height
                and .65 * first.height < second.y0 - first.y0 < 1.5 * first.height
                and min(first.x1, second.x1) - max(first.x0, second.x0) > .7 * min(first.width, second.width))

    start, stop = i, i + 1
    while start and adjacent(lines[start - 1], lines[start]):
        start -= 1
    while stop < len(lines) and adjacent(lines[stop - 1], lines[stop]):
        stop += 1
    if stop - start < 2:
        return []
    entry = _contents_entry([line for _, line, _ in lines[start:stop]])
    # Reject rows interleaved with a separate column, caption or equation.
    region = Rect(entry['bbox'])
    claimed = {tuple(line['bbox']) for line in entry['lines']}
    for block in source.get_text('dict', flags=0)['blocks']:
        for line in block.get('lines', []):
            if tuple(line['bbox']) not in claimed and (Rect(line['bbox']) & region).get_area() > 2:
                return []
    return [dict(entry, fixed_boxes=[])]


def rejoin_prose(finder, page, sites, source, origin):
    """Repair only collisions reported by the translated-page validator.

    PDF draw order can place the middle lines of a paragraph after its last
    line. BabelDOC then typesets both fragments in the same rectangle. Keep
    original glyph objects (including inline formulas) in their printed rows.
    """
    from pdf2zh.scanned_layout import is_ocr_scan

    scanned = is_ocr_scan(source)
    left_offset, top = origin
    for left, baseline, right in sites:
        if scanned and baseline > source.rect.height * .7:
            from pdf2zh.kernel.structured_lists import _contents_entry, _split_source_rows
            # OCR can split a printed footnote into two independent translations.
            # Rejoin its source block before resolving collisions within one row.
            notes = []
            for block in source.get_text('dict', flags=0)['blocks']:
                lines = block.get('lines', [])
                if (len(lines) >= 2 and Rect(block['bbox']).contains(((left + right) / 2, baseline))
                        and re.match(r'^\s*\d{1,3}\s+[A-Za-z]', ''.join(
                            span['text'] for span in lines[0]['spans']))
                        and all(line['dir'] == (1., 0.) for line in lines)):
                    notes.append(dict(_contents_entry(lines), fixed_boxes=[]))
            if len(notes) == 1 and _split_source_rows(finder, page, source, notes):
                continue
        if scanned and _rejoin_split_row(finder, page, source, origin, (left, baseline, right)):
            continue
        if not scanned:
            from pdf2zh.kernel.structured_lists import _split_source_rows
            entries = _nearby_prose_rows(source, (left, baseline, right))
            if entries and _split_source_rows(finder, page, source, entries):
                continue
        y = top - baseline
        left, right = left - left_offset, right - left_offset
        candidates = []
        for paragraph in page.pdf_paragraph:
            rows = [item.pdf_line for item in paragraph.pdf_paragraph_composition]
            box = paragraph.box
            if (not box or not rows or not all(rows) or paragraph.vertical
                    or not re.search(r'[^\W\d_]{2}', paragraph.unicode or '')
                    or min(box.x2, right) <= max(box.x, left)):
                continue
            height = min(row.box.y2 - row.box.y for row in rows)
            if box.y - 2 * height <= y <= box.y2 + 2 * height:
                candidates.append(paragraph)

        for first, second in combinations(candidates, 2):
            a, b = first.box, second.box
            common_width = min(a.x2, b.x2) - max(a.x, b.x)
            if (first.xobj_id != second.xobj_id
                    or min(a.y2, b.y2) <= max(a.y, b.y)
                    or common_width < .5 * min(a.x2 - a.x, b.x2 - b.x)):
                continue
            # Vector arrows and subscripts may have been put in separate
            # paragraphs even when they occur in the middle of one printed row.
            group = [first, second]
            for p in page.pdf_paragraph:
                box = p.box
                if (p is first or p is second or not box or p.vertical
                        or p.xobj_id != first.xobj_id or not p.pdf_paragraph_composition
                        or not all(item.pdf_line for item in p.pdf_paragraph_composition)):
                    continue
                if (min(a.x, b.x) - 1 <= box.x <= box.x2 <= max(a.x2, b.x2) + 1
                        and min(a.y, b.y) - 1 <= box.y <= box.y2 <= max(a.y2, b.y2) + 1):
                    group.append(p)
            merged = _printed_lines(finder, group, source, origin)
            if not merged:
                continue
            first.pdf_paragraph_composition = merged
            finder.update_paragraph_data(first, update_unicode=True)
            logging.getLogger(__name__).info(
                "Rejoined source text on batch page %s at y=%.1f", page.page_number + 1, baseline
            )
            removed = {id(p) for p in group[1:]}
            page.pdf_paragraph = [p for p in page.pdf_paragraph if id(p) not in removed]
            finder._set_paragraph_render_order(page)
            break
