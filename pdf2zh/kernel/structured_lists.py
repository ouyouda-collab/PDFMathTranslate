"""Keep contents, index entries and bullet items independent of model paragraphs.

ReportLab (among others) may paint leaders/page numbers *before* the title.
Reading order must therefore come from geometry on these structured pages.
Use source geometry only for explicit lists and fragmented list introductions;
leave unrelated prose, equations and independent columns in their original order.
"""
import copy
import json
import logging
import os
from pathlib import Path
import re


LEADER = re.compile(r"(?:[.．·…]\s*){3,}(\d+|[ivxlcdm]+)\s*$", re.I)
_FOLIO_TOKEN = r"(?:\d+[bft]?|[ivxlcdm]+)"
_PAGE = _FOLIO_TOKEN + r"(?:[-–—]" + _FOLIO_TOKEN + r")?"
REFERENCE = re.compile(r"(?:^|\s+|(?<=[,，]))" + _PAGE + r"(?:(?:\s*[,，]\s*|\s+)" + _PAGE + r")*\s*$", re.I)
_CROSS_REFERENCE = re.compile(r"(?:^|\.\s+)see(?: also)?\b", re.I)
_CONTENTS_HEADINGS = {'contents', 'tableofcontents', 'inhaltsverzeichnis', '目录', '目次'}
CONTENTS_NUMBER = re.compile(r'\s*\d+(?:\.\d+)*(?:\.[A-Za-z])?\.?\s*')


def _visual_rows(rows):
    """Join separately painted cells on the same baseline, not adjacent entries."""
    result = []
    for row in sorted(rows, key=lambda r: (sum(r['bbox'][1::2]) / 2, r['bbox'][0])):
        spans = [s for s in row['spans'] if s['text'].strip()]
        if not spans:
            continue
        box = row['bbox']
        center = (box[1] + box[3]) / 2
        match = next((r for r in reversed(result)
                      if abs(center - (r['bbox'][1] + r['bbox'][3]) / 2)
                      < .3 * min(box[3] - box[1], r['bbox'][3] - r['bbox'][1])), None)
        if match is None:
            result.append(dict(bbox=box, spans=spans))
        else:
            old = match['bbox']
            match['bbox'] = (min(old[0], box[0]), min(old[1], box[1]),
                             max(old[2], box[2]), max(old[3], box[3]))
            match['spans'].extend(spans)
            match['spans'].sort(key=lambda s: s['bbox'][0])
    return result


def _contents_entry(lines):
    return dict(bbox=(min(r['bbox'][0] for r in lines), lines[0]['bbox'][1],
                      max(r['bbox'][2] for r in lines), lines[-1]['bbox'][3]),
                spans=[s for r in lines for s in r['spans']], lines=lines)


_SECTION_ID = re.compile(r'(?:\d+|[A-Z])(?:\.(?:\d+|[A-Z]))*\.?')
_FOLIO = re.compile(r'(?:\d+|[ivxlcdm]+)', re.I)


def _inline_contents_rows(page, rows):
    """Recognize section, title, folio rows where the folio follows the title."""
    def header(row):
        values = [s['text'].replace('\ufeff', '').strip().casefold() for s in row['spans']]
        return any(v in _CONTENTS_HEADINGS for v in values) and all(
            v in _CONTENTS_HEADINGS or _FOLIO.fullmatch(v) for v in values)

    def terminal(row):
        spans = row['spans']
        folio = spans[-1]['text'].strip()
        return len(spans) >= 2 and (_FOLIO.fullmatch(folio) or re.fullmatch(r'[A-Z]-\d+', folio))

    heading_index = next((i for i, row in enumerate(rows) if header(row)), None)
    if heading_index is None:
        return []
    numbered = [r['spans'] for r in rows if terminal(r) and len(r['spans']) >= 3
                and _SECTION_ID.fullmatch(r['spans'][0]['text'].strip())]
    chapters = [int(s[0]['text'].strip()) for s in numbered if s[0]['text'].strip().isdecimal()]
    sequential = len(chapters) >= 3 and all(b == a + 1 for a, b in zip(chapters, chapters[1:]))
    if not sequential and sum('.' in s[0]['text'] and 0 <= s[-1]['bbox'][0] - s[-2]['bbox'][2] <= 2 * s[-1]['size']
           for s in numbered) < 3:
        return []
    # With identical fonts the extractor may join a short title and folio
    # into one span. Recover the two cells from the actual word positions.
    words = None
    entries, lines = [], []
    for i, row in enumerate(rows):
        if header(row):
            continue
        spans = row['spans']
        # Some books print the current page number above the Contents heading.
        # It has its own baseline and must not become part of the first title.
        if i < heading_index and len(spans) == 1 and _FOLIO.fullmatch(spans[0]['text'].strip()):
            continue
        # A tab-delimited chapter number can share a font span with its title.
        first = spans[0]
        prefix = re.match(r'^\s*(\d+)\t+\s*(\S.*)', first['text'])
        if sequential and prefix:
            if words is None:
                words = page.get_text('words')
            x, y, right, bottom = first['bbox']
            local = sorted((w for w in words if x - 1 <= w[0] < right
                            and abs(w[1] - y) < 1), key=lambda w: w[0])
            if len(local) >= 2 and local[0][4] == prefix[1]:
                spans = [{**first, 'text': prefix[1], 'bbox': local[0][:4]},
                         {**first, 'text': prefix[2], 'bbox': (local[1][0], y, right, bottom)},
                         *spans[1:]]
                row = {**row, 'spans': spans}
        last = spans[-1]
        match = re.fullmatch(r'(.+\S)\s+(\d+|[ivxlcdm]+)\s*', last['text'], re.I)
        if match:
            if words is None:
                words = page.get_text('words')
            x, y, right, bottom = last['bbox']
            local = sorted((w for w in words if x - 1 <= w[0] < right
                            and abs(w[1] - y) < 1), key=lambda w: w[0])
            if (len(local) >= 2 and local[-1][4] == match[2]
                    and abs(local[-1][2] - right) < 1
                    and local[-1][0] - local[-2][2] > .45 * last['size']):
                spans = [*spans[:-1], {**last, 'text':match[1], 'bbox':(x, y, local[-2][2], bottom)},
                         {**last, 'text':match[2], 'bbox':local[-1][:4]}]
                row = {**row, 'spans':spans}
        # Edited volumes print a volume heading and italic contributor lines
        # between numbered entries. Keep each on its own original baseline.
        if not lines and not terminal(row) and (
                re.fullmatch(r'volume\s+(?:\d+|[ivxlcdm]+)', first['text'].strip(), re.I)
                or (entries and all(s.get('flags', 0) & 2 for s in spans)
                    and not _SECTION_ID.fullmatch(first['text'].strip()))):
            entries.append(_contents_entry([row]))
            continue
        if lines and _SECTION_ID.fullmatch(spans[0]['text'].strip()):
            return []  # A new numbered entry began before the previous one ended.
        lines.append(row)
        if terminal(row):
            entry = _contents_entry(lines)
            fixed = [spans[-1]['bbox']]
            first = lines[0]['spans'][0]
            if len(lines[0]['spans']) >= 2 and _SECTION_ID.fullmatch(first['text'].strip()):
                fixed.append(first['bbox'])
            entry['fixed_boxes'] = fixed
            entries.append(entry)
            lines = []
    return [] if lines else entries


def _split_leader_folios(page, leaders):
    from pymupdf import Rect, TEXTFLAGS_DICT, TEXT_PRESERVE_IMAGES

    raw = {tuple(span['origin']): span['chars']
           for block in page.get_text('rawdict', flags=TEXTFLAGS_DICT & ~TEXT_PRESERVE_IMAGES)['blocks']
           for line in block.get('lines', []) for span in line['spans']}
    for row, match in leaders:
        last = row['spans'][-1]
        chars = raw.get(tuple(last['origin']), [])
        if ''.join(c['c'] for c in chars) != last['text']:
            continue
        digits = chars[match.start(1):match.end(1)]
        cell = Rect(digits[0]['bbox'])
        for char in digits[1:]:
            cell |= Rect(char['bbox'])
        x, y, _, bottom = last['bbox']
        row['spans'][-1:] = [
            {**last, 'text': last['text'][:match.start(1)], 'bbox': (x, y, cell.x0, bottom)},
            {**last, 'text': match[1], 'bbox': tuple(cell)}]


def _numbered_contents_columns(lines, width):
    """Locate two printed section-number columns even on offset OCR pages."""
    spans = [s for line in lines for s in line['spans'] if s['text'].strip()]
    if not any(s['text'].strip().casefold() in _CONTENTS_HEADINGS for s in spans):
        return []
    starts = sorted(s['bbox'][0] for s in spans
                    if re.fullmatch(r'\d+(?:\.\d+)+', s['text'].strip()))
    groups = []
    for x in starts:
        if not groups or x - groups[-1][0] > 5:
            groups.append([])
        groups[-1].append(x)
    anchors = [g for g in groups if len(g) >= 3]
    if len(anchors) != 2 or anchors[1][0] - anchors[0][0] < width * .25:
        return []
    gutter = anchors[1][0] - 2
    # A chapter banner can span the entire contents spread. Its title and
    # far-right folio must be assigned to the same paragraph.
    wide = [row for row in _visual_rows(lines)
            if any(s['bbox'][0] < gutter - 4 and s['bbox'][2] > gutter + 4
                   for s in row['spans'])
            and not any(abs(s['bbox'][0] - anchors[1][0]) <= 5
                        and CONTENTS_NUMBER.fullmatch(s['text']) for s in row['spans'])]
    wide_spans = {id(s) for row in wide for s in row['spans']}
    columns = list(wide)
    for right in (False, True):
        rows = _visual_rows([dict(bbox=s['bbox'], spans=[s]) for s in spans
                             if id(s) not in wide_spans and (s['bbox'][0] >= gutter) == right])
        numbered = [r for r in rows if len(r['spans']) >= 3
                    and _SECTION_ID.fullmatch(r['spans'][0]['text'].strip())
                    and r['spans'][-1]['text'].strip().isdecimal()]
        if len(numbered) < 3:
            return []
        if not right:
            # OCR leader spans can extend over the next column's section
            # number. Keep those glyphs available to their own row.
            for row in rows:
                x, y, end, bottom = row['bbox']
                row['bbox'] = (x, y, min(end, gutter - 2), bottom)
        columns.extend(rows)
    for row in columns:
        cells = row['spans']
        row['fixed_boxes'] = [s['bbox'] for i, s in enumerate(cells)
                              if i in (0, len(cells) - 1) and CONTENTS_NUMBER.fullmatch(s['text'])]
    return columns


def _two_column_contents(page, lines):
    """Keep each folio, wrapped title and contributor in its own column."""
    middle = page.rect.width / 2
    entries, folios = [], []
    column_rows = []
    for is_right in (False, True):
        column = [line for line in lines if (line['bbox'][0] >= middle if is_right
                                             else line['bbox'][2] <= middle)]
        column_rows.append(_visual_rows(column))
    leaders = [[(row, match) for row in rows
                if (match := LEADER.search(row['spans'][-1]['text']))]
               for rows in column_rows]
    if all(len(group) >= 3 for group in leaders):
        _split_leader_folios(page, leaders[0] + leaders[1])
    # Chapter-opening directories can share a page with an abstract. Only
    # the rows ending in printed dot leaders and a folio belong to the TOC.
    dotted = []
    for rows in column_rows:
        entries = []
        for i, row in enumerate(rows):
            spans = row['spans']
            if (len(spans) < 2 or not _FOLIO.fullmatch(spans[-1]['text'].strip())
                    or not re.search(r'(?:[.．·…]\s*){3,}$', spans[-2]['text'])):
                continue
            start = i
            while start and not _SECTION_ID.fullmatch(rows[start]['spans'][0]['text'].strip()):
                prior = rows[start - 1]
                if (_FOLIO.fullmatch(prior['spans'][-1]['text'].strip())
                        or not any(abs(s['bbox'][0] - rows[start]['bbox'][0]) < 2
                                   for s in prior['spans'])
                        or rows[start]['bbox'][1] - prior['bbox'][1] > 1.6 * spans[-1]['size']):
                    break
                start -= 1
            entry = _contents_entry(rows[start:i + 1])
            first = entry['spans'][0]
            entry['fixed_boxes'] = [spans[-1]['bbox']]
            if _SECTION_ID.fullmatch(first['text'].strip()):
                entry['fixed_boxes'].append(first['bbox'])
            entries.append(entry)
        dotted.append(entries)
    if all(len(entries) >= 3 for entries in dotted):
        return dotted[0] + dotted[1]
    # A chapter directory may end halfway down one column. The abstract
    # below it and technical figures across the gutter are ordinary content.
    for rows, entries in zip(column_rows, dotted):
        if len(entries) >= 2 and any(
                row['bbox'][1] >= entries[-1]['bbox'][3]
                and ''.join(s['text'] for s in row['spans']).strip().casefold() == 'abstract'
                for row in rows):
            return dotted[0] + dotted[1]
    for rows in column_rows:
        numbered = [i for i, row in enumerate(rows)
                    if len(row['spans']) >= 2 and row['spans'][-1]['text'].strip().isdecimal()
                    and row['spans'][-1]['bbox'][0] - row['spans'][-2]['bbox'][2] > 2
                    and re.search(r'[^\W\d_]', row['spans'][0]['text'])]
        if len(numbered) < 3:
            return []
        first = rows[numbered[0]]
        left, right = first['bbox'][0], first['bbox'][2]
        if right - left < page.rect.width * .25 or any(
                abs(rows[i]['bbox'][0] - left) > 3 or abs(rows[i]['bbox'][2] - right) > 3
                for i in numbered):
            return []
        for j, start in enumerate(numbered):
            row = rows[start]
            cell = row['spans'][-1]
            folios.append(int(cell['text']))
            stop = numbered[j + 1] if j + 1 < len(numbered) else len(rows)
            end = start + 1
            while end < stop and abs(rows[end]['bbox'][0] - left) <= 3 and (
                    rows[end]['bbox'][1] - rows[end - 1]['bbox'][1] < 1.7 * cell['size']):
                end += 1
            entry = _contents_entry(rows[start:end])
            entry['fixed_boxes'] = [cell['bbox']]
            entries.append(entry)
            # Indented author and affiliation lines can share a baseline with
            # a different chapter across the gutter.
            entries.extend(r for r in rows[end:stop] if left - 3 <= r['bbox'][0] < right
                           and r['bbox'][2] <= right + 4
                           and any(re.search(r'[^\W\d_]', s['text']) for s in r['spans']))
    if any(b <= a for a, b in zip(folios, folios[1:])):
        return []
    return entries


def _decimal_contents_rows(page, lines):
    """Recover chapter directories with legal paragraph numbers in both margins."""
    from collections import Counter

    section = re.compile(r'\d+\.\d+')
    dots = re.compile(r'(?:[.．·…]\s*){3,}$')
    joined = re.compile(r'(?:[.．·…]\s*){3,}(\d+\.\d+)\s*$')
    heading = re.compile(r'^\s*(?:[A-Z]|[IVXLCDM]+|\d+)\.\s|^\s*[a-z]\)\s')
    middle = page.rect.width / 2
    columns = [_visual_rows(line for line in lines if line['bbox'][2] <= middle),
               _visual_rows(line for line in lines if line['bbox'][0] >= middle)]
    combined = []
    references = []
    for rows in columns:
        _split_leader_folios(page, [(row, match) for row in rows
                                    if (match := joined.search(row['spans'][-1]['text']))])
        refs = {i: row['spans'][-1] for i, row in enumerate(rows)
                if len(row['spans']) > 1 and section.fullmatch(row['spans'][-1]['text'].strip())
                and dots.search(row['spans'][-2]['text'])}
        if len(refs) < 4:
            return []
        edge, count = Counter(round(span['bbox'][2]) for span in refs.values()).most_common(1)[0]
        if count < len(refs) - 1 or any(abs(span['bbox'][2] - edge) > 3 for span in refs.values()):
            return []
        references.extend(tuple(map(int, span['text'].strip().split('.'))) for span in refs.values())
        start = min(refs)
        if start and rows[start]['bbox'][1] - rows[start - 1]['bbox'][1] <= 1.8 * refs[start]['size']:
            start -= 1
        entry = []
        for i in range(start, max(refs) + 1):
            row = rows[i]
            text = ''.join(span['text'] for span in row['spans']).strip()
            if entry and heading.match(text):
                combined.append(dict(_contents_entry(entry), fixed_boxes=[]))
                entry = []
            entry.append(row)
            if i in refs:
                combined.append(dict(_contents_entry(entry), fixed_boxes=[refs[i]['bbox']]))
                entry = []
    if len({chapter for chapter, _ in references}) != 1 or any(
            before >= after for before, after in zip(references, references[1:])):
        return []
    return combined


def _figure_contents_rows(rows):
    """Keep each figure caption, including continuation lines, with its folio."""
    if not any(s['text'].strip().casefold() == 'list of figures'
               for row in rows[:2] for s in row['spans']):
        return []
    starts = [i for i, row in enumerate(rows)
              if re.match(r'^Fig\.\s*(?:[A-Z]|\d+)\.\d+\b', row['spans'][0]['text'])]
    if len(starts) < 3:
        return []
    entries = []
    for start, end in zip(starts, starts[1:] + [len(rows)]):
        lines = rows[start:end]
        last = lines[-1]['spans']
        if not last[-1]['text'].strip().isdecimal() or not LEADER.search(
                ''.join(s['text'] for s in last)):
            return []
        entry = _contents_entry(lines)
        entry['fixed_boxes'] = [last[-1]['bbox']]
        entries.append(entry)
    return entries


def linked_contents_rows(page):
    """Recognize link-only contents from the source, without guessing from prose."""
    from pymupdf import LINK_GOTO, Rect, TEXTFLAGS_DICT, TEXT_PRESERVE_IMAGES

    # Batch extraction can lose both the previous contents heading and links
    # to destinations outside the batch. The extractor saves original rows.
    if page.parent.name:
        try:
            hints = json.loads(Path(str(page.parent.name) + '.contents.json').read_text())
            if str(page.number) in hints:
                return hints[str(page.number)]
        except (OSError, ValueError, TypeError):
            pass
    blocks = page.get_text('dict')['blocks']
    lines = [line for block in blocks for line in block.get('lines', [])]
    if sum(bool(re.fullmatch(r'\d+\.\d+', line['spans'][-1]['text'].strip()))
           for line in lines if line['spans']) >= 6:
        decimal = _decimal_contents_rows(page, lines)
        if decimal:
            return decimal
    # Cheap prefilter before grouping the two columns independently.
    if (sum(bool(line['spans']) and (line['spans'][-1]['text'].strip().isdecimal()
                                  or bool(LEADER.search(line['spans'][-1]['text'])))
            for line in lines) >= 6 or any(
                s['text'].strip().casefold() == 'abstract' for line in lines for s in line['spans'])):
        columns = _numbered_contents_columns(lines, page.rect.width) or _two_column_contents(page, lines)
        if columns:
            return columns
    rows = _visual_rows(lines)
    figures = _figure_contents_rows(rows)
    if figures:
        return figures
    # A dotted leader and folio can be painted in the same span as the
    # title, with no separating space. Recover the folio's glyph bounds
    # before detecting the numbered rows, including wrapped titles.
    leaders = [(row, match) for row in rows
               if (match := LEADER.search(row['spans'][-1]['text']))]
    if len(leaders) >= 3:
        _split_leader_folios(page, leaders)
        # Keep standalone part headings outside the entry following them.
        # Only adjacent unnumbered continuations share a title cell.
        entries = []
        assigned = set()
        for i, row in enumerate(rows):
            spans = row['spans']
            if (len(spans) < 2 or not _FOLIO.fullmatch(spans[-1]['text'].strip())
                    or not re.search(r'[.．·…]{3,}\s*$', spans[-2]['text'])):
                continue
            start = i
            while start and start - 1 not in assigned:
                first = rows[start]['spans'][0]
                prior = rows[start - 1]
                if (_SECTION_ID.fullmatch(first['text'].strip()) or
                        abs(prior['spans'][-1]['bbox'][0] - first['bbox'][0]) > 2 or
                        first['bbox'][1] - prior['bbox'][1] > 1.6 * first['size']):
                    break
                start -= 1
            entry = _contents_entry(rows[start:i + 1])
            first = entry['spans'][0]
            fixed = [spans[-1]['bbox']]
            if _SECTION_ID.fullmatch(first['text'].strip()):
                fixed.append(first['bbox'])
            entry['fixed_boxes'] = fixed
            entries.append(entry)
            assigned.update(range(start, i + 1))
        if len(entries) == len(leaders):
            return entries
    inline = _inline_contents_rows(page, rows)
    if inline:
        return inline
    def is_heading(row):
        return re.sub(r'\s+', '', ''.join(s['text'] for s in row['spans'])).casefold() in _CONTENTS_HEADINGS
    heading = any(is_heading(row) for row in rows)
    # A contents section may continue onto the next page without repeating
    # its heading. Inspect only the adjacent source page, not arbitrary prose.
    if not heading and page.number > 0:
        previous = page.parent[page.number - 1]
        # A running "Contents" link may be extracted as its own text line
        # even when the chapter title and folio share its baseline.
        blocks = previous.get_text('dict', flags=TEXTFLAGS_DICT & ~TEXT_PRESERVE_IMAGES)['blocks']
        previous_rows = _visual_rows(line for block in blocks for line in block.get('lines', []))
        heading = any(is_heading(row) for row in previous_rows)
    # Some producers use a single font span for both a long title and its
    # right-aligned reference. Recover the reference's actual word geometry.
    words = None
    for row in rows:
        last = row['spans'][-1]
        match = re.fullmatch(r'(.+\S)\s+(\d+)\s*', last['text'])
        if not match or last['bbox'][2] < page.rect.width * .85:
            continue
        if words is None:
            words = page.get_text('words')
        height = last['bbox'][3] - last['bbox'][1]
        reference = next((w for w in words if w[4] == match[2]
                          and w[0] > page.rect.width * .7
                          and abs(w[1] - last['bbox'][1]) < height * .4), None)
        if reference is not None:
            row['spans'][-1:] = [
                {**last, 'text': match[1] + ' ',
                 'bbox': (last['bbox'][0], last['bbox'][1], reference[0], last['bbox'][3])},
                {**last, 'text': match[2], 'bbox': reference[:4]}]
    # Checkpoint extraction drops links to pages outside the batch. A detached
    # right-hand page-number column is still explicit contents evidence.
    numbered = [row for row in rows if len(row['spans']) > 1
                and row['bbox'][1] < page.rect.height * .92
                and re.fullmatch(r'\s*(?:\d+|[ivxlcdm]+)\s*', row['spans'][-1]['text'], re.I)
                and row['spans'][-1]['bbox'][0] > page.rect.width * .7
                and any(re.search(r'[^\W\d_]', s['text']) for s in row['spans'][:-1])]
    if not heading:
        sections = [row['spans'][0]['text'] for row in numbered
                    if CONTENTS_NUMBER.fullmatch(row['spans'][0]['text'])
                    and not any(CONTENTS_NUMBER.fullmatch(s['text']) for s in row['spans'][1:-1])]
        questions = sum(any(re.match(r'Question\s+\d+-\d+\s*:', s['text']) for s in row['spans'])
                        for row in rows)
        if len(numbered) < 3 or ((len(sections) < 3 or sum('.' in s for s in sections) < 2)
                                 and questions < 3):
            return []
    if len(numbered) >= 3:
        entries = []
        previous = -1
        for terminal in numbered:
            end = next(i for i, row in enumerate(rows) if row is terminal)
            start = end
            # A folio on the first line of a hanging title leaves its
            # indented continuation between two numbered rows.
            if previous >= 0 and previous + 1 < end:
                anchor = rows[previous]
                while previous + 1 < end:
                    extra = rows[previous + 1]
                    if (extra['bbox'][0] <= max(anchor['bbox'][0], terminal['bbox'][0]) + 4
                            or extra['bbox'][1] - rows[previous]['bbox'][1]
                            > 1.6 * anchor['spans'][0]['size']):
                        break
                    prior = entries[-1]
                    folio = anchor['spans'][-1]
                    expanded = _contents_entry([*prior['lines'], extra])
                    expanded['fixed_boxes'] = prior.get('fixed_boxes', [
                        s['bbox'] for s in prior['spans']
                        if s is folio or CONTENTS_NUMBER.fullmatch(s['text'])])
                    entries[-1] = expanded
                    previous += 1
            while start > previous + 1:
                if CONTENTS_NUMBER.fullmatch(rows[start]['spans'][0]['text']):
                    break
                before, after = rows[start-1], rows[start]
                size = max(s['size'] for s in before['spans'])
                if (is_heading(before) or not any(re.search(r'[^\W\d_]', s['text']) for s in before['spans'])
                        or after['bbox'][1] - before['bbox'][1] > 1.6 * size):
                    break
                start -= 1
            # A chapter label can occupy its own colored band immediately
            # above the title. Keep its text and style on that baseline.
            for i in range(start, end):
                label = ''.join(s['text'] for s in rows[i]['spans']).strip()
                if re.fullmatch(r'chapter\s+(?:\d+|[ivxlcdm]+)', label, re.I):
                    if start < i:
                        entries.append(_contents_entry(rows[start:i]))
                    entries.append(_contents_entry([rows[i]]))
                    start = i + 1
            entry = _contents_entry(rows[start:end+1])
            folio = terminal['spans'][-1]
            if not folio['text'].strip().isdecimal():
                # The default fixed cells cover decimal numbers only.
                entry['fixed_boxes'] = [s['bbox'] for s in entry['spans']
                                        if s is folio or CONTENTS_NUMBER.fullmatch(s['text'])]
            entries.append(entry)
            previous = end
        # A question can continue onto the next sheet, with its reference on
        # that sheet. Keep the unfinished first half in its source position.
        tail = [r for r in rows[previous+1:] if r['bbox'][1] < page.rect.height * .92]
        if tail and re.fullmatch(r'Question\s+\d+-\d+\s*:?', tail[0]['spans'][0]['text'].strip()):
            lines = [tail[0]]
            for r in tail[1:]:
                last = lines[-1]
                if (r['bbox'][1] - last['bbox'][1] > 1.8 * max(s['size'] for s in last['spans'])
                        or r['bbox'][0] < tail[0]['bbox'][0] + 3):
                    break
                lines.append(r)
            entries.append(_contents_entry(lines))
        return entries
    links = [link['from'] for link in page.get_links() if link['kind'] == LINK_GOTO]
    entries = []
    for row in rows:
        box = Rect(row['bbox'])
        center = (box.y0 + box.y1) / 2
        if any(link.y0 <= center <= link.y1 and link.intersects(box) for link in links):
            entries.append(row)
    if len(entries) < 3:
        # Extracting a checkpoint batch removes links whose destination pages
        # are outside that batch. Short, generously spaced source rows still
        # distinguish this TOC from prose. PDF blocks can contain a section
        # heading and its adjacent entry; block boundaries are not row boundaries.
        body = [row for row in rows if not is_heading(row)]
        if len(body) < 3:
            return []
        # Visual rows can join two independent columns of prose. A repeated
        # gutter through the page center contradicts this single-list fallback.
        middle = page.rect.width / 2
        split_rows = sum(any(
            left['bbox'][2] < middle < right['bbox'][0]
            and right['bbox'][0] - left['bbox'][2] > 1.5 * left['size']
            for left, right in zip(row['spans'], row['spans'][1:])
        ) for row in body)
        if split_rows >= 3 and split_rows * 2 >= len(body):
            return []
        entries = sorted(body, key=lambda row: (row['bbox'][1], row['bbox'][0]))
        left = min(row['bbox'][0] for row in entries)
        if any(len(''.join(s['text'] for s in row['spans'])) > 120
               or row['bbox'][0] - left > 2 * max(s['size'] for s in row['spans'])
               for row in entries):
            return []
        if any(next_row['bbox'][1] - row['bbox'][1] < 1.4 * max(s['size'] for s in row['spans'])
               or next_row['bbox'][1] - row['bbox'][3] < .25 * max(s['size'] for s in row['spans'])
               for row, next_row in zip(entries, entries[1:])):
            return []
    return sorted(entries, key=lambda row: (row['bbox'][1], row['bbox'][0]))


def _layout_origin(source):
    # BabelDOC removes print boxes before paragraph discovery, so its
    # unrotated glyph coordinates are in the original raw PDF space.
    if source.rotation:
        return 0, source.rect.height
    matrix = source.transformation_matrix
    return matrix.e, matrix.f


def detached_index_rows(page):
    """Pair separately drawn labels and references in the source column."""
    rows = []
    all_lines = []
    for block in page.get_text('dict')['blocks']:
        lines = block.get('lines', [])
        all_lines.extend(lines)
        texts = [''.join(s['text'] for s in line['spans']).strip() for line in lines]
        i = 1
        while i < len(lines):
            title, ref = lines[i - 1], lines[i]
            left, right = title['bbox'], ref['bbox']
            size = max(s['size'] for s in title['spans'])
            if (not REFERENCE.fullmatch(texts[i].rstrip(','))
                    or not re.search(r'[^\W\d_]', texts[i - 1])
                    or texts[i - 1].casefold() in ('index', '索引')
                    or abs(left[1] - right[1]) > size * .3
                    or not -1 <= right[0] - left[2] <= 2 * size):
                i += 1
                continue
            titles = [title]
            # A hanging indent on the final label line follows a wrapped title.
            if i >= 2:
                prev = lines[i - 2]['bbox']
                if (0 < left[1] - prev[1] < 1.6 * size
                        and 2 < left[0] - prev[0] < 2 * size
                        and not REFERENCE.fullmatch(texts[i - 2].rstrip(','))):
                    titles.insert(0, lines[i - 2])
            refs = [ref]
            while (texts[i].endswith(',') and i + 1 < len(lines)
                   and REFERENCE.fullmatch(texts[i + 1].rstrip(','))
                   and 0 < lines[i + 1]['bbox'][1] - lines[i]['bbox'][1] < 1.6 * size
                   and abs(lines[i + 1]['bbox'][0] - left[0]) < 2 * size):
                i += 1
                refs.append(lines[i])
            entry = _contents_entry(titles + refs)
            entry['lines'] = titles
            entry['fixed_boxes'] = [r['bbox'] for r in refs]
            rows.append(entry)
            i += 1
    if len(rows) < 3:
        return []
    # A long title can push its entire page list to the following line.
    # Separate those lines from any paragraph spanning the two columns.
    assigned = {tuple(s['bbox']) for row in rows for s in row['spans']}
    for line in all_lines:
        if all(tuple(s['bbox']) in assigned for s in line['spans']):
            continue
        text = ''.join(s['text'] for s in line['spans']).strip()
        if not text or text.casefold() in ('index', '索引'):
            continue
        entry = _contents_entry([line])
        if REFERENCE.fullmatch(text.rstrip(',')):
            entry['fixed_boxes'] = [s['bbox'] for s in line['spans']]
        rows.append(entry)
    return rows


def _split_source_rows(finder, page, source, rows):
    """Rebuild complete entries across upstream paragraph boundaries."""
    from babeldoc.format.pdf.document_il.midend.paragraph_finder import generate_base58_id
    if not rows:
        return False
    left_offset, top = _layout_origin(source)
    buckets = [[] for row in rows]
    templates = {}
    retained = []
    for paragraph in page.pdf_paragraph:
        if any(not c.pdf_line for c in paragraph.pdf_paragraph_composition):
            retained.append(paragraph)
            continue
        remaining = []
        for comp in paragraph.pdf_paragraph_composition:
            chars = []
            for char in comp.pdf_line.pdf_character:
                box = char.visual_bbox.box
                x, y = left_offset + (box.x + box.x2) / 2, top - (box.y + box.y2) / 2
                candidates = [i for i, row in enumerate(rows)
                              if row['bbox'][0] - 2 <= x <= row['bbox'][2] + 2
                              and row['bbox'][1] <= y <= row['bbox'][3]]
                if not candidates:
                    chars.append(char)
                    continue
                index = candidates[0]
                if len(candidates) > 1:
                    # A tall inline formula can extend the previous row's
                    # envelope over the next title and its page number.
                    def span_distance(i):
                        boxes = (span['bbox'] for span in rows[i]['spans'])
                        return min(max(left - x, 0, x - right) ** 2 + (y - (upper + lower) / 2) ** 2
                                   for left, upper, right, lower in boxes)
                    index = min(candidates, key=span_distance)
                buckets[index].append(char)
                templates.setdefault(index, paragraph)
            if chars:
                remaining.append(finder.create_line(chars))
        if remaining:
            paragraph.pdf_paragraph_composition = remaining
            finder.update_paragraph_data(paragraph, update_unicode=True)
            retained.append(paragraph)
    for i, chars in enumerate(buckets):
        if not chars:
            continue
        row = rows[i]
        fixed_boxes = row.get('fixed_boxes')
        if fixed_boxes is None:
            fixed_boxes = [s['bbox'] for s in row['spans']
                           if CONTENTS_NUMBER.fullmatch(s['text'])]
        title_boxes = [s['bbox'] for s in row['spans'] if s['bbox'] not in fixed_boxes]
        source_lines = row.get('lines', [row])
        title_lines = [[] for _ in source_lines]
        for char in chars:
            x = left_offset + (char.visual_bbox.box.x + char.visual_bbox.box.x2) / 2
            y = top - (char.visual_bbox.box.y + char.visual_bbox.box.y2) / 2
            def inside(b):
                return b[0] - .1 <= x <= b[2] + .1 and b[1] <= y <= b[3]
            if (any(inside(b) for b in fixed_boxes)
                    or (not (char.char_unicode or '').strip()
                        and not any(inside(b) for b in title_boxes))):
                page.pdf_character.append(char)
            else:
                line = min(range(len(source_lines)), key=lambda n:
                           abs(y - (source_lines[n]['bbox'][1] + source_lines[n]['bbox'][3]) / 2))
                title_lines[line].append(char)
        if not any(title_lines):
            continue
        new = copy.copy(templates[i])
        new.debug_id = generate_base58_id()
        # The source row already sets the title column. An inherited prose
        # indent would shift a wrapped contents entry away from that column.
        new.first_line_indent = False
        new.pdf_paragraph_composition = [finder.create_line(sorted(title, key=lambda c: c.visual_bbox.box.x))
                                         for title in title_lines if title]
        finder.update_paragraph_data(new, update_unicode=True)
        # Reserve the whole title column. Short English titles can expand in
        # Chinese, but must never grow into neighbouring rows or page numbers.
        right = [b[0] - left_offset for b in fixed_boxes if b[0] - left_offset > new.box.x2]
        if right:
            new.box.x2 = min(right) - (1 if 'fixed_boxes' in row else 6)
            # A short code identifier can dominate the translated line height.
            # Keep mixed-font titles on the printed folio's baseline.
            spans = [s for s in row['spans'] if s['bbox'] not in fixed_boxes]
            folio = row['spans'][-1]
            if (len(source_lines) == 1 and folio['bbox'] in fixed_boxes
                    and folio['text'].strip().isdecimal()
                    and len({s.get('font') for s in spans if s.get('font')}) > 1
                    and all(abs(s['origin'][1] - folio['origin'][1]) < .2 * s['size']
                            for s in spans)):
                anchors = vars(finder.translation_config).setdefault('_contents_baselines', {})
                anchors[new.debug_id] = top - folio['origin'][1]
        retained.append(new)
    page.pdf_paragraph = retained
    finder._set_paragraph_render_order(page)
    logging.getLogger(__name__).info('Rebuilt %s source rows on page %s (%s assigned glyphs)',
                                     len(rows), page.page_number, sum(map(len, buckets)))
    return True


def page_list_kind(page):
    return 'linked_contents' if linked_contents_rows(page) else list_kind(page.get_text().splitlines())


def list_kind(texts):
    texts = [t.strip() for t in texts if t.strip()]
    if sum(bool(LEADER.search(t)) for t in texts) >= 3:
        return "contents"
    # Require a page dominated by short, numbered entries, not an isolated
    # citation/year in prose. Letter headings and running headers are allowed.
    # Wrapped entries and separate page-number lines are common in indexes.
    # An explicit running heading lets us recognize these sparser pages too.
    # A code listing can draw the parameter name "index" on its own
    # text line after @param. Its numbered code lines are not page references.
    has_heading = any(t.casefold() in ('index', '索引')
                      and not (i and texts[i - 1].endswith('@param'))
                      for i, t in enumerate(texts))
    entries = sum(bool(REFERENCE.search(t.rstrip(',，') if has_heading else t)) for t in texts)
    if entries >= 8 and entries / max(1, len(texts)) >= (.4 if has_heading else .65):
        return "index"
    return None


def has_inline_index_entries(texts):
    return sum(bool(text[:match.start()].strip()) for text in texts
               if (match := REFERENCE.search(text))) >= 3


def _row_reference(text, kind):
    if kind == 'contents':
        return LEADER.search(text)
    # A printed page list may continue after a comma or half of a range.
    # Trim only for matching; the separator stays with its source glyphs.
    return REFERENCE.search(text.rstrip().rstrip(',，-–—').rstrip())


def entry_groups(texts, kind, left_edges=None):
    """Return line-index groups; keep wrapped titles with their final line."""
    if kind == 'linked_contents':
        return [[i] for i in range(len(texts))]
    groups, pending = [], []
    cross_reference = False
    for i, text in enumerate(texts):
        # Cross-references have no page number. A hanging indent can continue
        # them, but the next entry starts back at the cross-reference margin.
        if cross_reference and left_edges[i] <= left_edges[pending[0]] + 2:
            groups.append(pending)
            pending = []
            cross_reference = False
        heading = (kind == "index" and re.fullmatch(r"[A-Z]", text.strip())) or (
            kind == "contents" and text.strip().lower() in ("contents", "目录"))
        if heading:
            if pending:
                groups.append(pending)
                pending = []
            groups.append([i])
            cross_reference = False
            continue
        pending.append(i)
        terminal = _row_reference(text, kind)
        see = kind == "index" and _CROSS_REFERENCE.search(text.strip())
        if terminal or (see and left_edges is None):
            groups.append(pending)
            pending = []
            cross_reference = False
        elif see:
            cross_reference = True
    if pending:
        groups.append(pending)
    return groups


def index_line_box(line):
    """Use the text baseline when a Type 3 glyph inflates the extracted row."""
    box = line['bbox']
    if line.get('dir') != (1., 0.) or not line['spans']:
        return box
    top, bottom = float('inf'), float('-inf')
    for span in line['spans']:
        upper, lower = span['bbox'][1::2]
        size, baseline = span['size'], span['origin'][1]
        if (span['font'] == 'Unnamed-T3' and size > 0
                and max(baseline - upper, lower - baseline) > 2 * size):
            upper, lower = baseline - .8 * size, baseline + .2 * size
        top, bottom = min(top, upper), max(bottom, lower)
    return (box[0], top, box[2], bottom)


def restore_source_lines(finder, paragraph, source):
    """Undo dense-row clustering before any x sorting can interleave glyphs.

    Font bounding boxes can be taller than the index's baseline spacing.
    The upstream clustering then treats several printed rows as one line.
    Use the original PDF's line geometry to assign each glyph exactly once.
    """
    rows = [line for block in source.get_text('dict')['blocks']
            for line in block.get('lines', [])]
    boxes = [index_line_box(row) for row in rows]
    left_offset, top = _layout_origin(source)
    buckets = [[] for _ in rows]
    for composition in paragraph.pdf_paragraph_composition:
        for char in composition.pdf_line.pdf_character:
            box = char.visual_bbox.box
            x = left_offset + (box.x + box.x2) / 2
            y = top - (box.y + box.y2) / 2
            def distance(i):
                left, top, right, bottom = boxes[i]
                dx = max(left - x, 0, x - right)
                return dx * dx + (y - (top + bottom) / 2) ** 2
            index = min(range(len(rows)), key=distance)
            buckets[index].append(char)
    restored = []
    source_text = {}
    for row, chars in zip(rows, buckets):
        if not chars:
            continue
        chars.sort(key=lambda c: c.visual_bbox.box.x)
        composition = finder.create_line(chars)
        restored.append(composition)
        # TeX often positions adjacent words without painting space glyphs.
        # Use the extracted word breaks only for a complete matching row.
        text = ''.join(span['text'] for span in row['spans'])
        painted = ''.join(c.char_unicode or '' for c in chars)
        if ''.join(text.split()) == ''.join(painted.split()):
            source_text[id(composition)] = text
    paragraph.pdf_paragraph_composition = restored
    return source_text


_BULLETS = frozenset('•▪◦‣⁃●■\uf0a7\uf0b7')
_ENUMERATION = re.compile(r'\((?:[a-zA-Z]|[ivxlcdm]{2,5}|\d{1,3})\)')
_CITATION_LABEL = re.compile(r'\[\d{1,4}\]')
_CITATION_PREFIX = re.compile(r'^\s*(' + _CITATION_LABEL.pattern + r')(?=\s|$)')


def _is_list_marker(text):
    text = text.strip()
    return text in _BULLETS or bool(_ENUMERATION.fullmatch(text))


def _body_size(spans):
    # OCR can give a full stop a larger font box than the words around it.
    words = [s['size'] for s in spans if any(c.isalnum() for c in s['text'])]
    return max(words) if words else max(s['size'] for s in spans)


def _graphical_definitions(source, rows):
    """Identify symbol definitions whose bullets are painted paths instead of text."""
    candidates = []
    for i, row in enumerate(rows):
        spans = row['spans']
        value = ''.join(s['text'] for s in spans)
        if re.match(r'^[^=]{1,30}=\s*[^=]*[A-Za-z]{2}', value):
            candidates.append((i, spans[0], max(spans, key=lambda s: len(s['text']))))
    if len(candidates) < 2:
        return {}
    dots = [d['rect'] for d in source.get_drawings()
            if d.get('fill') is not None and 1 < d['rect'].height < 8
            and abs(d['rect'].width - d['rect'].height) < .5
            and sum(item[0] == 'c' for item in d['items']) >= 3]
    if len(dots) < 2:
        return {}
    words = source.get_text('words')
    matches = {}
    for i, first, main in candidates:
        x, y = first['bbox'][0], main['origin'][1]
        size = main['size']
        dot = next((r for r in dots if 0 < x - r.x1 < 1.6 * size
                    and abs((r.y0 + r.y1) / 2 - (y - .3 * size)) < .45 * size), None)
        equals = next((w for w in words if w[4] == '=' and x < w[0] < x + 6 * size
                       and abs(w[1] - main['bbox'][1]) < .6 * size), None)
        if dot is not None and equals is not None:
            matches[i] = (dot, equals[2])
    return {i: (dot, end) for i, (dot, end) in matches.items()
            if any(j != i and abs(dot.x0 - other.x0) < 2 for j, (other, _) in matches.items())}


def bullet_entries(source, *, dotted_numbers=False):
    """Find bullet/numbered rows and their hanging-indent continuations."""
    lines = []
    caption_continuations = set()
    inline_dots = set()
    for block in source.get_text('dict')['blocks']:
        block_lines = block.get('lines', [])
        if not block_lines:
            continue
        first_line = ''.join(span['text'] for span in block_lines[0]['spans'])
        caption = re.match(r'^\s*(?:fig(?:ure)?\.?|table)\s+\d', first_line, re.I)
        inline_enumeration = False
        for line in block_lines:
            # Row grouping below uses horizontal baselines and left indents.
            # A degree sign in a sideways table is not a detached bullet.
            if line.get('dir', (1, 0))[0] < .99:
                continue
            # A wrapped caption may start a printed line with (b) or (c)
            # after an inline (a). That marker belongs in the translated prose.
            if caption:
                text = ''.join(span['text'] for span in line['spans']).strip()
                if inline_enumeration and _ENUMERATION.match(text):
                    caption_continuations.add(tuple(line['spans'][0]['origin']))
                inline_enumeration |= any(match.start() > 0 for match in _ENUMERATION.finditer(text))
            # OCR may encode a multiplication dot as a tiny square in an
            # equation. Remember its inline position before splitting columns.
            previous_span = None
            for cell in line['spans']:
                if not cell['text'].strip():
                    continue
                if (caption and previous_span and _ENUMERATION.fullmatch(cell['text'].strip())
                        and cell['bbox'][0] - previous_span['bbox'][2] < .25 * cell['size']):
                    caption_continuations.add(tuple(cell['origin']))
                if previous_span and cell['text'].strip() in _BULLETS:
                    gap = cell['bbox'][0] - previous_span['bbox'][2]
                    size = cell['size']
                    narrow_square = (cell['text'].strip() == '■'
                                     and cell['bbox'][2] - cell['bbox'][0] < .25 * size)
                    if ((size < .55 * previous_span['size'] and 0 <= gap <= 3 * size)
                            or (narrow_square and 0 <= gap <= 4 * size)):
                        inline_dots.add(tuple(cell['origin']))
                previous_span = cell
            # Symbol fonts and math subscripts can have metric boxes several
            # lines tall. Use the prose baseline to find the physical row.
            span = max(line['spans'], key=lambda s: len(s['text'].strip()))
            y, size = span['origin'][1], span['size']
            left, _, right, _ = line['bbox']
            lines.append({**line, 'bbox': (left, y - size, right, y + .2 * size)})
    rows = _visual_rows(lines)
    # A list and its hanging-indent continuations may share baselines with
    # another column. A detached bullet after a gutter locates that boundary.
    gutters = sorted({span['bbox'][0] for row in rows
                      for before, span in zip(row['spans'], row['spans'][1:])
                      if (span['text'].strip() in _BULLETS or _CITATION_PREFIX.match(span['text']))
                      and tuple(span['origin']) not in inline_dots
                      and span['bbox'][0] - before['bbox'][2] > 2 * span['size']})
    # A figure can leave empty space across from the marker itself, with
    # its caption sharing only the continuation lines of a right-column item.
    for row in rows:
        spans = row['spans']
        x = spans[0]['bbox'][0]
        if (len(spans) >= 2 and spans[0]['text'].strip() in _BULLETS
                and .4 * source.rect.width < x < .65 * source.rect.width
                and any(line['bbox'][0] < x - .25 * source.rect.width
                        and line['bbox'][2] < x for line in lines)
                and not any(abs(existing - x) < 2 for existing in gutters)):
            gutters.append(x)
    # A left-column bullet can also share its baseline with right-column
    # prose. Detect the repeated margin of long printed lines across a gutter.
    if not gutters and any(row['spans'][0]['text'].strip() in _BULLETS
                           and row['bbox'][0] < .35 * source.rect.width for row in rows):
        from collections import Counter
        margins = Counter(round(line['bbox'][0]) for line in lines
                          if .43 * source.rect.width < line['bbox'][0] < .6 * source.rect.width
                          and line['bbox'][2] - line['bbox'][0] > .25 * source.rect.width)
        for margin, count in margins.most_common(1):
            if count >= 3 and sum(line['bbox'][0] < .25 * source.rect.width
                                  and margin - 35 < line['bbox'][2] < margin - 3
                                  for line in lines) >= 3:
                gutters.append(margin)
    gutters.sort()
    if gutters:
        columns = [[] for _ in range(len(gutters) + 1)]
        # A two-column inset can appear below full-width prose. OCR assigns
        # separate spans to individual words, even in one continuous line.
        span_columns = {}
        for line in lines:
            previous = None
            for span in line['spans']:
                if (previous is None or span['bbox'][0] - previous['bbox'][2] > span['size']
                        or _is_list_marker(span['text']) or _CITATION_PREFIX.match(span['text'])):
                    column = sum(span['bbox'][0] >= x - 1 for x in gutters)
                span_columns[id(span)] = column
                previous = span
        for row in rows:
            groups = {}
            for span in row['spans']:
                groups.setdefault(span_columns[id(span)], []).append(span)
            for column, cells in groups.items():
                columns[column].append(dict(spans=cells, bbox=(
                    min(s['bbox'][0] for s in cells), row['bbox'][1],
                    max(s['bbox'][2] for s in cells), row['bbox'][3])))
        rows = [row for column in columns for row in column]
    words = None
    citations = {}
    for i, row in enumerate(rows):
        first = row['spans'][0]
        # A tab between the reference number and author is often painted
        # inside one font span. Use word positions to recover the two cells.
        label = _CITATION_PREFIX.match(first['text'])
        if label:
            if words is None:
                words = source.get_text('words')
            baseline = first['bbox'][1]
            local = sorted((w for w in words
                            if w[4].strip() and abs(w[1] - baseline) < .4 * first['size']
                            and row['bbox'][0] - 1 <= w[0] <= row['bbox'][2]),
                           key=lambda w: w[0])
            if len(local) >= 2 and local[0][4] == label[1]:
                marker, body = local[:2]
                # Consecutive inline citations can land at the left margin
                # when prose wraps. Look for a gutter or a hanging indent.
                following = rows[i + 1] if i + 1 < len(rows) else None
                hanging = (following is not None
                           and 0 < following['bbox'][1] - row['bbox'][1] < 2 * first['size']
                           and abs(following['bbox'][0] - body[0]) <= 2)
                if body[0] - marker[2] < .5 * first['size'] and not hanging:
                    continue
                spans = [s for s in row['spans'] if s['bbox'][2] > body[0] + .1]
                if spans:
                    citations[i] = (int(label[1][1:-1]), marker[2], body[0])
                    title = spans[0]
                    row['spans'] = [{**first, 'text': label[1], 'bbox': marker[:4]},
                                    {**title, 'text': _CITATION_PREFIX.sub('', title['text']).lstrip(),
                                     'bbox': (body[0], *title['bbox'][1:])}, *spans[1:]]
            continue
        match = re.match(r'^\s*(' + _ENUMERATION.pattern + r')\s+(\S.*)', first['text'])
        if not match and dotted_numbers:
            # Some references share one span with their printed number.
            # Consecutive labels in the same gutter are checked below.
            match = re.match(r'^\s*(\d{1,3}\.)\s+(\S.*)', first['text'])
        if not match:
            continue
        if (re.match(r'\(\d{3}\)\s*\d{3}[-‐‑–]\d{4}', first['text'].lstrip())
                or re.search(r'[,;]\s*' + _ENUMERATION.pattern + r'\s+\w', match[2])):
            continue
        if words is None:
            words = source.get_text('words')
        height = first['bbox'][3] - first['bbox'][1]
        nearby = [w for w in words if abs(w[1] - first['bbox'][1]) < height * .3
                  and first['bbox'][0] - 1 <= w[0] <= first['bbox'][2]]
        marker = next((w for w in nearby if w[4] == match[1]), None)
        titles = [w for w in nearby if marker and w[0] >= marker[2]]
        if marker and titles:
            left = min(w[0] for w in titles)
            row['spans'][0:1] = [{**first, 'text':match[1], 'bbox':marker[:4]},
                {**first, 'text':match[2], 'bbox':(left,first['bbox'][1],first['bbox'][2],first['bbox'][3])}]
    # A detached "1." is ambiguous on its own. Consecutive numbers in
    # the same gutter identify a printed numbered list.
    numbered_rows = set()
    # Require consecutive reference labels in a common gutter. A citation
    # that happens to start a line of ordinary prose is not a list marker.
    previous = {}
    for i, (number, right, left) in citations.items():
        prior = previous.get(number - 1)
        if prior and abs(prior[1] - left) <= 3 and abs(prior[2] - right) <= 6:
            numbered_rows.update((prior[0], i))
        previous[number] = (i, left, right)
    if dotted_numbers:
        previous = None
        for i, row in enumerate(rows):
            first = row['spans'][0]
            match = re.fullmatch(r'(\d{1,3})\.', first['text'].strip())
            if match and len(row['spans']) > 1:
                number, x = int(match[1]), first['bbox'][0]
                if previous and number == previous[1] + 1 and abs(x - previous[2]) < 3:
                    numbered_rows.update((previous[0], i))
                previous = i, number, x
        # Dense footnotes may be discovered as one large paragraph enclosing
        # several separate lists. Recover consecutively numbered notes in
        # their own lower-page gutter before extracting the nested list items.
        notes = []
        for i, row in enumerate(rows):
            spans = row['spans']
            label = spans[0]
            if (len(spans) < 2 or row['bbox'][1] < .45 * source.rect.height
                    or not re.fullmatch(r'\d{1,3}', label['text'].strip())
                    or spans[1]['bbox'][0] - label['bbox'][2] < 1.5 * label['size']
                    or not any(re.search(r'[A-Za-z]{2}', s['text']) for s in spans[1:])):
                continue
            number = int(label['text'].strip())
            if notes and (number != notes[-1][1] + 1
                          or abs(label['bbox'][0] - notes[-1][2]) > 2
                          or abs(spans[1]['bbox'][0] - notes[-1][3]) > 2):
                notes = []
            notes.append((i, number, label['bbox'][0], spans[1]['bbox'][0]))
            if len(notes) >= 3:
                numbered_rows.update(note[0] for note in notes[-3:])
    graphical = _graphical_definitions(source, rows)
    for i, (dot, _) in graphical.items():
        row = rows[i]
        marker = {**row['spans'][0], 'text': '•', 'bbox': tuple(dot)}
        row['spans'] = [marker, *row['spans']]
        row['bbox'] = (dot.x0, *row['bbox'][1:])
    flush_numbered_rows = set()
    previous = None
    for i, row in enumerate(rows):
        marker = row['spans'][0]
        match = re.fullmatch(r'\((\d{1,3})\)', marker['text'].strip())
        if match and len(row['spans']) > 1:
            number, left = int(match[1]), marker['bbox'][0]
            if previous and number == previous[1] + 1 and abs(left - previous[2]) <= 2:
                flush_numbered_rows.update((previous[0], i))
            previous = i, number, left
    entries = []
    for i, row in enumerate(rows):
        spans = row['spans']
        if (tuple(spans[0]['origin']) in inline_dots
                or tuple(spans[0]['origin']) in caption_continuations
                or len(spans) < 2 or not (i in numbered_rows or _is_list_marker(spans[0]['text']))
                or (_ENUMERATION.fullmatch(spans[0]['text'].strip())
                    and spans[1]['text'].lstrip().startswith(('=', '＝')))
                or any(_is_list_marker(s['text']) for s in spans[1:])
                or not any(re.search(r'[^\W\d_]', s['text']) for s in spans[1:])):
            continue
        # OCR often assigns the bullet a larger font than its wrapped prose.
        size = _body_size(spans[1:])
        # Do not combine independent columns painted at the same baseline.
        if any(b['bbox'][0] - a['bbox'][2] > 4 * size for a, b in zip(spans, spans[1:])):
            # A justified line ending in a split word can space its few
            # words very widely. The continuation belongs to the same item.
            next_row = rows[i + 1] if i + 1 < len(rows) else None
            if not (next_row and spans[-1]['text'].rstrip().endswith(('-', '‐'))
                    and 0 < next_row['bbox'][1] - row['bbox'][1] <= 1.6 * size
                    and abs(next_row['bbox'][0] - spans[1]['bbox'][0]) <= 2
                    and re.match(r'[a-z]', next_row['spans'][0]['text'].lstrip())):
                continue
        lines = [row]
        left = spans[1]['bbox'][0]
        for j, following in enumerate(rows[i+1:], i+1):
            if following['bbox'][1] - lines[-1]['bbox'][1] > size * 1.6:
                break
            # Staggered baselines interleave independent columns in y order.
            if (following['bbox'][0] > row['bbox'][2] + size
                    or following['bbox'][2] < row['bbox'][0] - size):
                continue
            next_left = following['bbox'][0]
            flush = i in flush_numbered_rows and abs(next_left - spans[0]['bbox'][0]) <= 2
            if (_is_list_marker(following['spans'][0]['text']) or j in numbered_rows
                    or (not flush and (
                        next_left < (spans[0]['bbox'][2] if i in numbered_rows else left - 2)
                        or abs(next_left - left) > size))
                    or not 0 < following['bbox'][1] - lines[-1]['bbox'][1] <= size * 1.6
                    or abs(_body_size(following['spans']) - size) > max(1, .16 * size)):
                break
            lines.append(following)
        entry = dict(lines=lines, marker=spans[0]['bbox'],
                     marker_text=spans[0]['text'].strip(), index=i)
        if i in flush_numbered_rows and len(lines) >= 3:
            # Legal texts can print a paragraph reference in the right-hand
            # gutter on the same baseline as the start of a numbered item.
            body_right = max(line['bbox'][2] for line in lines[1:])
            margin = [s for s in spans if s['bbox'][0] > body_right + .5 * size]
            label = ''.join(s['text'] for s in margin).strip()
            if re.fullmatch(r'\d+\.\d+', label):
                entry['margin'] = (margin[0]['bbox'][0], row['bbox'][1],
                                   margin[-1]['bbox'][2], row['bbox'][3])
                entry['margin_text'] = label
        entries.append(entry)
        if i in graphical:
            entries[-1]['formula_end'] = graphical[i][1]
    return rows, entries


def _repair_bullet_lists(finder, page, source):
    """Keep each list item separate, and repair fragmented introductions."""
    from babeldoc.format.pdf.document_il.midend.paragraph_finder import generate_base58_id
    rows, entries = bullet_entries(source, dotted_numbers=True)
    if not entries:
        return
    glyphs = [(p, c) for p in page.pdf_paragraph
              if all(comp.pdf_line for comp in p.pdf_paragraph_composition)
              for comp in p.pdf_paragraph_composition for c in comp.pdf_line.pdf_character]

    left_offset, top = _layout_origin(source)

    def inside(char, row):
        box = char.visual_bbox.box
        x, y = left_offset + (box.x + box.x2) / 2, top - (box.y + box.y2) / 2
        b = row['bbox']
        return b[0] - 1 <= x <= b[2] + 1 and b[1] <= y <= b[3]

    # A layout model sometimes invents table columns in the sentence that
    # introduces a list. Restore that sentence only when a printed row was
    # actually divided between paragraphs, without reflowing unrelated prose.
    introductions = []
    for entry in entries:
        start = entry['index']
        margin = rows[start]['bbox'][0]
        size = max(s['size'] for s in rows[start]['spans'])
        preceding = []
        for j in range(start - 1, max(-1, start - 9), -1):
            row = rows[j]
            after = rows[j+1]
            if (abs(row['bbox'][0] - margin) > 2
                    or _is_list_marker(row['spans'][0]['text'])
                    or not 0 < after['bbox'][1] - row['bbox'][1] <= size * 1.6
                    or abs(max(s['size'] for s in row['spans']) - size) > 1):
                break
            preceding.insert(0, row)
        if preceding and any(len({id(p) for p, c in glyphs if inside(c, row)}) > 1
                             for row in preceding):
            introductions.append(dict(lines=preceding, marker=None))
    # Explanations between numbered steps may all belong to one model
    # paragraph. Keep each explanation below the instruction it describes.
    explanations = []
    source_words = None
    for item, following in zip(entries, entries[1:]):
        if not re.fullmatch(r'\d+\.', item['marker_text']):
            continue
        if following['marker_text'] != f"{int(item['marker_text'][:-1]) + 1}.":
            continue
        first = item['lines'][0]['spans'][1]
        # A tab after the number can leave leading whitespace in the
        # title span. Wrapped lines give the actual text column.
        margin = (item['lines'][-1]['bbox'][0] if len(item['lines']) > 1
                  else first['bbox'][0])
        if len(item['lines']) == 1 and first['text'][:1].isspace():
            if source_words is None:
                source_words = source.get_text('words')
            margin = min((w[0] for w in source_words
                          if abs(w[1] - first['bbox'][1]) < 1
                          and first['bbox'][0] - .1 <= w[0] < first['bbox'][2]),
                         default=margin)
        start = item['index'] + len(item['lines'])
        notes = rows[start:following['index']]
        if (notes and abs(item['marker'][0] - following['marker'][0]) <= 2
                and all(abs(row['bbox'][0] - margin) <= 2
                        for row in notes)
                and all(0 < b['bbox'][1] - a['bbox'][1] <= 2.5 * first['size']
                        for a, b in zip([item['lines'][-1], *notes],
                                        [*notes, following['lines'][0]]))):
            explanations.append(dict(lines=notes, marker=None))
    entries += explanations
    entries += introductions
    assigned, templates = [[] for _ in entries], {}
    claimed = set()
    for p, char in glyphs:
        match = next((i for i, entry in enumerate(entries)
                      if any(inside(char, row) for row in entry['lines'])), None)
        if match is not None:
            assigned[match].append(char)
            templates.setdefault(match, p)
            claimed.add(id(char))
    retained = []
    for p in page.pdf_paragraph:
        if any(not comp.pdf_line for comp in p.pdf_paragraph_composition):
            retained.append(p)
            continue
        remaining = [[c for c in comp.pdf_line.pdf_character if id(c) not in claimed]
                     for comp in p.pdf_paragraph_composition]
        if any(remaining):
            if any(id(c) in claimed for comp in p.pdf_paragraph_composition for c in comp.pdf_line.pdf_character):
                p.pdf_paragraph_composition = [finder.create_line(chars) for chars in remaining if chars]
                finder.update_paragraph_data(p, update_unicode=True)
            retained.append(p)
    for i, chars in enumerate(assigned):
        if not chars:
            continue
        entry = entries[i]
        lines = [[] for _ in entry['lines']]
        for char in chars:
            box = char.visual_bbox.box
            title_left = entry['lines'][0]['spans'][1]['bbox'][0] if entry['marker'] else None
            if entry.get('formula_end') and left_offset + (box.x + box.x2) / 2 <= entry['formula_end'] + .1:
                page.pdf_character.append(char)
                continue
            if entry.get('margin') and inside(char, dict(bbox=entry['margin'])):
                page.pdf_character.append(char)
                continue
            if entry['marker'] and (inside(char, dict(bbox=entry['marker']))
                                    or (inside(char, entry['lines'][0])
                                        and left_offset + (box.x + box.x2) / 2 < title_left - .1)):
                page.pdf_character.append(char)
                continue
            y = top - (box.y + box.y2) / 2
            line = min(range(len(lines)), key=lambda j:
                       abs(y - sum(entry['lines'][j]['bbox'][1::2]) / 2))
            lines[line].append(char)
        if not any(lines):
            continue
        new = copy.copy(templates[i])
        new.debug_id = generate_base58_id()
        new.pdf_paragraph_composition = [finder.create_line(sorted(chars, key=lambda c: c.visual_bbox.box.x))
                                         for chars in lines if chars]
        finder.update_paragraph_data(new, update_unicode=True)
        retained.append(new)
    page.pdf_paragraph = retained
    finder._set_paragraph_render_order(page)
    logging.getLogger(__name__).info('Rebuilt %s bullet items on page %s (%s assigned glyphs)',
                                     len(entries) - len(introductions), page.page_number, len(claimed))


def _bibliography_rows(source, *, bare=False):
    """Keep numbered citations together on single-column bibliography pages."""
    from pymupdf import Rect
    lines = sorted((line for block in source.get_text('dict', flags=0)['blocks']
                    for line in block.get('lines', [])), key=lambda line: (line['bbox'][1], line['bbox'][0]))
    entries, numbers, starts = [], [], []
    first_numbered_line = None
    for line in lines:
        value = ''.join(span['text'] for span in line['spans']).strip()
        marker = None if bare else re.match(r'^(\d+)\.\s+\S', value)
        start = line['bbox'][0]
        if bare:
            # Some publishers print a bare, right-aligned number before
            # the surname. Use the number's right edge across 99 -> 100.
            marker = re.match(r'^(\d+)\s+(?:\(a\)\s+)?[^\d\s,][^,]{0,30},', value)
            if marker:
                label = next((w for w in source.get_text('words', clip=Rect(line['bbox']) + (-1, -1, 1, 1))
                              if w[4] == marker[1] and abs(w[0] - start) < 1), None)
                if label:
                    start = label[2]
                else:
                    marker = None
        if marker:
            if first_numbered_line is None:
                first_numbered_line = line
            entries.append([])
            numbers.append(int(marker[1]))
            starts.append(start)
        if not entries or (not numbers and entries[-1] and
                (line['bbox'][1] <= entries[-1][-1]['bbox'][1] + 1 or
                 line['bbox'][1] - entries[-1][-1]['bbox'][3] > line['spans'][0]['size'])):
            entries.append([])
        entries[-1].append(line)
    if (len(numbers) < 5 or numbers != list(range(numbers[0], numbers[0] + len(numbers)))
            or max(starts) - min(starts) > 4
            or sum(bool(re.search(r'\((?:18|19|20)\d{2}[a-z]?\)', ''.join(
                s['text'] for line in entry for s in line['spans']))) for entry in entries) < len(numbers) * .7):
        # A dotted number can start a title continuation inside a bare-number
        # bibliography. Test each numbering convention independently.
        return [] if bare else _bibliography_rows(source, bare=True)
    if bare and first_numbered_line['bbox'][1] > .55 * source.rect.height:
        above = first_numbered_line['bbox'][1]
        if sum(line['bbox'][3] < above for line in lines) >= 12:
            # A run of numbered footnotes beneath body text is not a
            # bibliography. Keep the body eligible for its own list repair.
            return []
    return [dict(_contents_entry(entry), fixed_boxes=[]) for entry in entries]


def split_list_paragraphs(finder, page, source_kind=None, source=None):
    """Run after BabelDOC's paragraph discovery, before formula extraction."""
    from babeldoc.format.pdf.document_il.midend.paragraph_finder import generate_base58_id

    if source is not None:
        _repair_bullet_lists(finder, page, source)
    lines = [c.pdf_line for p in page.pdf_paragraph
             for c in p.pdf_paragraph_composition if c.pdf_line]
    # Sort only a temporary view to classify the page. This does not mutate
    # non-list pages, whose drawing order can be significant.
    def line_text(line):
        return "".join(c.char_unicode or "" for c in sorted(
            line.pdf_character, key=lambda c: c.visual_bbox.box.x))
    kind = source_kind or list_kind([line_text(line) for line in lines])
    if not kind:
        return
    if source is not None:
        if kind == 'linked_contents' and _split_source_rows(finder, page, source, linked_contents_rows(source)):
            return
        if (kind == 'index' and not has_inline_index_entries(source.get_text().splitlines())
                and _split_source_rows(finder, page, source, detached_index_rows(source))):
            return
    result = []
    for paragraph in page.pdf_paragraph:
        compositions = paragraph.pdf_paragraph_composition
        if not compositions or any(not c.pdf_line for c in compositions):
            result.append(paragraph)
            continue
        source_text = {}
        if kind in ('index', 'linked_contents') and source is not None:
            source_text = restore_source_lines(finder, paragraph, source)
            compositions = paragraph.pdf_paragraph_composition
        compositions = sorted(compositions, key=lambda c: -c.pdf_line.box.y2)
        for composition in compositions:
            composition.pdf_line.pdf_character.sort(key=lambda c: c.visual_bbox.box.x)
        texts = [source_text.get(id(c), line_text(c.pdf_line)) for c in compositions]
        # A standalone heading/header must remain a standalone paragraph.
        left_edges = [c.pdf_line.box.x for c in compositions]
        for group in entry_groups(texts, kind, left_edges):
            new = copy.copy(paragraph)
            new.debug_id = generate_base58_id()
            new.pdf_paragraph_composition = [copy.deepcopy(compositions[i]) for i in group]
            if kind in ("contents", "index"):
                # Page references are immutable layout, not translatable text.
                last = new.pdf_paragraph_composition[-1].pdf_line
                row_text = texts[group[-1]]
                match = _row_reference(row_text, kind)
                if match:
                    boundary = match.start()
                    # A subject ending in a single capital C/D/I etc. is
                    # not a Roman page reference before an Arabic page list.
                    if kind == 'index' and re.match(r'\s*[IVXLCDM],?\s+\d', match[0]):
                        boundary += re.search(r'\d', match[0]).start()
                    boundary = len(''.join(row_text[:boundary].split()))
                    chars, offset, title, fixed = last.pdf_character, 0, [], []
                    for char in chars:
                        (fixed if offset >= boundary else title).append(char)
                        offset += len(''.join((char.char_unicode or '').split()))
                    if title:
                        last.pdf_character = title
                        finder.update_line_data(last)
                        page.pdf_character.extend(fixed)
                        if kind == 'index' and fixed and len(group) == 1:
                            edge = min(c.visual_bbox.box.x for c in fixed)
                            if edge > last.box.x + 2:
                                limits = vars(finder.translation_config).setdefault('_index_title_edges', {})
                                limits[new.debug_id] = edge - 1
                    elif kind == 'index':
                        # Number-only continuation lines have no translatable
                        # glyphs. Keep them fixed even in a separate paragraph.
                        page.pdf_character.extend(fixed)
                        new.pdf_paragraph_composition.pop()
                        if not new.pdf_paragraph_composition:
                            continue
            finder.update_paragraph_data(new, update_unicode=True)
            result.append(new)
    page.pdf_paragraph = result
    finder._set_paragraph_render_order(page)


def install():
    from babeldoc.format.pdf.document_il.midend.paragraph_finder import ParagraphFinder
    from pymupdf import Document

    original = ParagraphFinder.process_page
    if getattr(original, "_pdf2zh_lists", False):
        return
    original_process = ParagraphFinder.process
    original_backgrounds = ParagraphFinder.add_text_fill_background
    repair_sites = json.loads(os.environ.get("PDF2ZH_PROSE_REPAIR_SITES", "{}"))

    def add_text_fill_background(self, page):
        start = len(page.pdf_rectangle)
        original_backgrounds(self, page)
        source = getattr(self, "_pdf2zh_list_source", None)
        if source is not None and 0 <= page.page_number < len(source):
            from pdf2zh.kernel.ocr_background import protect_vector_art
            sheet = source[page.page_number]
            protect_vector_art(sheet, page.pdf_paragraph, page.pdf_rectangle[start:], _layout_origin(sheet))

    def process(self, document):
        with Document(self.translation_config.input_file) as source:
            self._pdf2zh_list_source = source
            try:
                return original_process(self, document)
            finally:
                del self._pdf2zh_list_source

    def process_page(self, page):
        source = getattr(self, "_pdf2zh_list_source", None)
        source_page = (source[page.page_number] if source is not None
                       and 0 <= page.page_number < len(source) else None)
        # Facing-page PDFs can contain a second running head completely off
        # the sheet. Keep its original glyphs outside the translation input.
        fixed = []
        if (source_page is not None and not source_page.rotation
                and source_page.cropbox == source_page.mediabox
                and source_page.mediabox.x0 == 0):
            visible = []
            width, height = source_page.rect.width, source_page.rect.height
            # Printers often draw the folio before the running title, even on
            # right-hand pages. Paragraph discovery can join them in draw
            # order, translating "241" as part of the section or statute.
            folios = [w[:4] for w in source_page.get_text("words")
                      if w[3] < height * .065 and re.fullmatch(r'\d+|[IVXLCDM]+', w[4])
                      and (w[2] < width * .075 or w[0] > width * .925)]
            from pdf2zh.code_blocks import code_rectangles
            code_boxes = code_rectangles(source_page)
            for char in page.pdf_character:
                box = char.visual_bbox.box if char.visual_bbox else char.box
                outside = (box and (box.x2 < -2 or box.x > source_page.rect.width + 2)
                           and char.xobj_id in (None, 0, -1))
                protected = False
                if box and (folios or code_boxes) and char.xobj_id in (None, 0, -1):
                    x, y = (box.x + box.x2) / 2, height - (box.y + box.y2) / 2
                    protected = (any(l <= x <= r and t <= y <= b for l,t,r,b in folios)
                                 or any(rect.contains((x, y)) for rect in code_boxes))
                (fixed if outside or protected else visible).append(char)
            if fixed:
                page.pdf_character = visible
        original(self, page)
        page.pdf_character.extend(fixed)
        source_kind = None
        if source is not None and 0 <= page.page_number < len(source):
            # BabelDOC's line discovery can alter the number of lines with
            # page references. Recognize index pages from the original PDF.
            source_page = source[page.page_number]
            texts = source_page.get_text().splitlines()
            kind = page_list_kind(source_page)
            if kind == 'linked_contents' or (kind == "index" and (
                    has_inline_index_entries(texts) or detached_index_rows(source_page))):
                source_kind = kind
        bibliography = _bibliography_rows(source_page) if source_page is not None else []
        if bibliography:
            _split_source_rows(self, page, source_page, bibliography)
        else:
            split_list_paragraphs(self, page, source_kind, source_page)
        sites = repair_sites.get(str(page.page_number))
        if sites and source_page is not None:
            from pdf2zh.kernel.overlapping_prose import rejoin_prose
            rejoin_prose(self, page, sites, source_page, _layout_origin(source_page))

    process_page._pdf2zh_lists = True
    ParagraphFinder.add_text_fill_background = add_text_fill_background
    ParagraphFinder.process_page = process_page
    ParagraphFinder.process = process
