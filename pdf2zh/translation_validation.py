"""Reject readable PDFs that contain source prose instead of a translation."""
from collections import Counter
import math
import re

from pymupdf import Document, INFINITE_RECT, Rect, TEXTFLAGS_DICT, TEXTFLAGS_TEXT, TEXT_INHIBIT_SPACES, TEXT_PRESERVE_IMAGES

from pdf2zh.book_reference import REFERENCE_ECHO
from pdf2zh.kernel.placeholder_guard import STYLE_TAG
from pdf2zh.scanned_layout import ProseOverlap, chart_frames, is_ocr_scan, validate_scan_panel, validate_scanned_page
from pdf2zh.kernel.structured_lists import (_BULLETS, _CITATION_LABEL, CONTENTS_NUMBER, LEADER, REFERENCE, bullet_entries, has_inline_index_entries,
                                          index_line_box, linked_contents_rows, page_list_kind)


_INDEX_SEPARATORS = str.maketrans({'，': ',', '、': ',', '－': '-', '–': '-', '—': '-', '\x03': ' '})


def _lines(page, kind=None):
    return [("".join(span['text'] for span in line['spans']),
             index_line_box(line) if kind == 'index' else line['bbox'])
            for block in page.get_text('dict')['blocks']
            for line in block.get('lines', [])]


def _index_reference(text):
    text = re.sub(r'(?<=[\u3400-\u9fff])(?=\d)', ' ', text)
    match = REFERENCE.search(text.rstrip().rstrip(','))
    if match:
        return re.sub(r'\s*([,-])\s*', r'\1', ' '.join(match[0].lower().split()))
    return None


def _index_reference_near(reference, box, target):
    height = box[3] - box[1]
    # A translated entry can move its reference up or down by one line.
    # Compare nearby lines in the same column, including a wrapped range.
    nearby = sorted(
        (rect[1], value) for value, rect in target
        if box[0] - max(34, 2 * height) < rect[0] < box[2] + 4
        and abs(rect[1] - box[1]) < 1.5 * height
    )
    if any(_index_reference(value) == reference for _, value in nearby):
        return True
    return any(
        0 < next_y - y < 1.5 * height and value.endswith((',', '-'))
        and _index_reference(value + next_value) == reference
        for (y, value), (next_y, next_value) in zip(nearby, nearby[1:])
    )


def validate_structured_page(source, translated, number):
    kind = page_list_kind(source)
    if not kind:
        return
    if kind == 'linked_contents' and source.rect != translated.rect:
        # The precise worker straightens tilted scan pages before placing
        # titles. Measure its output in that same coordinate system.
        from pdf2zh.kernel.page_orientation import normalize_sideways_pages
        with Document() as normalized:
            normalized.insert_pdf(source.parent, from_page=source.number, to_page=source.number)
            normalize_sideways_pages(normalized)
            if normalized[0].rect == translated.rect and page_list_kind(normalized[0]) == kind:
                return validate_structured_page(normalized[0], translated, number)
    original, target = _lines(source, kind), _lines(translated, kind)
    if kind == 'linked_contents':
        # PyMuPDF may combine the immutable section number and the Chinese
        # title into one line. Check the title's own word origin in that case.
        title_words = [(w[4], w[:4]) for w in translated.get_text('words')
                       if re.search(r'[^\W\d_]', w[4])]
        # A section number can touch an italic formula in the title. The PDF
        # reader joins both into a word but retains the title's font span.
        target_spans = [(s['text'].strip(), s['bbox'])
                        for b in translated.get_text('dict', flags=TEXTFLAGS_DICT & ~TEXT_PRESERVE_IMAGES)['blocks']
                        for line in b.get('lines', []) for s in line['spans']]
        title_words.extend((value, rect) for value, rect in target_spans
                           if re.search(r'[^\W\d_]', value))
        source_numbers = [w for w in source.get_text('words')
                          if w[4].isdecimal() and w[0] > source.rect.width * .7]
        for row in linked_contents_rows(source):
            box = row['bbox']
            height = box[3] - box[1]
            fixed = row.get('fixed_boxes', [])
            titles = [s for s in row['spans'] if s['bbox'] not in fixed and re.search(r'[^\W\d_]', s['text'])
                      and not CONTENTS_NUMBER.fullmatch(s['text'])]
            left = titles[0]['bbox'][0] if titles else box[0]
            leading = row['spans'][0]
            # OCR sometimes records an ellipsis as the first word in a
            # title. The translated paragraph starts at that printed word.
            if titles and leading['bbox'] not in fixed and re.fullmatch(r'[.．·…\s]+', leading['text']):
                left = leading['bbox'][0]
            if titles:
                height = titles[0]['bbox'][3] - titles[0]['bbox'][1]
            if (titles or 'fixed_boxes' not in row) and not any(value.strip() and abs(rect[0] - left) < max(4, height)
                       and abs(rect[1] - box[1]) < max(6, height * .7)
                       for value, rect in (*target, *title_words)):
                raise RuntimeError(f'第 {number + 1} 页目录条目失去逐行结构，未将本批标记为完成。')
            if fixed:
                for cell in fixed:
                    span = next(s for s in row['spans'] if s['bbox'] == cell)
                    # These cells hold a single identifier. Ignore spaces inferred
                    # from glyph advances, while retaining explicitly printed ones.
                    value = translated.get_text(clip=Rect(cell) + (-.5, -.5, .5, .5),
                                                flags=TEXTFLAGS_TEXT | TEXT_INHIBIT_SPACES)
                    expected = span['text'].strip()
                    if expected not in value.replace('\x03', ' ').split() and not any(
                            text == expected and max(abs(a - b) for a, b in zip(rect, cell)) < .5
                            for text, rect in target_spans):
                        raise RuntimeError(f'第 {number + 1} 页目录编号或页码失去原有行结构，未将本批标记为完成。')
                continue
            last = row['spans'][-1]
            if (len(row['spans']) > 1 and re.fullmatch(r'\s*\d+\s*', last['text'])
                    and last['bbox'][0] > source.rect.width * .7):
                previous = row['spans'][-2]
                if (last['size'] < .8 * previous['size']
                        and abs(last['origin'][1] - previous['origin'][1]) > .15 * previous['size']
                        and last['bbox'][0] - previous['bbox'][2] < 1):
                    # A formula can end a wrapped title line with a small,
                    # shifted digit attached to the preceding character.
                    continue
                # The last font span can contain just the final digit of a
                # page number. Compare the full number in its original cell.
                box, expected = Rect(last['bbox']), last['text'].strip()
                for word in source_numbers:
                    if (word[4].endswith(expected) and abs(word[2] - box.x1) < 1
                            and abs(word[1] - box.y0) < 1):
                        box, expected = Rect(word[:4]), word[4]
                        break
                    # The span may include a trailing space. Compare the
                    # printed digits to the source word's actual boundaries.
                    if (word[4] == expected and abs(word[0] - box.x0) < 1
                            and abs(word[1] - box.y0) < 1 and word[2] <= box.x1 + 1):
                        box = Rect(word[:4])
                        break
                matching_number = any(
                    word[4] == expected and abs(word[0] - box.x0) < 2
                    and abs(word[1] - box.y0) < 2 and abs(word[2] - box.x1) < 2
                    for word in translated.get_text('words')
                )
                if (not matching_number
                        and translated.get_text(clip=box + (-1, -2, 1, 2)).strip() != expected):
                    raise RuntimeError(f'第 {number + 1} 页目录页码失去原有行结构，未将本批标记为完成。')
        return
    # Detached numbers also occur in contents and charts. Keep their existing
    # row check when there is little evidence of actual index entries.
    index_entries = kind == 'index' and has_inline_index_entries(text for text, _ in original)
    if index_entries:
        target = [(text.translate(_INDEX_SEPARATORS).strip(), box) for text, box in target]
    matched = total = 0
    for text, box in original:
        if index_entries:
            reference = _index_reference(text.translate(_INDEX_SEPARATORS))
            if reference is None:
                continue
            found = _index_reference_near(reference, box, target)
        else:
            match = (LEADER if kind == 'contents' else REFERENCE).search(text)
            if match is None:
                continue
            candidates = [(value, rect) for value, rect in target
                          if abs(rect[1] - box[1]) < max(4, (box[3] - box[1]) * .7)]
            if kind == 'contents':
                found = any(re.sub(r'[\s\x03]+', '', value).endswith(match[1])
                            and abs(rect[2] - box[2]) < 4 for value, rect in candidates)
            else:
                reference = re.sub(r'\s+', '', match[0].translate(_INDEX_SEPARATORS))
                row = ' '.join(value for value, _ in candidates).translate(_INDEX_SEPARATORS)
                found = reference in re.sub(r'\s+', '', row)
        total += 1
        matched += found
    if total and matched / total < .8:
        label = '目录' if kind == 'contents' else '索引'
        raise RuntimeError(f'第 {number + 1} 页{label}条目或页码失去原有行结构，未将本批标记为完成。')


def is_photo_credit_page(page):
    """A photo-only page with tiny source credits is not untranslated prose."""
    text = page.get_text()
    if text.count("/") < 8 or len(re.findall(r"\b(?:GETTY|CORBIS|ALAMY)\b", text)) < 5:
        return False
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                words = re.findall(r"[A-Za-z]{2,}", span["text"])
                if words and span["size"] > 6.1 and not re.match(
                    r"^(?:PHOTO[ -]ILLUSTRATION|PHOTOGRAPH|PHOTO) BY\b", span["text"].strip(), re.I
                ):
                    return False
    return True


def validate_bullet_rows(source, translated, number):
    entries = bullet_entries(source)[1]
    if len(entries) < 2:
        return
    scanned = is_ocr_scan(source)
    frames = chart_frames(source) if scanned else []
    words = None
    citations = None
    for entry in entries:
        if any(frame.contains(Rect(entry['marker'])) for frame in frames):
            continue
        marker = Rect(entry['marker']) + (-1, -2, 2, 2)
        if 'formula_end' in entry:
            # Retained graphical bullets can survive even if all definitions
            # have been squeezed into the first few rows.
            first = entry['lines'][0]['spans'][1]
            y = first['origin'][1]
            size = first['size']
            region = Rect(entry['formula_end'] - 4, y - size * 1.35,
                          min(translated.rect.x1, entry['formula_end'] + size * 5), y + size * .4)
            line = translated.get_textbox(region)
            if not re.search(r'[=＝]\s*[^\s=＝]', line):
                raise RuntimeError(f'第 {number + 1} 页符号定义未与原书逐项对齐。')
            continue
        text = translated.get_text(clip=marker)
        expected = entry['marker_text']
        preserved = (any(c in _BULLETS for c in text) if expected in _BULLETS else
                     expected in re.sub(r'[\s\x03]+', '', text))
        if not preserved and re.fullmatch(r'\([a-z]\)', expected):
            # A subcitation can wrap within its numbered reference.
            from pdf2zh.kernel.structured_lists import _bibliography_rows
            if citations is None:
                citations = _bibliography_rows(source)
            for citation in citations:
                bounds = Rect(citation['bbox'])
                if not bounds.contains(Rect(entry['marker'])):
                    continue
                label = re.match(r'^\s*(\d+)\.?(?:\s|$)', citation['spans'][0]['text'])
                value = translated.get_textbox(bounds + (-1, -2, 2, 2))
                value = value.translate(str.maketrans('（）', '()')).replace('\x03', ' ')
                if label:
                    start = re.search(r'(?m)^\s*' + label[1] + r'(?!\d)', value)
                    preserved = start and expected in re.sub(r'\s+', '', value[start.end():])
                else:
                    # A long reference may continue from the preceding page.
                    # Match its whole sequence of subcitations in that block.
                    markers = re.findall(r'\([a-z]\)', ''.join(s['text'] for s in citation['spans']))
                    actual = re.findall(r'\([a-z]\)', re.sub(r'\s+', '', value))
                    preserved = len(markers) >= 2 and expected in markers and actual == markers
                break
        if not preserved and scanned and re.fullmatch(r'\(\d+\)', expected):
            # OCR can duplicate a list label in the gutter, on the wrong row.
            # Accept the body-column copy only when adjacent sequential source
            # labels confirm its position and the printed translation matches it.
            source_words = source.get_text('words')
            index = int(expected[1:-1])
            for x, y, right, bottom, token, *_ in source_words:
                if token != expected[1:] or not marker.x0 <= x <= marker.x1 + 4:
                    continue
                height = bottom - y
                if height <= 0 or abs(y - marker.y0) > 6 * height:
                    continue
                if not any(abs(w[0] - x) < 2 and w[4] == f'{index + step})'
                           and .7 * height < step * (w[1] - y) < 2 * height
                           for step in (-1, 1) for w in source_words):
                    continue
                printed = translated.get_textbox(Rect(x - height, y - 3, right + 4, bottom + 3))
                if expected in re.sub(r'\s+', '', printed):
                    preserved = True
                    break
        if not preserved:
            raise RuntimeError(f'第 {number + 1} 页列表条目失去逐项结构，未将本批标记为完成。')
        if 'margin' in entry:
            region = Rect(entry['margin']) + (-1, -2, 2, 2)
            label = re.sub(r'[\s\x03]+', '', translated.get_text(clip=region))
            if entry['margin_text'] not in label:
                raise RuntimeError(f'第 {number + 1} 页列表旁的段号未保留，未将本批标记为完成。')
        if scanned and expected in _BULLETS and len(entry['lines']) > 1:
            # A retained bullet alone can mask a whole list reflowed under
            # its first item. Check for a word at the start of the printed row.
            if words is None:
                words = translated.get_text('words')
            title = entry['lines'][0]['spans'][1]
            x, y = title['origin']
            size = title['size']
            # Chinese typesetting may indent the first line by two characters.
            if not any(x - size < w[0] <= x + 2.2 * size and w[1] <= y <= w[3] + 1
                       and w[4].strip() not in _BULLETS for w in words):
                raise RuntimeError(f'第 {number + 1} 页列表符号后的译文未与原条目对齐。')
        if _CITATION_LABEL.fullmatch(expected):
            if words is None:
                words = translated.get_text('words')
            title = entry['lines'][0]['spans'][1]
            cell = Rect(entry['marker'])
            if not any(w[4] == expected and abs(w[0] - cell.x0) <= 2
                       and abs(w[2] - cell.x1) <= 2 and abs(w[1] - cell.y0) <= cell.height * .4
                       and w[3] - w[1] >= cell.height * .65 for w in words):
                raise RuntimeError(f'第 {number + 1} 页参考文献 {expected} 编号大小或位置异常。')
            left, top = title['bbox'][:2]
            if not any(abs(w[0] - left) < title['size'] * .8
                       and abs(w[1] - top) < title['size'] * .75
                       and w[0] > entry['marker'][2] - 1 and w[4].strip()
                       for w in words):
                raise RuntimeError(f'第 {number + 1} 页参考文献 {expected} 正文未与编号对齐。')


def _visible_final_punctuation(page, bounds, words):
    # A full-width punctuation cell may cross the edge while its ink fits.
    # Match the final glyph to its paint operation before accepting the word.
    paints = page.get_bboxlog()
    visible = set()
    for span in page.get_texttrace():
        if span['dir'] != (1., 0.) or span['type'] != 0:
            continue
        kind, ink = paints[span['seqno']]
        if kind != 'fill-text' or ink[0] < bounds.x0 or ink[2] > bounds.x1:
            continue
        for code, _, origin, box in span['chars']:
            if chr(code) not in '，。；：！？、）】》」』':
                continue
            for word in words:
                if (word[4].endswith(chr(code)) and word[0] >= bounds.x0 - 2
                        and word[0] <= origin[0] <= bounds.x1
                        and abs(word[2] - box[2]) < .05
                        and word[1] <= origin[1] <= word[3]):
                    visible.add(word)
    return visible


def validate_page_bounds(source, translated, number):
    # Text extraction uses unrotated coordinates, including a nonzero page origin.
    bounds = translated.rect * translated.derotation_matrix
    outside = [w for w in translated.get_text('words', clip=INFINITE_RECT())
               if re.search(r'[\u3400-\u9fff]', w[4])
               and (w[0] < bounds.x0 - 2 or w[2] > bounds.x1 + 2)]
    if outside:
        original = {w[4] for w in source.get_text('words', clip=INFINITE_RECT())}
        new_words = {w for w in outside if w[4] not in original}
        if new_words and new_words - _visible_final_punctuation(translated, bounds, new_words):
            raise RuntimeError(f'第 {number + 1} 页译文超出页面边界，未将本批标记为完成。')


def validate_prose_spacing(page, number):
    """Catch two full Chinese prose lines painted into the same reading space."""
    lines = []
    for block in page.get_text('dict', flags=TEXTFLAGS_DICT & ~TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines', []):
            spans = line['spans']
            if line['dir'] != (1., 0.) or len(re.findall(
                    r'[\u3400-\u9fff]', ''.join(s['text'] for s in spans))) < 6:
                continue
            main = max(spans, key=lambda s: len(s['text']))
            lines.append((main['origin'][1], main['size'], Rect(line['bbox'])))
    lines.sort(key=lambda item: item[0])
    for i, (y, size, box) in enumerate(lines):
        for baseline, other_size, other in lines[i + 1:]:
            if baseline - y >= .65 * size:
                break
            unit = min(size, other_size)
            width = min(box.x1, other.x1) - max(box.x0, other.x0)
            if (baseline - y < .65 * unit and unit > .65 * max(size, other_size)
                    and width > max(4 * unit, .35 * min(box.width, other.width))):
                raise ProseOverlap(number, y, max(box.x0, other.x0), min(box.x1, other.x1))


def _missing_skewed_ocr(source, translated):
    # In older batches the layout parser could drop every tilted OCR line
    # while keeping a horizontal running title or a few attributions.
    units = len(re.findall(r'[\u3400-\u9fff]|[A-Za-z0-9]+', translated))
    words = 0
    for block in source.get_text('dict', flags=TEXTFLAGS_DICT & ~TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines', []):
            dx, dy = line['dir']
            if not 0.1 < abs(math.degrees(math.atan2(dy, dx))) <= 2:
                continue
            text = ''.join(s['text'] for s in line['spans'] if s['font'].endswith('GlyphLessFont'))
            count = len(re.findall(r'[A-Za-z]{2,}', text))
            if count >= 4:
                words += count
    return words >= 80 and 4 * units < words


def validate_translation(source_path, mono_path, dual_path, lang_in, lang_out, pages=None):
    if lang_in.lower() == lang_out.lower():
        return
    chinese = lang_out.lower().startswith(('zh', 'chinese'))
    with Document(source_path) as source, Document(mono_path) as mono, Document(dual_path) as dual:
        selected = list(range(len(source))) if pages is None else pages
        if len(mono) != len(selected):
            raise RuntimeError('译文页数不正确，未将本批标记为完成。')
        if len(dual) not in (len(mono), 2 * len(mono)):
            raise RuntimeError('双语译文页数不正确，未将本批标记为完成。')
        for index, number in enumerate(selected):
            if is_photo_credit_page(source[number]):
                continue
            original = source[number].get_text()
            translated = mono[index].get_text()
            leaked = Counter(STYLE_TAG.findall(translated.replace('\x03', ' '))) - Counter(STYLE_TAG.findall(original))
            if leaked:
                raise RuntimeError(f'第 {number + 1} 页出现内部样式标记，未将本批标记为完成。')
            references = Counter(REFERENCE_ECHO.findall(translated.replace('\x03', ' ')))
            if references - Counter(REFERENCE_ECHO.findall(original)):
                raise RuntimeError(f'第 {number + 1} 页混入翻译提示词，未将本批标记为完成。')
            scanned = validate_scanned_page(source[number], mono[index], number, chinese)
            if scanned:
                validate_scan_panel(mono[index], dual, len(mono), index, number)
            validate_structured_page(source[number], mono[index], number)
            validate_bullet_rows(source[number], mono[index], number)
            validate_page_bounds(source[number], mono[index], number)
            if chinese and not re.search(r'[\u3400-\u9fff]{6}', original):
                validate_prose_spacing(mono[index], number)
            # Avoid treating covers, page numbers, names, and image-only pages
            # as failed prose translations. OCR is a separate operation.
            from pdf2zh.code_blocks import code_rectangles
            code_boxes = code_rectangles(source[number])
            prose = original
            if code_boxes:
                from pymupdf import Rect
                prose = ' '.join(
                    span['text'] for block in source[number].get_text('dict')['blocks']
                    for line in block.get('lines', []) for span in line['spans']
                    if not any(box.contains(Rect(span['bbox'])) for box in code_boxes)
                )
            if len(re.findall(r'[A-Za-z]{2,}', prose)) < 40:
                continue
            unchanged = re.sub(r'\W+', '', original) == re.sub(r'\W+', '', translated)
            new_han = Counter(re.findall(r'[\u3400-\u9fff]', translated)) - Counter(re.findall(r'[\u3400-\u9fff]', original))
            if unchanged or (chinese and not new_han):
                raise RuntimeError(f'第 {number + 1} 页未检测到有效译文，正文仍为原文。未将本批标记为完成；请检查翻译服务后重试。')
            if chinese and scanned and not code_boxes and _missing_skewed_ocr(source[number], translated):
                raise RuntimeError(f'第 {number + 1} 页倾斜扫描正文大段缺失，未将本批标记为完成。')
            if chinese and new_han:
                dual_text = (dual[2 * index].get_text() + dual[2 * index + 1].get_text()
                             if len(dual) == 2 * len(mono) else dual[index].get_text())
                dual_han = Counter(re.findall(r'[\u3400-\u9fff]', dual_text))
                expected = Counter(re.findall(r'[\u3400-\u9fff]', original + translated))
                if not all(dual_han[char] >= expected[char] for char in new_han):
                    raise RuntimeError('双语文件中未检测到完整中文译文，未将本批标记为完成。')
