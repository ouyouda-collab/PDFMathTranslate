"""Recover duplicate hidden text over outlined lettering on uniform title panels."""
from statistics import median
import re
from pymupdf import Document, Rect


def _remove_stroked_duplicates(page, traces):
    """Drop stroke-only text when the page also fills every glyph in place."""
    def glyphs(spans):
        return {(s['font'], s['size'], c) for s in spans for c in s['chars']}

    outlines = [s for s in traces if s['type'] == 1]
    if not outlines or not glyphs(outlines) <= glyphs(s for s in traces if s['type'] == 0):
        return False

    import pikepdf
    with pikepdf.Pdf.new() as pdf:
        instructions = pikepdf.parse_content_stream(pdf.make_stream(page.read_contents()))
        skip = set()
        for i, instruction in enumerate(instructions):
            if str(instruction.operator) != 'Tr' or list(instruction.operands) != [1]:
                continue
            # Only edit a stroke run that ends in a graphics-state restore.
            # Its text advances cannot affect the following filled copy.
            shows = []
            for j in range(i + 1, len(instructions) - 1):
                op = str(instructions[j].operator)
                if op in ('TJ', 'Tj'):
                    shows.append(j)
                elif op == 'ET' and str(instructions[j + 1].operator) == 'Q':
                    skip.update(shows)
                    break
                elif op not in ('Tm', 'w', 'BDC', 'BMC', 'EMC'):
                    break
        if not skip:
            return False
        content = pikepdf.unparse_content_stream([op for i, op in enumerate(instructions) if i not in skip])

    doc = page.parent
    original = doc.xref_get_key(page.xref, 'Contents')[1]
    new = doc.get_new_xref()
    doc.update_object(new, '<<>>')
    doc.update_stream(new, content)
    page.set_contents(new)
    def retained(spans):
        return [(s['type'], s['font'], s['size'], s['chars']) for s in spans if s['type'] != 1]
    if retained(page.get_texttrace()) != retained(traces):
        doc.xref_set_key(page.xref, 'Contents', original)
        return False
    return True


def _remove_duplicate_word_overlays(page):
    """Drop a trailing white mask and word repaints only if the base has every word."""
    ids = page.get_contents()
    if len(ids) < 3:
        return
    doc = page.parent
    # Inspect the tail only. These self-contained text streams follow one
    # white rectangle per repainted word.
    tail = len(ids)
    while tail:
        kind, length = doc.xref_get_key(ids[tail - 1], 'Length')
        if kind != 'int' or int(length) > 4096:
            break
        stream = doc.xref_stream(ids[tail - 1]).strip()
        if not re.fullmatch(rb'q\s+[\d.\s]+RG\s+[\d.\s]+rg\s+BT\s+0 Tr\s+1 w\s+'
                            rb'/\w+ [\d.]+ Tf\s+1 0 0 1 [-.\d]+ [-.\d]+ Tm\s+'
                            rb'\[[<>a-fA-F\d.\s-]+\]TJ\s+ET\s+Q', stream):
            break
        tail -= 1
    count = len(ids) - tail
    if not count or tail < 2:
        return
    mask = doc.xref_stream(ids[tail - 1]).strip()
    if (not re.fullmatch(rb'q\s+(?:[-.\d\s]+re\s+)+h\s+1 1 1 rg f\s+Q', mask)
            or mask.count(b're') != count):
        return
    traces = page.get_texttrace()[-count:]
    original = doc.xref_get_key(page.xref, 'Contents')[1]
    doc.xref_set_key(page.xref, 'Contents', '[' + ' '.join(f'{x} 0 R' for x in ids[:tail-1]) + ']')
    keep_base = False
    try:
        words = page.get_text('words')
        keep_base = len(traces) == count
        for span in traces:
            text = ''.join(chr(c[0]) for c in span['chars'])
            left, top, right, _ = span['bbox']
            if not any(w[4] == text and abs(w[0] - left) < 2 and abs(w[2] - right) < 4
                       and abs(w[1] - top) < 4 for w in words):
                keep_base = False
                break
    finally:
        if not keep_base:
            doc.xref_set_key(page.xref, 'Contents', original)
    return keep_base


def normalize_hidden_prose(document):
    changed = []
    for index in range(len(document)):
        page = document[index]
        removed_overlay = _remove_duplicate_word_overlays(page)
        traces = page.get_texttrace()
        if _remove_stroked_duplicates(page, traces):
            removed_overlay = True
            traces = page.get_texttrace()
        if removed_overlay:
            changed.append(index)
        hidden = sum(len(s["chars"]) for s in traces if s["type"] == 3)
        if hidden < 80 or hidden < .45 * sum(len(s["chars"]) for s in traces):
            continue
        # A scanned page's invisible OCR can legitimately repeat equation
        # tokens at the same position. Rebuilding every text block would erase
        # the scan's formulas and can overflow tiny OCR boxes. This repair is
        # for duplicate lettering, not a replacement for a raster OCR layer.
        if not any(s['type'] != 3 for s in traces) and any(
            (Rect(image['bbox']) & page.rect).get_area() >= .9 * page.rect.get_area()
            for image in page.get_image_info()
        ):
            continue
        blocks = []
        duplicate = False
        for block in page.get_text("dict")["blocks"]:
            if "lines" not in block:
                continue
            lines = []
            seen = set()
            sizes = []
            for line in block["lines"]:
                text = "".join(s["text"] for s in line["spans"]).strip()
                text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
                size = max(s["size"] for s in line["spans"])
                if size < 8:
                    continue
                key = (text, tuple(round(v, 1) for v in line["bbox"]))
                if key in seen:
                    duplicate = True
                    continue
                seen.add(key)
                lines.append(text)
                sizes.append(size)
            if lines:
                blocks.append((Rect(block["bbox"]), "\n".join(lines), median(sizes)))
        if not duplicate or not blocks:
            continue
        pix = page.get_pixmap(matrix=__import__("pymupdf").Matrix(3, 3), alpha=False)
        replacements = []
        for box, text, size in blocks:
            box = Rect(box.x0-2, box.y0-2, box.x1+2, box.y1+2)
            colors = [pix.pixel(max(0,min(pix.width-1,round(x*3))),
                                max(0,min(pix.height-1,round(y*3))))[:3]
                      for x,y in ((box.x0,box.y0), (box.x1,box.y0),
                                  (box.x0,box.y1), (box.x1,box.y1))]
            color = tuple(median(c[i] for c in colors) for i in range(3))
            # Never erase a photo/gradient to make a text box.
            if any(max(abs(c[i]-color[i]) for i in range(3)) > 12 for c in colors):
                replacements = []
                break
            replacements.append((box,text,size,tuple(v/255 for v in color)))
        if not replacements:
            continue
        with Document() as rebuilt:
            target = rebuilt.new_page(width=page.rect.width,height=page.rect.height)
            target.insert_image(target.rect,pixmap=pix)
            for box,text,size,color in replacements:
                target.draw_rect(box,color=None,fill=color)
                layout = Rect(box.x0,box.y0,box.x1,min(target.rect.height,box.y1+size))
                # Allow font metrics to differ from the outlined original.
                for factor in (1,.95,.9,.85,.8):
                    shape = target.new_shape()
                    if shape.insert_textbox(layout,text,fontname="tiro",fontsize=size*factor,
                                            lineheight=1.15,color=(0,0,0)) >= 0:
                        shape.commit()
                        break
                else:
                    raise RuntimeError("隐藏文字页重建空间不足，未输出不完整页面。")
            document.insert_pdf(rebuilt,start_at=index)
            document.delete_page(index+1)
        if not removed_overlay:
            changed.append(index)
    return changed
