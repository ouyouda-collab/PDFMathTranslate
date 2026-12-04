"""Keep shaded, monospaced source code executable in translated PDFs."""
import re

from pymupdf import Rect

_CODE_FONT = re.compile(r'courier|consolas|menlo|monaco|sourcecodepro|(?:dejavu|liberation).*mono', re.I)


def numbered_code_panel(rect, spans):
    """Recognize white code panels by their consecutive printed line numbers."""
    inside = [s for s in spans if rect.intersects(Rect(s['bbox']))]
    if not inside or not all(_CODE_FONT.search(s['font']) for s in inside):
        return None
    numbers = [int(m[1]) for s in inside
               if (m := re.match(r'^\s*(\d{1,6})(?:\s|$)', s['text']))]
    if not any(b == a + 1 and c == b + 1 for a, b, c in zip(numbers, numbers[1:], numbers[2:])):
        return None
    if not any(re.search(r'[=;%{}]', s['text']) for s in inside):
        return None
    panel = Rect(rect)
    for span in inside:
        panel |= Rect(span['bbox'])
    return panel


def code_rectangles(page):
    spans = [span for block in page.get_text('dict')['blocks']
             for line in block.get('lines', []) for span in line['spans']
             if span['text'].strip()]
    backgrounds = []
    stripes = []
    for drawing in page.get_drawings():
        # Some books shade each code row with a wide horizontal pen stroke.
        # Its path bbox has zero height; the painted band has the pen's width.
        path = drawing['rect']
        width = drawing.get('width') or 0
        if (drawing['type'] == 's' and path.height == 0 and path.width >= 60
                and width >= 8 and len(drawing['items']) == 1
                and drawing['items'][0][0] == 'l' and drawing.get('color')
                and .65 <= min(drawing['color']) < .98):
            band = (path + (0, -width/2, 0, width/2)) & page.rect
            if not band.is_empty:
                stripes.append(band)
            continue
        # A code panel may continue across pages; its painted rectangle can
        # extend beyond the MediaBox while its visible code still needs repair.
        rect = drawing['rect'] & page.rect
        fill = drawing.get('fill')
        if not fill or rect.width < 60 or rect.height < 12:
            continue
        # White panels need stronger evidence than shading alone.
        if min(fill) > .98:
            panel = numbered_code_panel(rect, spans)
            if panel is not None:
                backgrounds.append(panel & page.rect)
            continue
        backgrounds.append(rect)
    panels = []
    for band in sorted(stripes, key=lambda b: (round(b.x0), round(b.x1), b.y0)):
        if (panels and abs(panels[-1].x0 - band.x0) < .5 and abs(panels[-1].x1 - band.x1) < .5
                and abs(panels[-1].y1 - band.y0) < .5):
            panels[-1] |= band
        else:
            panels.append(band)
    found = []
    for rect in backgrounds + panels:
        inside = [span for span in spans if rect.intersects(Rect(span['bbox']))]
        if not inside or not all(_CODE_FONT.search(span['font']) for span in inside):
            continue
        if sum(len(span['text'].strip()) for span in inside) < 3:
            continue
        if not any(existing.contains(rect) for existing in found):
            found = [existing for existing in found if not rect.contains(existing)]
            found.append(rect)
    return found


def restore_code_page(source, target, source_number, target_number, x_offset=0):
    """Restore vector code snippets with original syntax, colors and line breaks."""
    rectangles = code_rectangles(source[source_number])
    if not rectangles:
        return 0
    page = target[target_number]
    source_page = source[source_number]
    spans = [Rect(span['bbox']) for block in source_page.get_text('dict')['blocks']
             for line in block.get('lines', []) for span in line['spans']
             if span['text'].strip()]
    cleanup = []
    for rect in rectangles:
        # Formula fragments from a mistranslated identifier can spill just
        # outside its box. Clear that margin only when the source has no
        # neighboring text there, then restore its original vector content.
        expanded = (rect + Rect(-1, -1, 16, 1)) & source_page.rect
        if any(expanded.intersects(span) and not rect.contains(span) for span in spans):
            expanded = rect
        cleanup.append(expanded)
    for rect in cleanup:
        dest = Rect(rect.x0+x_offset, rect.y0, rect.x1+x_offset, rect.y1)
        page.add_redact_annot(dest, fill=(1, 1, 1), cross_out=False)
    # Keep the existing box backgrounds and all image/vector content.
    page.apply_redactions(images=0, graphics=0, text=0)
    for rect in cleanup:
        dest = Rect(rect.x0+x_offset, rect.y0, rect.x1+x_offset, rect.y1)
        page.show_pdf_page(dest, source, source_number, clip=rect, overlay=True)
    return len(rectangles)


def restore_code_blocks(source, mono, dual):
    if len(source) != len(mono) or len(dual) not in (len(source), 2*len(source)):
        raise ValueError('Code restoration requires matching full-book page counts')
    count = 0
    for number in range(len(source)):
        count += restore_code_page(source, mono, number, number)
        if len(dual) == 2*len(source):
            restore_code_page(source, dual, number, 2*number+1)
        else:
            restore_code_page(source, dual, number, number, source[number].rect.width)
    return count
