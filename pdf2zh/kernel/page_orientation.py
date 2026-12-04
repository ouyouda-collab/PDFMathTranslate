"""Make sideways Latin prose readable by the horizontal-text translator."""
from collections import Counter
import re
import math
from pymupdf import Document, Matrix, Rect
from pdf2zh.translation_validation import is_photo_credit_page


def include_clipped_cell_text(document):
    """Recover the end of a printed word straddling a right-hand crop edge."""
    from pymupdf import TEXTFLAGS_DICT, TEXT_PRESERVE_IMAGES

    for page in document:
        media, crop = page.mediabox, page.cropbox
        if (page.rotation or media.x0 or media.y0 or crop.x0 or crop.y0
                or crop.height != media.height or crop.x1 >= media.x1):
            continue
        page.set_cropbox(media)
        try:
            right = crop.x1
            for block in page.get_text('dict', flags=TEXTFLAGS_DICT & ~TEXT_PRESERVE_IMAGES)['blocks']:
                for line in block.get('lines', []):
                    if line['dir'] != (1., 0.):
                        continue
                    for span in line['spans']:
                        left, _, end, _ = span['bbox']
                        if (left < crop.x1 - 1 and crop.x1 < end
                                and end - crop.x1 < 2 * span['size']
                                and len(span['text'].split()) == 1):
                            right = max(right, min(end + 2, media.x1))
        finally:
            page.set_cropbox(crop)
        if right > crop.x1:
            page.set_cropbox(Rect(crop.x0, crop.y0, right, crop.y1))


def normalize_offset_pages(document):
    """Give full-sheet print PDFs a zero origin in the temporary translation batch."""
    from pymupdf import Rect

    for page in document:
        media = page.mediabox
        if (not (media.x0 or media.y0) or page.rotation
                or page.cropbox != Rect(media.x0, 0, media.x1, media.height)
                or page.first_annot or page.first_widget):
            continue
        # Source link rectangles are in the same raw PDF space as the artwork.
        # Full-book links and destinations are rebuilt after stitching batches.
        links = page.get_links()
        if any(document.xref_get_key(link['xref'], 'QuadPoints')[0] != 'null'
               for link in links if link.get('xref')):
            continue
        contents = page.get_contents()
        prefix = document.get_new_xref()
        document.update_object(prefix, '<<>>')
        document.update_stream(prefix, f'1 0 0 1 {-media.x0:.8f} {-media.y0:.8f} cm\n'.encode())
        refs = ' '.join(f'{xref} 0 R' for xref in [prefix, *contents])
        document.xref_set_key(page.xref, 'Contents', f'[{refs}]')
        page.set_mediabox(Rect(0, 0, media.width, media.height))
        for link in links:
            if link.get('xref'):
                r = link['from'] * ~page.transformation_matrix
                document.xref_set_key(link['xref'], 'Rect', f'[{r.x0} {r.y0} {r.x1} {r.y1}]')


def normalize_sideways_pages(document):
    changed = []
    for index in range(len(document)):
        page = document[index]
        if is_photo_credit_page(page):
            continue
        directions = Counter()
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                text = ''.join(span['text'] for span in line['spans'])
                weight = len(re.findall('[A-Za-z]', text))
                dx, dy = line['dir']
                # OCR words can have different horizontal scales. Group by
                # baseline angle so float noise in the unit vector's x value
                # cannot split a page of equally tilted prose.
                angle = round(math.degrees(math.atan2(dy, dx)), 2)
                directions[180 if angle == -180 else angle] += weight
        if not directions:
            continue
        angle, weight = directions.most_common(1)[0]
        turn = {-90: 90, 90: 270, 180: 180}.get(angle)
        # A sidebar or rotated axis label must not rotate a normal article.
        if weight < 80 or weight < 0.8 * sum(directions.values()):
            continue
        if turn is not None:
            page.set_rotation(turn)
            page.remove_rotation()
        else:
            if not 0.1 < abs(angle) <= 15:
                continue
            # Article title pages sometimes tilt all text by a few degrees.
            # Keep the whole page, enlarging its canvas rather than clipping.
            angle = round(angle, 1)
            bounds = page.rect * Matrix(-angle)
            with Document() as source, Document() as corrected:
                source.insert_pdf(document, from_page=index, to_page=index)
                target = corrected.new_page(width=bounds.width, height=bounds.height)
                target.show_pdf_page(target.rect, source, 0, rotate=angle)
                document.insert_pdf(corrected, start_at=index)
                document.delete_page(index + 1)
        changed.append(index)
    return changed
