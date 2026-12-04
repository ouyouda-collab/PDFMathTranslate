"""Keep an OCR text background from erasing separate native vector artwork."""
import copy

from pymupdf import Rect


def protect_vector_art(source, paragraphs, backgrounds, origin):
    # BabelDOC appends one mask per paragraph with both a layout ID and a box.
    # Work on just those new masks, at the point where those boxes still match.
    eligible = [p for p in paragraphs if p.layout_id is not None and p.box is not None]
    if not backgrounds or len(eligible) != len(backgrounds) or source.rotation:
        return
    dx, top = origin

    def source_rect(box):
        return Rect(dx + box.x, top - box.y2, dx + box.x2, top - box.y)

    paints = source.get_bboxlog()
    for paragraph, background in zip(eligible, backgrounds):
        if paragraph.xobj_id not in (None, 0, -1):
            continue
        mask = source_rect(background.box)
        text = source_rect(paragraph.box) + (-1, -1, 1, 1)
        if text.contains(mask):
            continue
        # Scan pixels and invisible OCR require the ordinary erasure step.
        # Only narrow a mask with positive evidence of separate vector ink
        # and visible typeset text in the same layout region.
        nearby = [(kind, Rect(bounds)) for kind, bounds in paints if mask.intersects(bounds)]
        if any(kind in ('fill-image', 'ignore-text', 'fill-shade') for kind, _ in nearby):
            continue
        if (any(kind in ('fill-text', 'stroke-text') and text.intersects(box) for kind, box in nearby)
                and any(kind in ('fill-path', 'stroke-path') and mask.contains(box)
                        and not text.intersects(box) for kind, box in nearby)):
            tight = mask & text
            box = copy.copy(background.box)
            box.x, box.y = tight.x0 - dx, top - tight.y1
            box.x2, box.y2 = tight.x1 - dx, top - tight.y0
            background.box = box
