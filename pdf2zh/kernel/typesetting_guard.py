"""Bound inferred paragraph regions to the visible PDF page before fitting."""
import copy
import functools
import logging


def install():
    from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting
    original = Typesetting._find_optimal_scale_and_layout
    if getattr(original, '_pdf2zh_bounds', False):
        return

    @functools.wraps(original)
    def fit(self, paragraph, page, *args, **kwargs):
        box = paragraph.box
        bounds = page.cropbox.box if page.cropbox else None
        if box and bounds and box.x < bounds.x2 - 5 and box.x2 > bounds.x2:
            clipped = copy.copy(box)
            clipped.x2 = bounds.x2 - 5
            paragraph.box = clipped
            logging.getLogger(__name__).info(
                'Bounded paragraph %s on page %s from x2=%s to %s',
                paragraph.debug_id, page.page_number, box.x2, clipped.x2)
        return original(self, paragraph, page, *args, **kwargs)

    fit._pdf2zh_bounds = True
    Typesetting._find_optimal_scale_and_layout = fit

    original_layout = Typesetting._layout_typesetting_units

    @functools.wraps(original_layout)
    def layout(self, units, box, scale, line_skip, paragraph, use_english_line_break):
        args = (scale, line_skip, paragraph, use_english_line_break)
        placed, fits = original_layout(self, units, box, *args)
        edge = getattr(self.translation_config, '_index_title_edges', {}).get(paragraph.debug_id)
        if fits and edge is not None:
            # The fitter can expand a box or let punctuation hang outside it.
            # Keep a single-row entry clear of the original page references.
            if (any(unit.x + unit.width * scale > edge for unit in placed)
                    or len({unit.y for unit in placed if unit.unicode}) > 1):
                return placed, False
        baseline = getattr(self.translation_config, '_contents_baselines', {}).get(paragraph.debug_id)
        if fits and baseline is not None:
            # Re-layout from a shifted box so inline code, text and any
            # formula drawing move together. Keep wrapped entries untouched.
            ys = {unit.y for unit in placed if unit.unicode}
            if len(ys) == 1 and all(b.box.x >= a.box.x for a, b in zip(placed, placed[1:])):
                shift = baseline - ys.pop()
                aligned = copy.copy(box)
                aligned.y += shift
                aligned.y2 += shift
                return original_layout(self, units, aligned, *args)
        return placed, fits

    Typesetting._layout_typesetting_units = layout
