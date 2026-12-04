"""Let the precise parser read near-horizontal glyphless OCR at its actual position."""
import math
from functools import wraps


def install():
    from babeldoc.format.pdf.document_il.frontend.il_creater import ILCreater

    original = ILCreater.on_lt_char
    if getattr(original, '_pdf2zh_ocr_skew', False):
        return

    @wraps(original)
    def on_lt_char(self, char):
        if not isinstance(char.fontname, str) or char.fontname.rsplit('+', 1)[-1] != 'GlyphLessFont':
            return original(self, char)
        matrix = char.matrix
        a, b, c, d, x, y = matrix
        if d <= 0 or not 0.1 < abs(math.degrees(math.atan2(b, a))) <= 2:
            return original(self, char)
        # LTChar has already computed its bounds from the original matrix.
        # Only the orientation filter needs a horizontal baseline.
        char.matrix = (a, 0, c, d, x, y)
        try:
            return original(self, char)
        finally:
            char.matrix = matrix

    on_lt_char._pdf2zh_ocr_skew = True
    ILCreater.on_lt_char = on_lt_char
