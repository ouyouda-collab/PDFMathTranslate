"""Geometry checks for printed material with a searchable OCR layer."""

import re
from collections import Counter

import pymupdf as fitz

TEXT_FLAGS = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
HAN = re.compile(r"[\u3400-\u9fff]")
DOTS = re.compile(r"[.·…]{3,}")
# Deliberately require code syntax. An isolated mathematical assignment is common in prose.
PROGRAM = re.compile(
    r"\b(?:f?printf|fopen|fclose|interp1|xlabel|ylabel)\s*\(|"
    r"\b(?:end\s*;|continue\s*;)|^\s*[%#]\s*[-<%]|"
    r"^\s*(?:\w{1,16}\s*=\s*[^;]+;\s*){2}|^\s*for\s+\w+\s*=\s*\d[^:]*:",
    re.IGNORECASE,
)


def is_ocr_scan(page):
    if not any(
        (fitz.Rect(im["bbox"]) & page.rect).get_area() > 0.7 * page.rect.get_area()
        for im in page.get_image_info()
    ):
        return False
    return any(kind == "ignore-text" for kind, *_ in page.get_bboxlog())


def text_rows(page):
    return [
        line
        for b in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]
        for line in b.get("lines", [])
        if line["dir"] == (1.0, 0.0)
    ]


def line_text(line):
    return "".join(s["text"] for s in line["spans"]).strip()


def contents_cells(page):
    """Use the glyphs on either side of a leader, including separate OCR lines."""
    if sum(bool(DOTS.search(line_text(line))) for line in text_rows(page)) < 4:
        return []
    lines = [
        line
        for block in page.get_text("rawdict", flags=TEXT_FLAGS)["blocks"]
        for line in block.get("lines", [])
        if line["dir"] == (1.0, 0.0)
    ]
    leading, trailing = [], []
    for line in lines:
        chars = [c for s in line["spans"] for c in s["chars"]]
        text = "".join(c["c"] for c in chars)
        leader = DOTS.search(text)
        prefix = re.match(
            r"\s*(\d+(?:\.\d+)+(?:\s*\([a-z]\))?)(?=\s|$)", text, re.IGNORECASE
        )
        # A table value like 4,160 must not contribute a spurious folio "160"
        # to the minimum row count, even if its label has a dotted leader.
        folio = re.search(r"(?<!\d)(?<!\d,)(\d+)\s*$", text) if leader else None
        for match, cells in ((prefix, leading), (folio, trailing)):
            if match:
                box = fitz.Rect(chars[match.start(1)]["bbox"])
                for char in chars[match.start(1) + 1 : match.end(1)]:
                    box |= fitz.Rect(char["bbox"])
                cells.append((match[1], box))
    if len(trailing) < 4:
        return []
    # A split OCR line may end halfway through the dotted leader. A folio
    # ends the visual row, even when the OCR put it on a separate line.
    words = page.get_text("words")
    folios = []
    for value, box in trailing:
        following = sorted((w for w in words if w[0] > box.x1 + 1 and
                            abs((w[1] + w[3] - box.y0 - box.y1) / 2) < box.height * .6),
                           key=lambda w: w[0])
        # A second dotted leader belongs to the next column, whose folio
        # must not displace the first column's reference.
        if following and not any(DOTS.search(w[4]) for w in following):
            last = following[-1]
            if last[4].isdecimal():
                value, box = last[4], fitz.Rect(last[:4])
        folios.append((value, box))
    return leading + folios


def same_print(source, target, box, scale=1.5):
    """Compare the ink, allowing subpixel sampling differences on an assembled spread."""
    import numpy as np

    a, b = (
        pg.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=box,
            colorspace=fitz.csGRAY,
            alpha=False,
            annots=False,
        )
        for pg in (source, target)
    )
    if (a.width, a.height) != (b.width, b.height) or not a.width or not a.height:
        return False
    x, y = (np.frombuffer(im.samples, dtype=np.uint8) for im in (a, b))
    ink = (x < 175) | (y < 175)
    return bool(ink.any() and (np.abs(x[ink].astype(float) - y[ink]).mean() < 5))


def validate_ocr_contents(source, target, number):
    if missing_printed_contents_cells(source, target):
        raise RuntimeError(f"第 {number + 1} 页扫描目录的编号或页码缺少可见字形。")
    for value, box in contents_cells(source):
        # OCR may glue the page number to the dot leaders or a section to its title.
        snippet = target.get_textbox(box + (-0.7, -1.5, 0.7, 1.5))
        expected = re.escape(re.sub(r"\s+", "", value))
        if re.search(rf"(?<!\d){expected}(?!\d)", re.sub(r"\s+", "", snippet)):
            continue
        if same_print(source, target, box):
            continue
        raise RuntimeError(
            f"第 {number + 1} 页扫描目录的编号或页码 {value} 未保留在原行。"
        )


def missing_printed_contents_cells(source, target):
    """Find fixed OCR cells whose printed ink was erased along with the title."""
    import cv2
    import numpy as np
    from pdf2zh.kernel.structured_lists import CONTENTS_NUMBER, linked_contents_rows

    if source.rotation or target.rotation or source.rect != target.rect:
        return []
    cells = []
    for row in linked_contents_rows(source):
        boxes = row.get("fixed_boxes")
        if boxes is None:
            # OCR often reads dots inside a leader as isolated digits.
            # In an inferred contents row the fixed fields are at its ends.
            spans = row["spans"]
            boxes = [s["bbox"] for s in (spans[0], spans[-1])
                     if CONTENTS_NUMBER.fullmatch(s["text"])]
        cells.extend(fitz.Rect(b) for b in boxes)
    if not cells:
        return []
    scale = fitz.Matrix(3, 3)
    masks = []
    for page in (source, target):
        pix = page.get_pixmap(matrix=scale, colorspace=fitz.csGRAY, annots=False)
        masks.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 170)
    # Allow a one-point shift or a slightly different font after typesetting.
    nearby = cv2.dilate(masks[1].astype(np.uint8), np.ones((7, 7), np.uint8))
    missing = []
    for cell in cells:
        bounds = (cell * scale).irect & pix.irect
        region = np.s_[bounds.y0 - pix.y:bounds.y1 - pix.y, bounds.x0 - pix.x:bounds.x1 - pix.x]
        ink = masks[0][region]
        if ink.sum() >= 8 and np.count_nonzero(ink & (nearby[region] == 0)) > .5 * ink.sum():
            missing.append(cell)
    return missing


def printed_code_lines(source):
    matches = [
        (line_text(line), fitz.Rect(line["bbox"]))
        for line in text_rows(source)
        if PROGRAM.search(line_text(line))
    ]
    # Require multiple distinct baselines, even if the OCR split one instruction.
    return matches if len({round(box.y0 / 4) for _, box in matches}) >= 3 else []


def restore_blank_scan_bullets(source, mono, dual):
    """Restore list markers still searchable beneath an opaque OCR background."""
    from pdf2zh.kernel.structured_lists import _BULLETS, bullet_entries

    alternating = len(dual) == 2 * len(mono)
    scale = fitz.Matrix(3, 3)
    for n, original in enumerate(source):
        if original.rotation or not is_ocr_scan(original):
            continue
        words = original.get_text("words")
        markers = [w for w in words if w[4] in _BULLETS]
        numbers = [w for w in words if w[4].isdecimal() and w[0] < .5 * original.rect.width
                   and w[1] > .4 * original.rect.height]
        if len(numbers) >= 3:
            labels = {(e['marker_text'], tuple(e['marker']))
                      for e in bullet_entries(original, dotted_numbers=True)[1]
                      if e['marker_text'].isdecimal()}
            markers.extend(w for w in numbers if (w[4], tuple(w[:4])) in labels)
        if not markers:
            continue
        target = mono[n]
        spread = dual[2 * n + 1 if alternating else n]
        if (target.rotation or spread.rotation or original.rect != target.rect
                or abs(spread.rect.height - target.rect.height) > 1
                or abs(spread.rect.width - (1 if alternating else 2) * target.rect.width) > 1):
            continue
        offset = 0 if alternating else spread.rect.width / 2
        for word in markers:
            cell = fitz.Rect(word[:4])
            if word[4] not in target.get_textbox(cell + (-.5, -.5, .5, .5)):
                continue
            ink = None
            for page, dx in ((target, 0), (spread, offset)):
                shift = fitz.Matrix(1, 0, 0, 1, dx, 0)
                clip = cell * shift
                patch = page.get_pixmap(clip=clip, matrix=scale, colorspace=fitz.csGRAY, annots=False)
                # A printed or relocated glyph inside the cell must be kept.
                if not patch.width or not patch.height or min(patch.samples) < 220:
                    continue
                if ink is None:
                    ink = original.get_pixmap(clip=cell, matrix=scale, annots=False)
                if min(ink.samples) < 150:
                    page.insert_image((fitz.Rect(ink.irect) / scale) * shift, pixmap=ink)


def validate_scanned_code(source, target, number):
    lines = printed_code_lines(source)
    if not lines:
        return

    def grammar(text):
        return Counter(re.findall(r"[A-Za-z][A-Za-z0-9_]*|[=;()\[\]<>%]", text))

    # Recognize faithfully re-typeset code as well as an exact printed facsimile.
    # A genuine syntax loss on two source rows is reliable even on noisy OCR.
    lost = 0
    for original, box in lines:
        expected = grammar(original)
        actual = grammar(target.get_textbox(box + (-2, -2, 2, 2)))
        if sum(expected.values()) < 5 or sum((expected & actual).values()) >= 0.8 * sum(
            expected.values()
        ):
            continue
        if not same_print(source, target, box):
            lost += 1
            if lost >= 2:
                raise RuntimeError(
                    f"第 {number + 1} 页扫描程序清单的标识符、运算符或行结构丢失。"
                )


class ProseOverlap(RuntimeError):
    def __init__(self, number, y, left, right, subject="中文正文"):
        super().__init__(
            f"第 {number + 1} 页{subject}在纵坐标 {y:.0f} 点附近重叠，未将本批标记为完成。"
        )
        self.page_number = number
        self.location = (left, y, right)


def validate_visible_overlap(target, number):
    """Inspect actual painted runs. Do not count invisible OCR or whitespace as ink."""
    lines = []
    for line in text_rows(target):
        spans = [
            s
            for s in line["spans"]
            if s.get("char_flags", 16) & 24 and s["text"].strip()
        ]
        if not spans:
            continue
        main = max(spans, key=lambda s: len(s["text"].strip()))
        box = fitz.Rect(spans[0]["bbox"])
        for span in spans[1:]:
            box |= fitz.Rect(span["bbox"])
        text = "".join(s["text"] for s in spans).replace("\x03", " ").strip()
        if len(text) >= 2:
            lines.append((main["origin"][1], main["size"], box, text, spans))
    lines.sort(key=lambda r: r[0])
    for i, (y, size, box, text, spans) in enumerate(lines):
        for other_y, other_size, other, value, others in lines[i + 1 :]:
            if other_y - y > 0.65 * size:
                break
            unit = min(size, other_size)
            if other_y - y > 0.65 * unit or unit < 0.65 * max(size, other_size):
                continue
            if not HAN.search(text + value):
                continue
            width = min(box.x1, other.x1) - max(box.x0, other.x0)
            if width < 0.9 * unit:
                continue
            # Keep the column test local to the glyph runs. A large gap
            # between two table cells is not printed text.
            for a in spans:
                for b in others:
                    left = max(a["bbox"][0], b["bbox"][0])
                    right = min(a["bbox"][2], b["bbox"][2])
                    if right - left > 0.4 * unit:
                        raise ProseOverlap(number, y, left, right, "的短译文、编号或公式")


def chart_frames(source):
    """Locate a boxed plot immediately above its caption on a scanned sheet."""
    import cv2
    import numpy as np

    captions = [
        fitz.Rect(l["bbox"])
        for l in text_rows(source)
        if re.match(r"^\s*(?:fig(?:ure)?\.?|图)\s*\d", line_text(l), re.IGNORECASE)
    ]
    if not captions:
        return []
    pix = source.get_pixmap(colorspace=fitz.csGRAY, annots=False)
    ink = (
        np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 170
    ).astype("uint8")
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 90 or h < 55 or w > 0.94 * pix.width or h > 0.8 * pix.height:
            continue
        box = fitz.Rect(x, y, x + w, y + h)
        if not any(
            -2 <= cap.y0 - box.y1 <= 52 and cap.x0 < box.x1 and cap.x1 > box.x0
            for cap in captions
        ):
            continue
        # A plot has horizontal and vertical rules spanning a sizable part
        # of its frame. A picture or a wrapped caption alone is insufficient.
        inside = ink[y : y + h, x : x + w]
        if (inside.sum(axis=0) > 0.43 * h).sum() < 2 or (
            inside.sum(axis=1) > 0.43 * w
        ).sum() < 2:
            continue
        if any(
            len(re.findall(r"[A-Za-z]{3,}", line)) > 6
            for line in source.get_textbox(box).splitlines()
        ):
            continue
        candidates.append(box)
    frames = []
    for box in sorted(candidates, key=lambda r: -r.get_area()):
        if not any(
            (box & other).get_area() > 0.55 * box.get_area() for other in frames
        ):
            frames.append(box)
    return frames


def damaged_chart_frames(source, target):
    import cv2
    import numpy as np

    for box in chart_frames(source):
        source_ink, translated_ink = [
            (
                np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width) < 175
            ).astype("uint8")
            for page in (source, target)
            for p in [page.get_pixmap(clip=box, colorspace=fitz.csGRAY, annots=False)]
        ]
        if source_ink.shape != translated_ink.shape:
            continue
        # Subpixel shifts and modifications to axis labels are harmless. Compare
        # the plotted area, excluding the border, which often survives erasure.
        a = source_ink[3:-3, 3:-3]
        b = cv2.dilate(translated_ink, np.ones((3, 3), np.uint8))[3:-3, 3:-3]
        if a.sum() >= 100 and (a & b).sum() < 0.68 * a.sum():
            yield box


def validate_scanned_charts(source, target, number):
    if next(damaged_chart_frames(source, target), None) is not None:
        raise RuntimeError(f"第 {number + 1} 页扫描图的曲线或网格缺失。")


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numeric_fractions(page):
    """Read unambiguous printed number-over-number fractions from scan geometry."""
    import numpy as np

    words = [
        (w[4], fitz.Rect(w[:4]))
        for w in page.get_text("words")
        if _NUMBER.fullmatch(w[4])
    ]
    if len(words) < 2:
        return []
    # Render once at two pixels per point so a thin rule survives antialiasing.
    pix = page.get_pixmap(
        matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY, annots=False
    )
    im = (
        np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 165
    ).astype("uint8")
    fractions = []
    for value, upper in words:
        if upper.width < 5 or upper.height > 22:
            continue
        for denom, lower in words:
            if not 0.62 * upper.height < lower.y0 - upper.y0 < 1.52 * upper.height:
                continue
            if abs((upper.x0 + upper.x1) - (lower.x0 + lower.x1)) > 0.45 * max(
                upper.height, lower.height
            ):
                continue
            # Prevent aligned rows of table cells and axis ticks from becoming fractions.
            if max(upper.width, lower.width) > 4 * min(upper.width, lower.width):
                continue
            x0 = int(2 * min(upper.x0, lower.x0))
            x1 = int(2 * max(upper.x1, lower.x1))
            y0 = int(2 * (upper.y1 - 0.34 * upper.height))
            y1 = int(2 * (lower.y0 + 0.31 * lower.height))
            if x1 - x0 < 9 or y1 <= y0 or x0 < 8 or y0 < 0 or x1 + 8 >= im.shape[1]:
                continue
            found = False
            for row in im[y0 : y1 + 1]:
                if (
                    row[x0:x1].mean() >= 0.89
                    and row[x0 - 8 : x0 - 4].sum() == 0
                    and row[x1 + 4 : x1 + 8].sum() == 0
                ):
                    found = True
                    break
            if found:
                fractions.append((value, denom, upper | lower))
    return fractions


def validate_scanned_fractions(source, target, number):
    # The equals sign and an assignment avoid expensive analysis of code-free
    # title pages, general prose, contents and most reference lists.
    if (
        source.get_text().count("=") < 2
        or printed_code_lines(source)
        and not re.search(
            r"\b(?:current|flux|pitch|area|ratio|resistance|depth)\b",
            source.get_text(),
            re.IGNORECASE,
        )
    ):
        return
    totals = {}
    for a, b, box in numeric_fractions(source):
        # Resolve the small numerals and fraction bar before comparing their ink.
        if same_print(source, target, box) or same_print(source, target, box, scale=3):
            continue
        totals[a, b] = box
    if not totals:
        return
    text = re.sub(r"\s+|\x03", "", target.get_text())
    kept = {(a, b) for a, b, _ in numeric_fractions(target)}
    for (a, b), box in totals.items():
        if (a, b) in kept or re.search(
            rf"(?<!\d){re.escape(a)}(?:/|÷|⁄){re.escape(b)}(?!\d)", text
        ):
            continue
        if HAN.search(target.get_text()) and (a != b and ("." in a or "." in b)):
            raise RuntimeError(
                f"第 {number + 1} 页扫描算式中的分数 {a}/{b} 失去分子、分母或分数线。"
            )


def validate_scanned_page(source, target, number, chinese):
    if not is_ocr_scan(source):
        return False
    validate_ocr_contents(source, target, number)
    validate_scanned_code(source, target, number)
    validate_scanned_charts(source, target, number)
    if chinese:
        validate_visible_overlap(target, number)
        validate_scanned_fractions(source, target, number)
    return True


def validate_scan_panel(mono, dual, count, index, number):
    """Check the printed translation, including material with identical invisible OCR."""
    import cv2
    import numpy as np

    if len(dual) == 2 * count:
        panel = dual[2 * index + 1]
        box = panel.rect
    else:
        panel = dual[index]
        box = panel.rect
        if (
            abs(box.width - 2 * mono.rect.width) > 0.02 * mono.rect.width
            or abs(box.height - mono.rect.height) > 0.02 * mono.rect.height
        ):
            return
        box = fitz.Rect(box.x0 + box.width / 2, box.y0, box.x1, box.y1)
    images = []
    for pg, clip in ((mono, mono.rect), (panel, box)):
        pix = pg.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5),
            clip=clip,
            colorspace=fitz.csGRAY,
            annots=False,
        )
        images.append(
            np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        )
    a, b = images
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    # Native spread exporters round CropBoxes differently. Correct a small
    # global translation before checking for local omissions or overprinting.
    if a.std() > 1 and b.std() > 1:
        (dx, dy), confidence = cv2.phaseCorrelate(
            a.astype(np.float32), b.astype(np.float32)
        )
        if confidence > 0.25 and max(abs(dx), abs(dy)) <= 8:
            # Interpolation can lighten one-pixel rules past the ink threshold.
            # Subpixel residuals are already covered by the erosion below.
            matrix = np.float32([[1, 0, -round(dx)], [0, 1, -round(dy)]])
            b = cv2.warpAffine(b, matrix, (w, h), borderValue=255)
    kernel = np.ones((7, 7), np.uint8)
    diff = ((a < 120) & (cv2.erode(b, kernel) > 215)) | (
        (b < 120) & (cv2.erode(a, kernel) > 215)
    )
    if diff.sum() < 45:
        return
    ink = (a < 175) | (b < 175)
    for y in range(0, h, 64):
        for x in range(0, w, 64):
            missing = diff[y : y + 64, x : x + 64].sum()
            if missing > max(45, 0.30 * ink[y : y + 64, x : x + 64].sum()):
                raise RuntimeError(
                    f"第 {number + 1} 页双语版译文栏与中文版的实际印刷内容不同。"
                )


def missing_year_axis(source, target):
    """Find an omitted row of slanted year labels in a vector chart."""
    labels = []
    for block in source.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
        for line in block.get("lines", []):
            if (0.1 < abs(line["dir"][1]) < .99
                    and re.fullmatch(r"(?:19|20)\d{2}", line_text(line))):
                labels.append((fitz.Rect(line["bbox"]), int(line_text(line))))
    if len(labels) < 5:
        return None
    labels.sort(key=lambda item: item[0].x0)
    first, year = labels[0]
    if any(abs(box.y0 - first.y0) > 2 or value != year + i
           for i, (box, value) in enumerate(labels)):
        return None
    bounds = fitz.Rect(first)
    for box, _ in labels:
        bounds |= box
    bounds += (-.3, -.3, .3, .3)
    if not target.get_textbox(bounds).strip():
        return bounds


def restore_scanned_charts(source_path, mono_path, dual_path, pages):
    """Restore a damaged boxed plot before checkpointing; preserve neighboring prose."""
    from pathlib import Path
    from uuid import uuid4

    with (
        fitz.open(source_path) as source,
        fitz.open(mono_path) as mono,
        fitz.open(dual_path) as dual,
    ):
        if len(mono) != len(pages) or len(dual) not in (len(mono), 2 * len(mono)):
            return mono_path, dual_path
        repaired_pages = []
        for j, n in enumerate(pages):
            original, target = source[n], mono[j]
            if original.rotation or target.rotation:
                continue
            scan = is_ocr_scan(original)
            axis = None if scan else missing_year_axis(original, target)
            if not scan and axis is None:
                continue
            if (
                abs(original.rect.width - target.rect.width) > 2
                or abs(original.rect.height - target.rect.height) > 2
            ):
                continue
            alternating = len(dual) == 2 * len(mono)
            spread = dual[2 * j + 1 if alternating else j]
            if spread.rotation or (
                not alternating
                and abs(spread.rect.width - 2 * target.rect.width)
                > 0.02 * target.rect.width
            ):
                continue
            frames = []
            for frame in damaged_chart_frames(original, target) if scan else ():
                # Reflowed body paragraphs may occupy what used to be a chart.
                # They need editorial repair before a source crop can be placed.
                if not any(
                    len(HAN.findall(line)) >= 6
                    for line in target.get_textbox(frame).splitlines()
                ):
                    frames.append(frame)
            missing = missing_printed_contents_cells(original, target) if scan else []
            if axis is not None:
                frames.append(axis)
            if not frames and not missing:
                continue
            if frames:
                for frame in frames:
                    target.add_redact_annot(frame, fill=(1, 1, 1), cross_out=False)
                target.apply_redactions(images=0, graphics=0)
                for frame in frames:
                    target.show_pdf_page(frame, source, n, clip=frame)
            for cell in missing:
                if HAN.search(target.get_textbox(cell)):
                    raise RuntimeError(f"第 {n + 1} 页译文占用了目录编号或页码的位置。")
                # Copy the printed numeral, including Roman folios with OCR
                # errors, and keep the target's existing searchable text layer.
                scale = fitz.Matrix(3, 3)
                pix = original.get_pixmap(matrix=scale, clip=cell, annots=False)
                target.insert_image(fitz.Rect(pix.irect) / scale, pixmap=pix)
            repaired_pages.append((j, n, alternating))

        # MuPDF's graft map captures the source xref range on first use.
        # Finish adding images to every mono sheet before importing any sheet.
        for j, n, alternating in repaired_pages:
            spread = dual[2 * j + 1 if alternating else j]
            # Reuse the repaired mono sheet for the translation panel. Retain the
            # spread's annotations and its page object for existing destinations.
            blank = dual.get_new_xref()
            dual.update_object(blank, "<<>>")
            dual.update_stream(blank, b"")
            spread.set_contents(blank)
            dual.xref_set_key(spread.xref, "Resources", "<<>>")
            bounds = spread.rect
            if alternating:
                spread.show_pdf_page(bounds, mono, j)
            else:
                middle = (bounds.x0 + bounds.x1) / 2
                spread.show_pdf_page(
                    fitz.Rect(bounds.x0, bounds.y0, middle, bounds.y1), source, n
                )
                spread.show_pdf_page(
                    fitz.Rect(middle, bounds.y0, bounds.x1, bounds.y1), mono, j
                )
        if not repaired_pages:
            return mono_path, dual_path
        # The original pair remains intact if writing the second document fails.
        outputs = []
        token = uuid4().hex
        try:
            for path, doc in ((mono_path, mono), (dual_path, dual)):
                out = Path(path).with_name(f"{Path(path).stem}.charts-{token}.pdf")
                outputs.append(out)
                doc.save(out, garbage=3, deflate=True)
        except Exception:
            for out in outputs:
                out.unlink(missing_ok=True)
            raise
        return tuple(outputs)
