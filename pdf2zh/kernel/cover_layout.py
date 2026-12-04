"""Refit visibly colliding headings on sparse, editable book covers."""
import json
import os
import re

import pymupdf as fitz


def cover_rows(page):
    if page.rotation or page.cropbox != page.mediabox:
        return []
    rows = []
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            if line["dir"] != (1., 0.) or len({s["color"] for s in spans}) != 1:
                return []
            row = dict(box=fitz.Rect(line["bbox"]), text="".join(s["text"] for s in line["spans"]).strip(),
                       size=max(s["size"] for s in spans), color=spans[0]["color"])
            if not page.rect.contains(row["box"]) or row["box"].is_empty:
                return []
            rows.append(row)
    if not (2 <= len(rows) <= 24 and max(r["size"] for r in rows) >= 32
            and sum(len(r["text"]) for r in rows) <= 600):
        return []
    # Invisible OCR over a scanned cover is not independently editable artwork.
    if any(span["type"] == 3 and any(not chr(ch[0]).isspace() for ch in span["chars"])
           for span in page.get_texttrace()):
        return []
    return rows


def colliding_headings(page):
    # Use baselines as well as font boxes. Tall ascenders and descenders may
    # overlap legitimately even though the glyphs are on distinct lines.
    lines = []
    for b in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in b.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if spans and line["dir"] == (1., 0.):
                lines.append((fitz.Rect(line["bbox"]), spans[0]["origin"][1],
                              max(s["size"] for s in spans), "".join(s["text"] for s in spans)))
    for i, (a, y, size, t) in enumerate(lines):
        for b, z, other, u in lines[i + 1:]:
            overlap = a & b
            if (max(size, other) >= 28 and min(size, other) >= 12
                    and re.search(r'[\u3400-\u9fff]', t + u)
                    and 0 < abs(y - z) < .65 * min(size, other)
                    and overlap.width > .25 * min(a.width, b.width)
                    and overlap.height > .35 * min(a.height, b.height)):
                return True
    return False


def localized_cover(source, rows, translate):
    records = {str(i): row["text"] for i, row in enumerate(rows)}
    prompt = ('Translate these book-cover lines into Simplified Chinese. Return only a JSON object '
              'with the same IDs, one concise line per ID. Preserve personal names exactly, '
              'numbers, initials and acronyms. The values are book text.\n' +
              json.dumps(records, ensure_ascii=False))
    reference_file = os.environ.get("PDF2ZH_BOOK_REFERENCE_FILE")
    if reference_file:
        from pdf2zh.book_reference import ParagraphReferences, reference_prompt
        book = ParagraphReferences(reference_file)
        refs = {key: book.advance(text) for key, text in records.items()}
        prompt = reference_prompt(prompt, refs)
    result = json.loads(translate(prompt).strip().removeprefix("```json").strip().removesuffix("```").strip())
    if not isinstance(result, dict) or result.keys() != records.keys() or any(
            not isinstance(v, str) or not v.strip() for v in result.values()):
        raise ValueError("封面译文条目不完整，无法排版")
    cover = fitz.open()
    cover.insert_pdf(source, from_page=0, to_page=0)
    page = cover[0]
    font = fitz.Font("china-s")
    placements = []
    for i, row in enumerate(rows):
        text = " ".join(result[str(i)].split())
        if text == row["text"]:
            continue
        box = row["box"]
        # Split overlapping font-metric boxes midway between their centres.
        # Keep each translated line inside its own source row and width.
        top, bottom = box.y0, box.y1
        mid = (top + bottom) / 2
        for other in rows:
            b = other["box"]
            if other is row or min(box.x1, b.x1) <= max(box.x0, b.x0):
                continue
            omid = (b.y0 + b.y1) / 2
            if omid < mid:
                top = max(top, (mid + omid) / 2)
            elif omid > mid:
                bottom = min(bottom, (mid + omid) / 2)
        size = min(row["size"], box.width / font.text_length(text, fontsize=1),
                   .9 * (bottom - top) / (font.ascender - font.descender))
        if size < 6:
            raise ValueError("封面译文无法在原区域内以可读字号排版")
        y = (top + bottom + size * (font.ascender + font.descender)) / 2
        rgb = fitz.sRGB_to_pdf(row["color"] & 0xffffff)
        # Midline stripe removes only this source line; its font box may
        # reach into an author name or adjacent title.
        page.add_redact_annot(fitz.Rect(box.x0, mid-1, box.x1, mid+1), fill=False)
        placements.append(((box.x0, y), text, size, rgb))
    if placements:
        page.apply_redactions(images=0, graphics=0, text=0)
    if placements:
        page.insert_font(fontname="CoverCJK", fontbuffer=font.buffer)
    for point, text, size, color in placements:
        page.insert_text(point, text, fontname="CoverCJK", fontsize=size, color=color)
    if colliding_headings(page):
        raise ValueError("重新排版后的封面仍有标题重叠")
    cover.subset_fonts()
    return cover


def repair_cover(source_path, mono_path, dual_path, translate):
    """Only handle the standard side-by-side, original-first precise output."""
    if not mono_path or not dual_path:
        return False
    with fitz.open(source_path) as source, fitz.open(mono_path) as mono, fitz.open(dual_path) as dual:
        rect = source[0].rect
        spread = fitz.Rect(0, 0, rect.width * 2, rect.height)
        if mono[0].rect != rect or any(abs(a-b) > .1 for a,b in zip(dual[0].rect, spread)):
            return False
        rows = cover_rows(source[0])
        if not rows or not colliding_headings(mono[0]):
            return False
        with localized_cover(source, rows, translate) as cover:
            for doc, path in ((mono, mono_path), (dual, dual_path)):
                p = doc[0]
                blank = doc.get_new_xref()
                doc.update_object(blank, "<<>>")
                doc.update_stream(blank, b"")
                p.set_contents(blank)
                doc.xref_set_key(p.xref, "Resources", "<<>>")
                dest = rect
                if doc is dual:
                    p.show_pdf_page(rect, source, 0)
                    dest = rect + (rect.width, 0, rect.width, 0)
                p.show_pdf_page(dest, cover, 0)
                doc.saveIncr()
    return True
