"""Keep BabelDOC from pruning a ToUnicode stream shared by several fonts."""
import re
import sys


def isolate_font_cmaps(doc, font_names):
    fonts = {font[0]: font for page in doc for font in page.get_fonts(full=True)
             if font[1] == 'ttf' and font[3] in font_names and '.ttf' in font[4]}
    # Snapshot every source before mutating any of them. Bold and regular
    # fonts can share their original CMap but contain different subset glyphs.
    streams = {}
    for xref in fonts:
        kind, value = doc.xref_get_key(xref, 'ToUnicode')
        if kind == 'xref':
            streams[xref] = doc.xref_stream(int(value.split()[0]))
    for xref, data in streams.items():
        target = doc.get_new_xref()
        doc.update_object(target, '<<>>')
        doc.update_stream(target, data)
        doc.xref_set_key(xref, 'ToUnicode', f'{target} 0 R')


def install():
    from babeldoc.format.pdf.document_il.backend import pdf_creater
    original = pdf_creater.reproduce_cmap
    if getattr(original, '_pdf2zh_cmap_guard', False):
        return

    def reproduce_cmap(doc):
        isolate_font_cmaps(doc, pdf_creater.FONT_NAMES)
        return original(doc)

    reproduce_cmap._pdf2zh_cmap_guard = True
    pdf_creater.reproduce_cmap = reproduce_cmap
    high_level = sys.modules.get('babeldoc.format.pdf.high_level')
    if high_level is not None and getattr(high_level, 'reproduce_cmap', None) is original:
        high_level.reproduce_cmap = reproduce_cmap


def repair_generated_cmaps(doc, font_directory):
    """Recover old outputs from the exact cached fonts used for generation.

    Only BabelDOC-named Identity-H fonts without a CID-to-GID remapping are
    eligible. Replacing ToUnicode changes text extraction, never rendering.
    """
    from pathlib import Path
    from fontTools.ttLib import TTFont

    streams = {}
    fixed = set()
    for page in doc:
        for xref, extension, font_type, name, resource, encoding, *_ in page.get_fonts(full=True):
            if (xref in fixed or extension != 'ttf' or font_type != 'Type0'
                    or encoding != 'Identity-H' or not resource.endswith('.ttf')):
                continue
            path = Path(font_directory) / resource
            if not path.is_file():
                continue
            kind, descendants = doc.xref_get_key(xref, 'DescendantFonts')
            match = re.fullmatch(r'\[\s*(\d+)\s+0\s+R\s*\]', descendants)
            if kind != 'array' or not match:
                continue
            mapping = doc.xref_get_key(int(match[1]), 'CIDToGIDMap')
            if mapping not in (('null', 'null'), ('name', '/Identity')):
                continue
            if resource not in streams:
                with TTFont(path) as font:
                    cmap = {}
                    entries = sorted((font.getBestCmap() or {}).items(),
                                     key=lambda item: (not (0x3400 <= item[0] <= 0x9fff), item[0]))
                    for code, glyph in entries:
                        cmap.setdefault(font.getGlyphID(glyph), chr(code).encode('utf-16-be').hex())
                lines = ['/CIDInit /ProcSet findresource begin', '12 dict begin', 'begincmap',
                         '/CIDSystemInfo <</Registry (Adobe) /Ordering (UCS) /Supplement 0>> def',
                         '/CMapName /Adobe-Identity-UCS def', '/CMapType 2 def',
                         '1 begincodespacerange', '<0000> <FFFF>', 'endcodespacerange']
                pairs = sorted(cmap.items())
                for start in range(0, len(pairs), 100):
                    block = pairs[start:start + 100]
                    lines.append(f'{len(block)} beginbfchar')
                    lines.extend(f'<{gid:04x}><{text}>' for gid, text in block)
                    lines.append('endbfchar')
                lines.extend(['endcmap', 'CMapName currentdict /CMap defineresource pop', 'end', 'end'])
                target = doc.get_new_xref()
                doc.update_object(target, '<<>>')
                doc.update_stream(target, '\n'.join(lines).encode('ascii'))
                streams[resource] = target
            doc.xref_set_key(xref, 'ToUnicode', f'{streams[resource]} 0 R')
            fixed.add(xref)
    return len(fixed)
