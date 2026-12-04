"""Fit translated prose and original formula images into explicit source regions."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pymupdf import Rect


@dataclass
class InlineAtom:
    text: str = ''
    font: str = 'latin'
    image: int | None = None
    href: str | None = None


class InlineTypesetter:
    def __init__(self, fonts, prefix='layout-'):
        self.fonts = fonts
        self.prefix = prefix

    def atoms(self, text):
        result = []
        for part in re.split(r'(<F\d+>|`[^`]+`|\*\*[^*]+\*\*)', text):
            if not part:
                continue
            if re.fullmatch(r'<F\d+>', part):
                result.append(InlineAtom(image=int(part[2:-1])-1))
                continue
            code = part.startswith('`') and part.endswith('`')
            bold = part.startswith('**') and part.endswith('**')
            if code:
                part = part[1:-1]
            if bold:
                part = part[2:-2]
            for word in re.findall(r'https?://[^\s<>\u3400-\u9fff—，；（）]+|[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*|\s+|.', part):
                if '\n' in word:
                    word = ' '
                if code:
                    name = 'code'
                elif any(ord(c) >= 0x2e80 for c in word):
                    name = 'bold' if bold else 'regular'
                else:
                    name = 'latinbold' if bold else 'latin'
                # Markdown code may contain Chinese comments, and the Latin
                # face does not cover every mathematical symbol. Never draw
                # an unsupported glyph as .notdef or lose its text silently.
                if any(not c.isspace() and not self.fonts[name].has_glyph(ord(c)) for c in word):
                    fallback = next((candidate for candidate in ('regular', 'latin', 'bold')
                                     if all(c.isspace() or self.fonts[candidate].has_glyph(ord(c)) for c in word)), None)
                    if fallback is None:
                        raise ValueError(f'No font covers {word!r}')
                    name = fallback
                href = word.rstrip('，。；,.') if word.startswith(('http://','https://')) else None
                result.append(InlineAtom(word, name, href=href))
        return result

    def metrics(self, atom, size, images, base_size):
        if atom.image is not None:
            item = images[atom.image]
            scale = size/base_size
            return item['width']*scale, item['ascent']*scale, item['descent']*scale
        factor = .9 if atom.font == 'code' else 1
        font = self.fonts[atom.font]
        return font.text_length(atom.text, fontsize=size*factor), font.ascender*size*factor, -font.descender*size*factor

    def layout(self, text, box, base_size, images=(), min_size=9):
        box = Rect(box)
        original = self.atoms(text)
        # A formula must never disappear because of an invalid/missing token.
        if sorted(a.image for a in original if a.image is not None) != list(range(len(images))):
            raise ValueError('Each original formula must occur exactly once')
        for size_i in range(round(base_size*4), round(min_size*4)-1, -1):
            size = size_i/4
            expanded = []
            for atom in original:
                width, _, _ = self.metrics(atom,size,images,base_size)
                if width > box.width and atom.image is None:
                    expanded.extend(InlineAtom(c,atom.font,href=atom.href) for c in atom.text)
                else:
                    expanded.append(atom)
            lines = []; line = []; width = 0
            for atom in expanded:
                w,_,_=self.metrics(atom,size,images,base_size)
                if w > box.width+.01:
                    break
                if line and width+w > box.width+.01:
                    lines.append(line);line=[];width=0
                if not line and atom.text.isspace():
                    continue
                line.append(atom);width+=w
            else:
                if line:lines.append(line)
                y = box.y0; placements=[]
                for line in lines:
                    ascent=max(self.metrics(a,size,images,base_size)[1] for a in line)
                    descent=max(self.metrics(a,size,images,base_size)[2] for a in line)
                    baseline=y+ascent;x=box.x0
                    for atom in line:
                        w,up,down=self.metrics(atom,size,images,base_size)
                        placements.append((atom,x,baseline,w,up,down))
                        x+=w
                    y=baseline+descent+size*.04
                if y-size*.04<=box.y1+.01:
                    return size, placements
        raise ValueError(f'Text does not fit region {tuple(box)} without clipping')

    def paint(self, page, layout, images):
        size, placements = layout
        urls=[]
        for atom,x,baseline,width,up,down in placements:
            if atom.image is not None:
                item=images[atom.image]
                page.insert_image(Rect(x,baseline-up,x+width,baseline+down),
                                  stream=item['data'],mask=item.get('mask'))
            else:
                color=(0,.36,.53) if atom.href else (0,0,0)
                page.insert_text((x,baseline),atom.text,fontname=self.prefix+atom.font,
                                 fontsize=size*(.9 if atom.font=='code' else 1),color=color)
                if atom.href:
                    page.draw_line((x,baseline+1),(x+width,baseline+1),color=color,width=.5)
                    r=Rect(x,baseline-up,x+width,baseline+down)
                    if urls and urls[-1][0]==atom.href and abs(urls[-1][1].y0-r.y0)<1 and abs(urls[-1][1].x1-r.x0)<1:
                        urls[-1]=(atom.href,urls[-1][1]|r)
                    else:urls.append((atom.href,r))
        return urls
