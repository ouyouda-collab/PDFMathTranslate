"""Never typeset translator-generated style control tags as visible prose."""
import re
from collections import Counter

# Models sometimes close an end tag with a brace. Match that token alone,
# even if a later mathematical expression contains a greater-than sign.
STYLE_TAG = re.compile(
    r"<\s*/\s*style\s*[}>]|<\s*/\s*style(?=[。，；：！？、]|$)"
    r"|<\s*style\b[^<>\r\n]*>", re.I)



def strip_generated_style_tags(text, source):
    # Literal examples in a source programming/manual document must survive.
    allowed = Counter(STYLE_TAG.findall(source or ""))
    def replace(match):
        token = match[0]
        if allowed[token]:
            allowed[token] -= 1
            return token
        return ""
    return STYLE_TAG.sub(replace, text)


def install():
    from babeldoc.format.pdf.document_il.midend.il_translator import ILTranslator
    original = ILTranslator.parse_translate_output
    if getattr(original, "_pdf2zh_style_guard", False):
        return

    def parse(self, input_text, output, *args, **kwargs):
        result = original(self, input_text, output, *args, **kwargs)
        for composition in result:
            chars = composition.pdf_same_style_unicode_characters
            if chars:
                chars.unicode = strip_generated_style_tags(chars.unicode, input_text.unicode)
        return result

    parse._pdf2zh_style_guard = True
    ILTranslator.parse_translate_output = parse
