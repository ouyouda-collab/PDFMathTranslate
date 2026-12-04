"""Compatibility repair for BabelDOC 0.5 inline-image PDF serialization."""
from types import SimpleNamespace


def pdf_value(value):
    if hasattr(value, 'name'):
        name = value.name
        if isinstance(name, bytes):
            name = name.decode('latin1')
        return '/' + ''.join(chr(b) if 33 <= b <= 126 and chr(b) not in '#%()/<>[]{}' else f'#{b:02X}' for b in name.encode('latin1'))
    if value is True:
        return 'true'
    if value is False:
        return 'false'
    if value is None:
        return 'null'
    if isinstance(value, dict):
        return '<< ' + ' '.join('/' + str(k) + ' ' + pdf_value(v) for k, v in value.items()) + ' >>'
    if isinstance(value, (list, tuple)):
        return '[ ' + ' '.join(map(pdf_value, value)) + ' ]'
    if isinstance(value, bytes):
        return '<' + value.hex() + '>'
    if isinstance(value, (int, float)):
        return str(value)
    raise ValueError(f'Unsupported inline image PDF value: {type(value).__name__}')


def install():
    from babeldoc.format.pdf.document_il.frontend.il_creater import ILCreater
    original = ILCreater.on_inline_image_end
    if getattr(original, '_pdf2zh_fixed', False):
        return

    def on_inline_image_end(self, stream, ctm):
        attrs = dict(stream.attrs)
        raw = getattr(stream, 'rawdata', None)
        if raw is None:
            raw = getattr(stream, 'data', None)
            for key in ('Filter', 'F', 'DecodeParms', 'DP'):
                attrs.pop(key, None)
        # The upstream backend writes parameter strings verbatim. Supply valid
        # PDF syntax (including slash-prefixed names and nested dictionaries).
        normalized = SimpleNamespace(attrs={k: pdf_value(v) for k, v in attrs.items()},
                                     data=None, rawdata=raw)
        return original(self, normalized, ctm)

    on_inline_image_end._pdf2zh_fixed = True
    ILCreater.on_inline_image_end = on_inline_image_end
