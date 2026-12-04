"""Known editorial fonts that BabelDOC's broad Mono heuristic misclassifies."""
import base64


def is_editorial_font(name):
    if name.startswith('BASE64:'):
        name = base64.b64decode(name[7:]).decode('latin1')
    family = name.split('+')[-1].split('-')[0]
    return family == 'WiredMono'


def install():
    from babeldoc.format.pdf.document_il.utils import formular_helper
    original = formular_helper.is_formulas_font
    if getattr(original, '_pdf2zh_prose_fixed', False):
        return

    def is_formulas_font(name, pattern):
        if not pattern and is_editorial_font(name):
            return False
        return original(name, pattern)

    is_formulas_font._pdf2zh_prose_fixed = True
    formular_helper.is_formulas_font = is_formulas_font
