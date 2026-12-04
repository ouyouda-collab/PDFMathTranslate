"""Restore missing paragraph resource scopes before BabelDOC typesetting."""


def restore_xobject_id(paragraph, fonts=None):
    if paragraph.xobj_id is not None:
        return
    scopes = set()
    for composition in paragraph.pdf_paragraph_composition:
        if composition is None:
            continue
        if composition.pdf_character:
            chars = [composition.pdf_character]
        else:
            group = (composition.pdf_line or composition.pdf_formula
                     or composition.pdf_same_style_characters)
            chars = group.pdf_character if group else []
        scopes.update(c.xobj_id for c in chars if c.xobj_id is not None)
    if len(scopes) > 1:
        raise ValueError("Cannot recover paragraph XObject ID: multiple resource scopes")
    # BabelDOC uses -1 for page-level generated text (including watermarks).
    if not scopes and fonts:
        # A fully translated paragraph may have no original characters left.
        # Its font names can still identify a Form XObject unambiguously.
        ids = {run.pdf_style.font_id for comp in paragraph.pdf_paragraph_composition
               if comp and (run := comp.pdf_same_style_unicode_characters)
               and run.pdf_style and run.pdf_style.font_id}
        if ids - fonts.keys():
            candidates = [key for key, table in fonts.items()
                          if isinstance(table, dict) and ids <= table.keys()]
            if len(candidates) == 1:
                scopes.add(candidates[0])
    paragraph.xobj_id = next(iter(scopes), -1)


def install():
    from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting

    original = Typesetting.create_typesetting_units
    if getattr(original, "_pdf2zh_xobject_guard", False):
        return

    def create_typesetting_units(self, paragraph, fonts):
        restore_xobject_id(paragraph, fonts)
        return original(self, paragraph, fonts)

    create_typesetting_units._pdf2zh_xobject_guard = True
    Typesetting.create_typesetting_units = create_typesetting_units
