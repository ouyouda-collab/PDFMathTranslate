"""Attach immutable source references to BabelDOC's single and batched requests."""
from contextvars import ContextVar
from functools import wraps
import json
import os

from pdf2zh.book_reference import ParagraphReferences, use_reference, with_reference


def install():
    state_path = os.environ.get("PDF2ZH_BOOK_REFERENCE_FILE")
    if not state_path:
        return
    from babeldoc.format.pdf.document_il.midend.il_translator import ILTranslator
    from babeldoc.format.pdf.document_il.midend.il_translator_llm_only import ILTranslatorLLMOnly

    if getattr(ILTranslator.translate, "_book_references", False):
        return
    batch_references = ContextVar("batch_paragraph_references", default=None)

    def index_document(original):
        @wraps(original)
        def translate(self, docs):
            book = ParagraphReferences(state_path)
            references = {id(para): book.advance(para.unicode)
                          for page in docs.page for para in page.pdf_paragraph}
            self.book_references = references
            if isinstance(self, ILTranslatorLLMOnly):
                self.il_translator.book_references = references
            result = original(self, docs)
            book.save_tail()
            return result
        translate._book_references = True
        return translate

    ILTranslator.translate = index_document(ILTranslator.translate)
    ILTranslatorLLMOnly.translate = index_document(ILTranslatorLLMOnly.translate)

    single = ILTranslator.translate_paragraph
    @wraps(single)
    def translate_single(self, paragraph, *args, **kwargs):
        with use_reference(self.book_references[id(paragraph)]):
            return single(self, paragraph, *args, **kwargs)
    ILTranslator.translate_paragraph = translate_single

    single_prompt = ILTranslator.generate_prompt_for_llm
    @wraps(single_prompt)
    def prompt(self, *args, **kwargs):
        return with_reference(single_prompt(self, *args, **kwargs))
    ILTranslator.generate_prompt_for_llm = prompt

    batch = ILTranslatorLLMOnly.translate_paragraph
    @wraps(batch)
    def translate_batch(self, *args, **kwargs):
        token = batch_references.set([])
        try:
            return batch(self, *args, **kwargs)
        finally:
            batch_references.reset(token)
    ILTranslatorLLMOnly.translate_paragraph = translate_batch

    prepare = ILTranslator.pre_translate_paragraph
    @wraps(prepare)
    def prepare_paragraph(self, paragraph, *args, **kwargs):
        result = prepare(self, paragraph, *args, **kwargs)
        refs = batch_references.get()
        if refs is not None and result[0] is not None:
            refs.append(self.book_references[id(paragraph)])
        return result
    ILTranslator.pre_translate_paragraph = prepare_paragraph

    build = ILTranslatorLLMOnly._build_llm_prompt
    @wraps(build)
    def build_prompt(self, json_input_str, **kwargs):
        items = json.loads(json_input_str)
        for item, ref in zip(items, batch_references.get(), strict=True):
            if ref:
                item["reference_only"] = ref
        prompt = build(self, json_input_str=json.dumps(items, ensure_ascii=False), **kwargs)
        return ("Use each reference_only field only for its own input. Never output reference "
                "text. Use its specified target terms in preference to automatically extracted "
                "glossaries.\n" + prompt)
    ILTranslatorLLMOnly._build_llm_prompt = build_prompt
