"""Immutable per-book terminology and source-only paragraph references."""
import csv
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

# Scoped around a single translation call, including its cache lookup and retries.
current_reference = ContextVar("book_reference", default=None)
REFERENCE_ECHO = re.compile(r'["“]上一段原文["”]\s*[:：]|以下内容只作参考')


@contextmanager
def use_reference(value):
    token = current_reference.set(value)
    try:
        yield
    finally:
        current_reference.reset(token)


def cache_key(text):
    reference = current_reference.get()
    return json.dumps([reference, text], ensure_ascii=False) if reference else text


def reference_prompt(prompt, reference):
    if not reference:
        return prompt
    return ("以下内容只作参考，只输出待译内容的译文。命中指定术语时使用给定译词，"
            "并优先于自动提取的译法。\n" + json.dumps(reference, ensure_ascii=False)
            + "\n\n" + prompt)


def with_reference(prompt):
    return reference_prompt(prompt, current_reference.get())


def save_glossary(upload, storage, language):
    """Snapshot the parsed CSV, independent of the Gradio upload's lifetime."""
    entries = {}
    try:
        with Path(upload).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            headers = {"原词": "source", "原文": "source", "译词": "target", "译文": "target"}
            reader.fieldnames = [headers.get(k.strip().lower(), k.strip().lower())
                                 for k in reader.fieldnames or []]
            if not {"source", "target"} <= set(reader.fieldnames):
                raise ValueError("术语表需要 source,target 两列（或原词,译词）。")
            for row in reader:
                if row.get("tgt_lng") and row["tgt_lng"].strip().lower() != language.lower():
                    continue
                source, target = ((row[k] or "").strip() for k in ("source", "target"))
                if not source or not target or None in row:
                    raise ValueError(f"术语表第 {reader.line_num} 行格式有误。")
                key = source.casefold()
                if key in entries and entries[key][1] != target:
                    raise ValueError(f"术语表中「{source}」有多个译词。")
                entries[key] = (source, target)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("请使用 UTF-8 编码的 CSV 术语表。") from error
    if not entries:
        raise ValueError("术语表里没有适用于当前译文语言的词条。")
    data = json.dumps(sorted(entries.values()), ensure_ascii=False).encode()
    directory = Path(storage).resolve() / ".glossaries"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(data).hexdigest() + ".json")
    if not path.exists():
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    return str(path)


class ParagraphReferences:
    def __init__(self, state_path):
        self.path = Path(state_path)
        state = json.loads(self.path.read_text())
        self.previous = state["previous"]
        glossary = state.get("glossary")
        entries = json.loads(Path(glossary).read_text()) if glossary else []
        self.terms = []
        for source, target in entries:
            # Latin-script terms match whole words; CJK terms can touch other characters.
            pattern = r"\s+".join(re.escape(word) for word in source.split())
            if source[0].isascii() and source[0].isalnum():
                pattern = r"(?<![a-zA-Z0-9_])" + pattern
            if source[-1].isascii() and source[-1].isalnum():
                pattern += r"(?![a-zA-Z0-9_])"
            self.terms.append((re.compile(pattern, re.I), source, target))

    def advance(self, text):
        """Called in layout order, before parallel requests or PDF text mutations."""
        if not text or not text.strip() or re.fullmatch(r"\s*\{v\d+\}\s*", text):
            return ""
        matches = {source: target for pattern, source, target in self.terms if pattern.search(text)}
        fields = {}
        if self.previous:
            fields["上一段原文"] = self.previous
        if matches:
            fields["指定术语"] = matches
        self.previous = text.strip()
        return fields

    def save_tail(self):
        self.path.with_suffix(".tail").write_text(self.previous, encoding="utf-8")
