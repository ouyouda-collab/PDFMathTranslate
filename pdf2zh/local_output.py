"""Save completed translations beside an explicitly selected local source PDF."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


def digest(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.digest()


def source_path(value, uploaded=None):
    path = Path(value.strip().strip('\"\'')).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != '.pdf':
        raise ValueError('原书籍本地路径必须指向本机上存在的 PDF 文件。可在 Finder 中复制文件路径后粘贴。')
    if uploaded and digest(path) != digest(uploaded):
        raise ValueError('本地路径对应的 PDF 与上传文件不一致，请修正路径或移除上传文件后重试。')
    return path


def find_original(uploaded, library):
    """Resolve only a unique, byte-identical file in the user-selected library."""
    uploaded = Path(uploaded)
    root = Path(library).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('自动查找原书的目录不存在，请修正目录或填写原书籍完整路径。')
    matches = []
    expected = None
    for directory, folders, files in os.walk(root, followlinks=False):
        folders[:] = [name for name in folders if not name.startswith('.')]
        if uploaded.name not in files:
            continue
        candidate = Path(directory) / uploaded.name
        if candidate.is_symlink() or candidate.stat().st_size != uploaded.stat().st_size:
            continue
        if expected is None:
            expected = digest(uploaded)
        if digest(candidate) == expected:
            matches.append(candidate.resolve())
    if len(matches) > 1:
        raise ValueError('书籍目录中找到多个相同原文件，请填写原书籍完整路径以确定保存位置。')
    return matches[0] if matches else None


def save_beside_source(source, outputs, *, notify=None, cancelled=None):
    """Publish complete files atomically, preserving existing different editions."""
    from pdf2zh.disk_recovery import retry_disk_write
    source = Path(source)
    outputs = tuple(outputs)
    if notify is not None:
        return retry_disk_write(lambda: _publish(source, outputs), source.parent, notify, cancelled)
    return _publish(source, outputs)


def _publish(source, outputs):
    saved = []
    for kind, output in outputs:
        kind = {"mono": "仅中文", "dual": "双语"}.get(kind, kind)
        output = Path(output)
        expected = digest(output)
        base = source.with_name(f'{source.stem}-{kind}.pdf')
        if base.is_file() and digest(base) == expected:
            saved.append(base)
            continue
        fd, temporary = tempfile.mkstemp(prefix='.pdf2zh-', suffix='.tmp', dir=source.parent)
        try:
            with os.fdopen(fd, 'wb') as stream, output.open('rb') as incoming:
                shutil.copyfileobj(incoming, stream)
                stream.flush()
                os.fsync(stream.fileno())
            number = 0
            while True:
                suffix = '' if number == 0 else f'-{number}'
                target = source.with_name(f'{source.stem}-{kind}{suffix}.pdf')
                if target.exists() and target.is_file() and digest(target) == expected:
                    break
                try:
                    # Unlike replace(), link() never overwrites an existing file.
                    os.link(temporary, target)
                    break
                except FileExistsError:
                    number += 1
            saved.append(target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return saved
