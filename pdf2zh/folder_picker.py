"""Open a native folder dialog on the computer running the local workbench."""

import subprocess
import sys
from pathlib import Path


_MAC_PICKER = """
on run argv
    activate
    try
        set selectedFolder to choose folder with prompt "选择要批量翻译的书籍目录" default location (POSIX file (item 1 of argv))
        return POSIX path of selectedFolder
    on error number -128
        return ""
    end try
end run
"""

# Tk needs its own main thread, separate from Gradio's event workers.
_TK_PICKER = """
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
try:
    path = filedialog.askdirectory(parent=root, title="选择要批量翻译的书籍目录",
                                   initialdir=sys.argv[1], mustexist=True)
    sys.stdout.buffer.write(path.encode("utf-8"))
finally:
    root.destroy()
"""


def choose_folder(current):
    initial = Path(current).expanduser() if current else Path.home()
    if not initial.is_dir():
        initial = Path.home()
    if sys.platform == "darwin":
        command = ["/usr/bin/osascript", "-e", _MAC_PICKER, str(initial.resolve())]
    else:
        command = [sys.executable, "-c", _TK_PICKER, str(initial.resolve())]
    result = subprocess.run(command, capture_output=True, check=True, encoding="utf-8")
    path = result.stdout.removesuffix("\n") if sys.platform == "darwin" else result.stdout
    return str(Path(path)) if path else None
