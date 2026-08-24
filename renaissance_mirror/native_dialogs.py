"""Native Windows file dialogs, for use from inside `MirrorMenuApp.suspended_for_external_io()`."""
from __future__ import annotations

from pathlib import Path


def pick_folder(title: str = "Select folder", initial_dir: Path | None = None) -> Path | None:
    """Shows the native folder picker and blocks until the user chooses or cancels.

    Must be called while the TUI is suspended (not drawing to the alternate screen) - see
    `tui.app.MirrorMenuApp.suspended_for_external_io`. Returns None if the user cancelled.
    """
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        selected = filedialog.askdirectory(
            title=title, initialdir=str(initial_dir) if initial_dir else None, mustexist=True
        )
    finally:
        root.destroy()

    return Path(selected) if selected else None
