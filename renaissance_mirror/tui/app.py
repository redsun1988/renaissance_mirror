"""Root Textual application for the Renaissance Pose Mirror start menu."""
from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from textual.app import App
from textual.widgets import Log

from ..config import AppConfig

logger = logging.getLogger(__name__)


class MirrorMenuApp(App):
    """Holds the live `AppConfig` for the session and hosts every menu screen.

    `_current` and `terminal_suspended` exist specifically so `logging_handler.TuiSafeLoggingHandler`
    can find the running app and know whether it's safe to route log lines into it, from any
    thread - see that module's docstring for why a Textual contextvar can't be used instead.
    """

    CSS_PATH = "theme.tcss"
    TITLE = "Renaissance Pose Mirror"

    _current: "MirrorMenuApp | None" = None
    _current_lock = threading.Lock()

    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        self.terminal_suspended = False

    def on_mount(self) -> None:
        with MirrorMenuApp._current_lock:
            MirrorMenuApp._current = self
        from .screens.main_menu import MainMenuScreen

        self.push_screen(MainMenuScreen())

    def on_unmount(self) -> None:
        with MirrorMenuApp._current_lock:
            if MirrorMenuApp._current is self:
                MirrorMenuApp._current = None

    def log_message(self, message: str, levelno: int) -> None:
        """Called (via `call_from_thread`) by `TuiSafeLoggingHandler` on the UI thread."""
        try:
            log_view = self.query_one("#log_view", Log)
        except Exception:  # noqa: BLE001 - the current screen may not have a Log widget at all
            if levelno >= logging.WARNING:
                self.notify(message, severity="warning" if levelno < logging.ERROR else "error")
            return
        log_view.write_line(message)

    @contextmanager
    def suspended_for_external_io(self) -> Iterator[None]:
        """Releases the terminal for the duration of a blocking native operation (a `tkinter`
        dialog, or running the OpenCV-windowed camera app synchronously) and restores it after.
        While suspended, `TuiSafeLoggingHandler` falls back to plain stderr output, which is
        correct here since the terminal genuinely isn't showing the Textual UI at that moment.
        """
        self.terminal_suspended = True
        try:
            with self.suspend():
                yield
        finally:
            self.terminal_suspended = False


def run_menu(config: AppConfig | None = None) -> None:
    MirrorMenuApp(config or AppConfig()).run()
