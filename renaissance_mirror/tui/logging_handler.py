"""A logging handler safe to use while a Textual app owns the terminal's alternate screen.

`logging.StreamHandler` writing straight to `sys.stderr` corrupts the display the instant a
background thread (e.g. `worker.BackgroundAnalyzer`, or any `@work(thread=True)` worker) logs
while Textual is actively rendering - the raw ANSI/cursor output gets interleaved with Textual's
own screen updates.

The natural fix looks like checking Textual's `active_app` contextvar to decide "is a Textual app
currently running", but that does NOT work here: contextvars are per-Task/per-context and do not
propagate into a plain `threading.Thread` (or `@work(thread=True)`, which also runs on a raw OS
thread) - so from inside any background thread, `active_app` reads back as unset even while the
app is very much running, and every log line would incorrectly fall through to the raw-print path.

Instead, `MirrorMenuApp` tracks itself via a plain, thread-safe class attribute
(`MirrorMenuApp._current`) set for the lifetime of the app, plus a `terminal_suspended` flag
toggled by `MirrorMenuApp.suspended_for_external_io()` for the times the terminal is genuinely
released (native dialogs, the camera app's own OpenCV window) and raw output is fine again.
"""
from __future__ import annotations

import logging
import sys


class TuiSafeLoggingHandler(logging.Handler):
    """Routes log records to the running `MirrorMenuApp`'s log view when it owns the terminal,
    and falls back to plain stderr output whenever no app is running or it's suspended."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:  # noqa: BLE001 - a formatting bug must never crash the caller's thread
            self.handleError(record)
            return

        app = self._active_app()
        if app is not None and not app.terminal_suspended:
            try:
                app.call_from_thread(app.log_message, message, record.levelno)
                return
            except Exception:  # noqa: BLE001 - app may be mid-shutdown; fall back to raw output
                pass

        self._raw_print(message)

    @staticmethod
    def _active_app():
        # Imported lazily: this module must stay importable even before the tui.app module (and
        # its heavier Textual import chain) has loaded.
        from .app import MirrorMenuApp

        return MirrorMenuApp._current

    @staticmethod
    def _raw_print(message: str) -> None:
        try:
            print(message, file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - a logging handler must never itself raise
            pass
