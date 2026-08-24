"""Interactive start menu: `python menu.py` - camera picker, batch photo processing, settings.

Heavy imports (ultralytics, model construction, reference-library loading) never happen just from
opening this menu - only once Camera or Batch mode is actually entered - so the menu itself opens
in well under a second.
"""
from __future__ import annotations

import logging

from renaissance_mirror.config import AppConfig
from renaissance_mirror.settings_store import apply_settings, load_settings
from renaissance_mirror.tui.app import MirrorMenuApp
from renaissance_mirror.tui.logging_handler import TuiSafeLoggingHandler


def configure_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    handler = TuiSafeLoggingHandler()
    handler.setFormatter(logging.Formatter("%(levelname)-8s %(name)s: %(message)s"))
    root.addHandler(handler)


def main() -> None:
    configure_logging()
    config = apply_settings(AppConfig(), load_settings())
    MirrorMenuApp(config).run()


if __name__ == "__main__":
    main()
