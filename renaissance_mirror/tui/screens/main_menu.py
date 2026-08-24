"""The first screen shown: pick Live Camera Mode, Batch Process Photos, Settings, or Quit."""
from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, OptionList
from textual.widgets.option_list import Option

_LIVE_CAMERA = "live_camera"
_BATCH_PROCESS = "batch_process"
_SETTINGS = "settings"
_QUIT = "quit"


class MainMenuScreen(Screen):
    BINDINGS = [("q", "app.quit", "Quit")]

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield Label("Renaissance Pose Mirror", id="title")
            yield Label("Choose a mode", id="subtitle")
            yield OptionList(
                Option("Live Camera Mode", id=_LIVE_CAMERA),
                Option("Batch Process Photos", id=_BATCH_PROCESS),
                Option("Settings", id=_SETTINGS),
                Option("Quit", id=_QUIT),
            )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        option_id = event.option.id
        if option_id == _LIVE_CAMERA:
            from .camera_select import CameraSelectScreen

            self.app.push_screen(CameraSelectScreen())
        elif option_id == _BATCH_PROCESS:
            self._start_batch_process()
        elif option_id == _SETTINGS:
            from .settings import SettingsScreen

            self.app.push_screen(SettingsScreen())
        elif option_id == _QUIT:
            self.app.exit()

    def _start_batch_process(self) -> None:
        from ...native_dialogs import pick_folder

        with self.app.suspended_for_external_io():
            folder = pick_folder("Select a folder of photos to process")

        if folder is None:
            return

        from .batch_progress import BatchProgressScreen

        self.app.push_screen(BatchProgressScreen(folder))
