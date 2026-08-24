"""Lists connected cameras (probed in a worker, since enumeration can stall on Windows) and,
once one is chosen, suspends the TUI and runs the live camera app synchronously."""
from __future__ import annotations

from dataclasses import replace

from textual import work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, LoadingIndicator, OptionList
from textual.widgets.option_list import Option

from ...cameras import CameraInfo, list_available_cameras

_BACK = "back"


class CameraSelectScreen(Screen):
    BINDINGS = [("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield Label("Select a camera", id="title")
            yield LoadingIndicator(id="loading")
            yield OptionList(id="camera_list")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#camera_list", OptionList).display = False
        self._probe_cameras()

    @work(thread=True)
    def _probe_cameras(self) -> None:
        cameras = list_available_cameras()
        self.app.call_from_thread(self._show_cameras, cameras)

    def _show_cameras(self, cameras: list[CameraInfo]) -> None:
        self.query_one("#loading", LoadingIndicator).display = False
        option_list = self.query_one("#camera_list", OptionList)
        option_list.display = True

        if not cameras:
            option_list.add_option(Option("No cameras found - press Esc to go back", id=_BACK))
        else:
            for camera in cameras:
                option_list.add_option(Option(camera.label, id=str(camera.index)))
            option_list.add_option(Option("Back", id=_BACK))
        option_list.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        option_id = event.option.id
        if option_id == _BACK or option_id is None:
            self.app.pop_screen()
            return

        self._run_camera_app(int(option_id))

    def _run_camera_app(self, camera_index: int) -> None:
        from ...app import RenaissanceMirrorApp

        config = replace(self.app.config, camera_index=camera_index)
        with self.app.suspended_for_external_io():
            try:
                RenaissanceMirrorApp(config, log=print).run()
            except Exception as exc:  # noqa: BLE001 - keep the menu alive even if the camera app crashes
                print(f"Camera mode failed: {exc}")
                input("Press Enter to return to the menu...")

        self.app.notify("Returned from camera mode.")
