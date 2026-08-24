"""Editable subset of `AppConfig` (see `settings_store.CURATED_FIELDS`), persisted to settings.json."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Label, Switch

from ...config import AppConfig
from ...settings_store import config_to_settings, save_settings

try:
    import deepface  # noqa: F401

    _DEEPFACE_AVAILABLE = True
except ImportError:
    _DEEPFACE_AVAILABLE = False


class SettingsScreen(Screen):
    BINDINGS = [("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        config = self.app.config
        yield Header()
        with VerticalScroll():
            yield Label("Settings", id="title")

            yield Label("References folder")
            yield Input(value=str(config.references_dir), id="references_dir")
            yield Label("Output folder")
            yield Input(value=str(config.output_dir), id="output_dir")

            yield Label("Analysis interval (seconds)")
            yield Input(value=str(config.analysis_interval_seconds), id="analysis_interval_seconds")

            with Horizontal(classes="field-row"):
                yield Label("Mirror preview")
                yield Switch(value=config.mirror_preview, id="mirror_preview")
            with Horizontal(classes="field-row"):
                yield Label("Zoom-and-refine crops")
                yield Switch(value=config.refine_person_crops, id="refine_person_crops")
            with Horizontal(classes="field-row"):
                yield Label("Vertical collage layout")
                yield Switch(value=config.collage_layout == "vertical", id="vertical_layout")

            suffix = "" if _DEEPFACE_AVAILABLE else " (needs: pip install deepface)"
            with Horizontal(classes="field-row"):
                yield Label(f"Match gender{suffix}")
                yield Switch(value=config.match_gender, id="match_gender")
            with Horizontal(classes="field-row"):
                yield Label(f"Match facial expression{suffix}")
                yield Switch(value=config.match_facial_expression, id="match_facial_expression")
            with Horizontal(classes="field-row"):
                yield Label(f"Match face similarity{suffix}")
                yield Switch(value=config.match_face_similarity, id="match_face_similarity")
            with Horizontal(classes="field-row"):
                yield Label("Match dominant colors")
                yield Switch(value=config.match_color, id="color_switch")

            yield Label("Device (auto / cpu / cuda:0)")
            yield Input(value=config.device, id="device")

            with Horizontal():
                yield Button("Save", id="save", classes="-primary")
                yield Button("Reset to defaults", id="reset")
                yield Button("Back", id="back")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save":
            self._save()
        elif event.button.id == "reset":
            self._reset()
        elif event.button.id == "back":
            self.app.pop_screen()

    def _save(self) -> None:
        config = self.app.config
        config = replace(
            config,
            references_dir=Path(self.query_one("#references_dir", Input).value or "references"),
            output_dir=Path(self.query_one("#output_dir", Input).value or "output"),
            analysis_interval_seconds=_safe_float(
                self.query_one("#analysis_interval_seconds", Input).value, config.analysis_interval_seconds
            ),
            mirror_preview=self.query_one("#mirror_preview", Switch).value,
            refine_person_crops=self.query_one("#refine_person_crops", Switch).value,
            collage_layout="vertical" if self.query_one("#vertical_layout", Switch).value else "horizontal",
            match_gender=self.query_one("#match_gender", Switch).value,
            match_facial_expression=self.query_one("#match_facial_expression", Switch).value,
            match_face_similarity=self.query_one("#match_face_similarity", Switch).value,
            match_color=self.query_one("#color_switch", Switch).value,
            device=self.query_one("#device", Input).value or "auto",
        )
        self.app.config = config
        save_settings(config_to_settings(config))
        self.app.notify("Settings saved.")

    def _reset(self) -> None:
        self.app.config = AppConfig()
        self.app.pop_screen()
        self.app.push_screen(SettingsScreen())


def _safe_float(text: str, fallback: float) -> float:
    try:
        return float(text)
    except ValueError:
        return fallback
