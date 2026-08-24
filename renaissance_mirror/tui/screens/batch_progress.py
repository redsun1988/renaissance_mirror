"""Builds the pipeline, then runs `BatchProcessor` over a chosen folder, streaming progress."""
from __future__ import annotations

from pathlib import Path

from textual import work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Log, ProgressBar

from ...batch_processor import BatchProcessor, BatchResult
from ...pipeline import build_pipeline


class BatchProgressScreen(Screen):
    BINDINGS = [("escape", "app.pop_screen", "Back")]

    def __init__(self, folder: Path):
        super().__init__()
        self._folder = folder
        self._cancelled = False

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield Label(f"Processing: {self._folder}", id="title")
            yield ProgressBar(id="progress", show_eta=False)
            yield Log(id="log_view")
        yield Footer()

    def on_mount(self) -> None:
        self._run_batch()

    def action_pop_screen(self) -> None:
        self._cancelled = True
        self.app.pop_screen()

    @work(thread=True)
    def _run_batch(self) -> None:
        try:
            self._run_batch_unsafe()
        except Exception as exc:  # noqa: BLE001 - a crash here must not take the whole TUI down
            self.app.call_from_thread(self._log, f"Batch processing failed: {exc}")

    def _run_batch_unsafe(self) -> None:
        self.app.call_from_thread(self._log, "Loading models & reference library...")
        pipeline = build_pipeline(self.app.config, log=lambda message: self.app.call_from_thread(self._log, message))
        processor = BatchProcessor(pipeline)

        images = sorted(
            p
            for p in self._folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not images:
            self.app.call_from_thread(self._log, "No image files found in that folder.")
            return

        self.app.call_from_thread(self._set_total, len(images))

        results = processor.process_folder(
            self._folder,
            self.app.config.output_dir,
            progress_callback=self._on_progress,
            should_cancel=lambda: self._cancelled,
        )

        saved = sum(1 for r in results if r.collage_path is not None)
        self.app.call_from_thread(
            self._log, f"Done: {len(results)} photo(s) processed, {saved} collage(s) saved to {self.app.config.output_dir}."
        )

    def _on_progress(self, index: int, total: int, path: Path, result: BatchResult) -> None:
        if result.error:
            message = f"[{index}/{total}] {path.name}: {result.error}"
        else:
            reference_name = result.matched_reference.name if result.matched_reference else "no match"
            message = f"[{index}/{total}] {path.name}: {result.people_found} person(s) -> {reference_name}"
        self.app.call_from_thread(self._log, message)
        self.app.call_from_thread(self._advance)

    def _set_total(self, total: int) -> None:
        self.query_one("#progress", ProgressBar).update(total=total)

    def _advance(self) -> None:
        self.query_one("#progress", ProgressBar).advance(1)

    def _log(self, message: str) -> None:
        self.query_one("#log_view", Log).write_line(message)
