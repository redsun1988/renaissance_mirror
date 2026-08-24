"""Live camera application: real-time preview with contour highlighting, SPACE to save a collage."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable

import cv2
import numpy as np

from .config import AppConfig
from .pipeline import Pipeline, build_pipeline
from .worker import AnalysisResult, BackgroundAnalyzer

logger = logging.getLogger(__name__)

KEY_QUIT = {ord("q"), ord("Q"), 27}  # 27 == Esc
KEY_SAVE = ord(" ")


class RenaissanceMirrorApp:
    """Owns the camera loop: reads frames, submits them to a `BackgroundAnalyzer`, draws the
    latest available analysis as a contour overlay, and saves collages on SPACE."""

    def __init__(self, config: AppConfig, log: Callable[[str], None] | None = None):
        self._config = config
        self._pipeline: Pipeline = build_pipeline(config, log=log)
        self._analyzer = BackgroundAnalyzer(
            self._pipeline.detector,
            self._pipeline.feature_extractor,
            self._pipeline.comparator,
            self._pipeline.reference_library,
            config.analysis_interval_seconds,
            self._pipeline.attribute_extractor,
            refiner=self._pipeline.refiner,
        )
        self._capture: cv2.VideoCapture | None = None

    def run(self) -> None:
        self._capture = self._open_capture()
        self._analyzer.start()
        try:
            self._loop()
        finally:
            self._shutdown()

    def _open_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self._config.camera_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture = cv2.VideoCapture(self._config.camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera index {self._config.camera_index}.")
        if self._config.frame_width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
        if self._config.frame_height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
        return capture

    def _loop(self) -> None:
        window_name = self._config.window_name
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        last_analysis: AnalysisResult | None = None

        while True:
            ok, frame = self._capture.read()
            if not ok:
                logger.warning("Camera frame grab failed; stopping.")
                break

            if self._config.mirror_preview:
                frame = cv2.flip(frame, 1)

            self._analyzer.submit_frame(frame)
            latest = self._analyzer.latest_result()
            if latest is not None:
                last_analysis = latest

            display = self._render(frame, last_analysis)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in KEY_QUIT or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == KEY_SAVE:
                self._save_collage(frame, last_analysis)

    def _render(self, frame: np.ndarray, analysis: AnalysisResult | None) -> np.ndarray:
        display = frame.copy()
        if analysis is None or not analysis.camera_poses:
            return display

        for match in (analysis.match.assignments if analysis.match else []):
            camera_pose = analysis.camera_poses[match.camera_index]
            self._pipeline.contour_painter.paint(display, camera_pose.person, match.part_similarity)

        return display

    def _save_collage(self, frame: np.ndarray, analysis: AnalysisResult | None) -> None:
        collage = self._pipeline.collage_builder.build(frame, analysis)
        path = self._pipeline.collage_builder.save(collage, self._config.output_dir)
        logger.info("Saved collage to %s", path)
        preview = self._pipeline.collage_builder.fit_for_display(collage)
        cv2.imshow("Saved collage", preview)
        cv2.waitKey(1)

    def _shutdown(self) -> None:
        self._analyzer.stop()
        if self._capture is not None:
            self._capture.release()
        cv2.destroyAllWindows()
