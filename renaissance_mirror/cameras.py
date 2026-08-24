"""Enumerates connected cameras for the TUI's camera-selection screen."""
from __future__ import annotations

from dataclasses import dataclass

import cv2


@dataclass
class CameraInfo:
    """A camera that was successfully opened and produced at least one frame."""

    index: int
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"Camera {self.index} ({self.width}x{self.height})"


def list_available_cameras(max_index: int = 5) -> list[CameraInfo]:
    """Probes indices 0..max_index-1, keeping only those that actually open and yield a frame.

    Each probe can stall briefly on Windows (DirectShow enumeration), so callers should run this
    off the UI thread (e.g. inside a Textual worker) rather than blocking on it directly.
    """
    cameras: list[CameraInfo] = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not capture.isOpened():
                continue
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            cameras.append(CameraInfo(index=index, width=width, height=height))
        finally:
            capture.release()
    return cameras
