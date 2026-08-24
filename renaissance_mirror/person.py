"""Data holder for one detected person: keypoints, bounding box, and segmentation mask."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Keypoint

BoundingBox = tuple[float, float, float, float]


@dataclass
class DetectedPerson:
    """One person as seen by the detector, before any pose comparison happens."""

    keypoints: dict[str, Keypoint]
    bbox: BoundingBox
    mask: np.ndarray | None = None  # boolean, full image resolution; None if no matching segmentation mask was found
    crop_region: BoundingBox | None = None  # tight region (full-frame coords) zoomed into for refinement, if any

    def visible_point(self, name: str, confidence_threshold: float) -> np.ndarray | None:
        """Returns the (x, y) position of a keypoint, or None if it is missing/out of frame."""
        keypoint = self.keypoints.get(name)
        if keypoint is None or keypoint.confidence < confidence_threshold:
            return None
        return np.array([keypoint.x, keypoint.y], dtype=np.float64)
