"""Extracts a small dominant-color palette from a detected person's segmentation mask.

Unlike gender/emotion/face-similarity (`face_attributes.py`), this needs no ML model - just the
person's own pixels (isolated via their mask) and k-means - so it's always available whenever a
mask is. Used as a secondary matching signal alongside those (see `person_attributes.py`).
"""
from __future__ import annotations

import cv2
import numpy as np

from .person import DetectedPerson

ColorPalette = list[tuple[np.ndarray, float]]  # (BGR color, fraction of the person's pixels)


class ColorPaletteExtractor:
    """Clusters a person's masked-out pixels into `palette_size` dominant BGR colors."""

    def __init__(self, palette_size: int = 4, min_pixels: int = 50):
        self._palette_size = palette_size
        self._min_pixels = min_pixels

    def extract(self, image: np.ndarray, person: DetectedPerson) -> ColorPalette | None:
        if person.mask is None:
            return None

        pixels = image[person.mask].astype(np.float32)
        if len(pixels) < max(self._min_pixels, self._palette_size):
            return None

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, self._palette_size, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS
        )
        counts = np.bincount(labels.flatten(), minlength=self._palette_size).astype(np.float64)
        total = counts.sum()
        if total <= 0:
            return None

        return [(centers[i], float(counts[i] / total)) for i in range(self._palette_size)]
