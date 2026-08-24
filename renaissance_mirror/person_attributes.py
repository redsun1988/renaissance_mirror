"""Combines every secondary matching signal - gender/emotion/face-similarity (DeepFace, optional)
and color palette (always available) - into one `PersonAttributes` per person, via one call.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .color_palette import ColorPaletteExtractor
from .face_attributes import FaceAttributeExtractor, PersonAttributes
from .person import DetectedPerson


class PersonAttributeExtractor:
    """The single extractor `worker.py`/`batch_processor.py`/`reference_library.py` call."""

    def __init__(self, face_extractor: FaceAttributeExtractor, color_extractor: ColorPaletteExtractor | None):
        self._face_extractor = face_extractor
        self._color_extractor = color_extractor

    def extract(self, image: np.ndarray, person: DetectedPerson) -> PersonAttributes:
        attributes = self._face_extractor.extract(image, person)
        if self._color_extractor is None:
            return attributes
        # `replace` rather than mutating in place - `attributes` could in principle be an object
        # the face extractor shares/reuses internally, and this must never touch that.
        return replace(attributes, color_palette=self._color_extractor.extract(image, person))
