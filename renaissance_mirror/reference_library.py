"""Loading and precomputing poses for the Renaissance reference images."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .person_attributes import PersonAttributeExtractor
from .pose_model import PersonDetector
from .pose_similarity import PersonPose, PoseComparator, PoseFeatureExtractor, SceneMatch
from .reference_cache import ReferenceCache

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ReferenceImage:
    """One reference painting with its people and poses precomputed once at startup."""

    name: str
    path: Path
    image_bgr: np.ndarray
    people: list[PersonPose]


class ReferenceLibrary:
    """The set of Renaissance reference images available for matching."""

    def __init__(self, images: list[ReferenceImage]):
        self._images = images

    def __len__(self) -> int:
        return len(self._images)

    def __iter__(self):
        return iter(self._images)

    @property
    def is_empty(self) -> bool:
        return not self._images

    def find_best_match(
        self, camera_poses: list[PersonPose], comparator: PoseComparator
    ) -> tuple[ReferenceImage | None, SceneMatch | None]:
        """The reference image whose people best match `camera_poses`, by lowest `SceneMatch.total_score`.

        Shared by the live analyzer (`worker.BackgroundAnalyzer`) and batch processing
        (`batch_processor.BatchProcessor`) so both use the exact same matching logic.
        """
        if not camera_poses:
            return None, None

        best_reference: ReferenceImage | None = None
        best_match: SceneMatch | None = None
        best_score = math.inf

        for reference in self._images:
            match = comparator.match_scene(camera_poses, reference.people)
            if match.total_score < best_score:
                best_score, best_reference, best_match = match.total_score, reference, match

        return best_reference, best_match

    @classmethod
    def load(
        cls,
        directory: Path,
        detector: PersonDetector,
        feature_extractor: PoseFeatureExtractor,
        attribute_extractor: PersonAttributeExtractor,
        cache: ReferenceCache | None = None,
    ) -> "ReferenceLibrary":
        """Scans `directory` for images, running detection once per image (not real-time
        constrained) - unless `cache` already has that exact image (by path/size/mtime and
        detection settings), in which case the cached result is reused instead.
        """
        directory.mkdir(parents=True, exist_ok=True)
        images: list[ReferenceImage] = []
        try:
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                image = cv2.imread(str(path))
                if image is None:
                    logger.warning("Could not read reference image %s; skipping.", path.name)
                    continue

                poses = cache.get(path) if cache is not None else None
                if poses is None:
                    people = detector.detect(image)
                    poses = [
                        PersonPose(person, feature_extractor.extract(person), attribute_extractor.extract(image, person))
                        for person in people
                    ]
                    if cache is not None:
                        cache.put(path, poses)

                if not poses:
                    logger.warning("No person detected in reference image %s; skipping.", path.name)
                    continue

                images.append(ReferenceImage(name=path.stem, path=path, image_bgr=image, people=poses))
                logger.info("Loaded reference '%s' with %d person(s).", path.stem, len(poses))
        finally:
            if cache is not None:
                cache.flush()  # hit/miss counts are reported by whoever constructed the cache

        return cls(images)
