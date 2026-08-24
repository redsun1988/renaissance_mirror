"""Runs the detect -> match -> collage pipeline over every photo in a folder (no camera loop)."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .pipeline import Pipeline
from .pose_similarity import PersonPose
from .reference_library import ReferenceImage, SUPPORTED_IMAGE_EXTENSIONS
from .worker import AnalysisResult

logger = logging.getLogger(__name__)


@dataclass
class BatchResult:
    """The outcome of processing a single photo."""

    source_path: Path
    people_found: int = 0
    matched_reference: ReferenceImage | None = None
    collage_path: Path | None = None
    error: str | None = None


ProgressCallback = Callable[[int, int, Path, BatchResult], None]


def iter_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)


class BatchProcessor:
    """Processes every image in a folder using an already-built `Pipeline`."""

    def __init__(self, pipeline: Pipeline):
        self._pipeline = pipeline

    def process_folder(
        self,
        folder: Path,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[BatchResult]:
        paths = iter_images(folder)
        results: list[BatchResult] = []

        for index, path in enumerate(paths, start=1):
            if should_cancel is not None and should_cancel():
                break
            result = self._process_one(path, output_dir)
            results.append(result)
            if progress_callback is not None:
                progress_callback(index, len(paths), path, result)

        return results

    def _process_one(self, path: Path, output_dir: Path) -> BatchResult:
        try:
            image = cv2.imread(str(path))
            if image is None:
                return BatchResult(source_path=path, error="Could not read image file.")

            people = self._pipeline.detector.detect(image)
            if self._pipeline.refiner is not None:
                people = self._pipeline.refiner.refine(image, people)

            camera_poses = [
                PersonPose(
                    person,
                    self._pipeline.feature_extractor.extract(person),
                    self._pipeline.attribute_extractor.extract(image, person),
                )
                for person in people
            ]

            if not camera_poses:
                return BatchResult(source_path=path, people_found=0, error="No person detected.")

            reference, match = self._pipeline.reference_library.find_best_match(
                camera_poses, self._pipeline.comparator
            )
            analysis = AnalysisResult(timestamp=0.0, camera_poses=camera_poses, reference=reference, match=match)

            collage = self._pipeline.collage_builder.build(image, analysis)
            collage_path = self._pipeline.collage_builder.save(collage, output_dir, source_name=path.stem)

            return BatchResult(
                source_path=path,
                people_found=len(camera_poses),
                matched_reference=reference,
                collage_path=collage_path,
            )
        except Exception as exc:  # noqa: BLE001 - one bad photo must never abort the whole batch
            logger.exception("Failed to process %s", path)
            return BatchResult(source_path=path, error=str(exc))
