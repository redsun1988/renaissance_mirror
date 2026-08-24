"""Background thread that runs the comparatively slow pose+segmentation analysis at a fixed cadence."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .person_attributes import PersonAttributeExtractor
from .person_refiner import PersonRefiner
from .pose_model import PersonDetector
from .pose_similarity import PersonPose, PoseComparator, PoseFeatureExtractor, SceneMatch
from .reference_library import ReferenceImage, ReferenceLibrary

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """The outcome of one analysis cycle: detected people and their best-matching reference."""

    timestamp: float
    camera_poses: list[PersonPose] = field(default_factory=list)
    reference: ReferenceImage | None = None
    match: SceneMatch | None = None


class BackgroundAnalyzer:
    """Owns a daemon thread that analyzes at most one frame per `interval_seconds`.

    The display loop calls `submit_frame` every tick and `latest_result` to
    read whatever was last computed, without ever blocking on inference -
    this is what keeps the camera preview real-time regardless of how long
    a YOLO pose+segmentation+matching cycle takes.
    """

    def __init__(
        self,
        detector: PersonDetector,
        feature_extractor: PoseFeatureExtractor,
        comparator: PoseComparator,
        reference_library: ReferenceLibrary,
        interval_seconds: float,
        attribute_extractor: PersonAttributeExtractor,
        refiner: PersonRefiner | None = None,
    ):
        self._detector = detector
        self._feature_extractor = feature_extractor
        self._comparator = comparator
        self._reference_library = reference_library
        self._interval_seconds = interval_seconds
        self._attribute_extractor = attribute_extractor
        self._refiner = refiner

        self._result_lock = threading.Lock()
        self._latest_result: AnalysisResult | None = None

        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None

        self._new_frame_available = threading.Event()
        self._stop_requested = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pose-analyzer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested.set()
        self._new_frame_available.set()
        self._thread.join(timeout=2.0)

    def submit_frame(self, frame: np.ndarray) -> None:
        """Called every display tick; the analyzer will pick up the latest frame at its own pace."""
        with self._frame_lock:
            self._latest_frame = frame
        self._new_frame_available.set()

    def latest_result(self) -> AnalysisResult | None:
        with self._result_lock:
            return self._latest_result

    def _run(self) -> None:
        while not self._stop_requested.is_set():
            self._new_frame_available.wait(timeout=self._interval_seconds)
            self._new_frame_available.clear()
            if self._stop_requested.is_set():
                return

            with self._frame_lock:
                frame = self._latest_frame

            if frame is None:
                continue

            cycle_start = time.monotonic()
            try:
                result = self._analyze(frame)
            except Exception:
                logger.exception("Pose analysis cycle failed; keeping the previous result.")
                continue

            with self._result_lock:
                self._latest_result = result

            remaining = self._interval_seconds - (time.monotonic() - cycle_start)
            if remaining > 0:
                time.sleep(remaining)

    def _analyze(self, frame: np.ndarray) -> AnalysisResult:
        people = self._detector.detect(frame)
        if self._refiner is not None:
            people = self._refiner.refine(frame, people)
        camera_poses = [
            PersonPose(
                person,
                self._feature_extractor.extract(person),
                self._attribute_extractor.extract(frame, person),
            )
            for person in people
        ]

        best_reference, best_match = self._reference_library.find_best_match(camera_poses, self._comparator)

        return AnalysisResult(
            timestamp=time.time(), camera_poses=camera_poses, reference=best_reference, match=best_match
        )
