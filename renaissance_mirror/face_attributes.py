"""Optional gender/emotion/face-similarity attributes for a detected face, via DeepFace.

All three signals are secondary to pose - `pose_similarity.PoseComparator` mixes them in at a
much lower weight than the pose match itself, and each can be disabled independently
(`AppConfig.match_gender` / `match_facial_expression` / `match_face_similarity`). The whole
module degrades to a clean no-op if the optional `deepface` dependency isn't installed (see
requirements-optional.txt), so the app keeps working with pose-only matching exactly as before.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .color_palette import ColorPalette
from .geometry import HEAD_KEYPOINT_NAMES
from .person import DetectedPerson

logger = logging.getLogger(__name__)

try:
    from deepface import DeepFace

    _DEEPFACE_AVAILABLE = True
except ImportError:
    DeepFace = None
    _DEEPFACE_AVAILABLE = False


@dataclass
class PersonAttributes:
    """Every secondary (non-pose) matching signal for one person, if determinable.

    `gender_scores` and `emotion_scores` are label -> probability mappings summing to ~1.0 (e.g.
    {"Man": 0.7, "Woman": 0.3}), from DeepFace. `face_embedding` is a unit-normalized
    face-recognition vector (cosine similarity between two of these says how alike the faces
    themselves look, independent of gender/emotion), also from DeepFace. `color_palette` is a
    small set of dominant clothing/appearance colors from `color_palette.ColorPaletteExtractor` -
    unlike the other three, it needs no ML model, just the person's segmentation mask. Any field
    is None when not computed (disabled, dependency missing, or no usable crop/mask).
    """

    gender_scores: dict[str, float] | None = None
    emotion_scores: dict[str, float] | None = None
    face_embedding: np.ndarray | None = None
    color_palette: ColorPalette | None = None


class FaceAttributeExtractor:
    """Crops a face region from head keypoints and runs DeepFace analysis on it.

    Gender/emotion (`DeepFace.analyze`) and the face-recognition embedding (`DeepFace.represent`)
    are two independent DeepFace pipelines, so they're requested as two separate calls - each
    skipped entirely when nothing that needs it is enabled.
    """

    def __init__(
        self,
        compute_gender: bool = True,
        compute_emotion: bool = True,
        compute_face_similarity: bool = True,
        confidence_threshold: float = 0.5,
        face_margin_ratio: float = 0.6,
    ):
        self._compute_gender = compute_gender
        self._compute_emotion = compute_emotion
        self._compute_face_similarity = compute_face_similarity
        self._confidence_threshold = confidence_threshold
        self._face_margin_ratio = face_margin_ratio
        self._warned_missing_dependency = False

    @property
    def _wants_anything(self) -> bool:
        return self._compute_gender or self._compute_emotion or self._compute_face_similarity

    @property
    def enabled(self) -> bool:
        """Whether analysis will actually run - both something is requested and the dependency exists."""
        return self._wants_anything and _DEEPFACE_AVAILABLE

    def extract(self, image: np.ndarray, person: DetectedPerson) -> PersonAttributes:
        # Always a fresh instance (never a shared/cached one) - callers such as
        # `person_attributes.PersonAttributeExtractor` fill in further fields on what's returned.
        if not self._wants_anything:
            return PersonAttributes()
        if not _DEEPFACE_AVAILABLE:
            self._warn_once()
            return PersonAttributes()

        face_crop = self._face_crop(image, person)
        if face_crop is None:
            return PersonAttributes()

        gender_scores = emotion_scores = None
        if self._compute_gender or self._compute_emotion:
            gender_scores, emotion_scores = self._analyze(face_crop)

        face_embedding = self._represent(face_crop) if self._compute_face_similarity else None

        return PersonAttributes(
            gender_scores=gender_scores, emotion_scores=emotion_scores, face_embedding=face_embedding
        )

    def _analyze(self, face_crop: np.ndarray) -> tuple[dict[str, float] | None, dict[str, float] | None]:
        actions = [name for name, on in (("gender", self._compute_gender), ("emotion", self._compute_emotion)) if on]
        try:
            result = DeepFace.analyze(
                face_crop, actions=actions, detector_backend="skip", enforce_detection=False, silent=True
            )
        except Exception:
            logger.debug("DeepFace gender/emotion analysis failed for a detected face; skipping.", exc_info=True)
            return None, None

        payload = result[0] if isinstance(result, list) else result
        gender_raw = payload.get("gender") if self._compute_gender else None
        emotion_raw = payload.get("emotion") if self._compute_emotion else None
        return (
            _normalize(gender_raw) if isinstance(gender_raw, dict) else None,
            _normalize(emotion_raw) if isinstance(emotion_raw, dict) else None,
        )

    def _represent(self, face_crop: np.ndarray) -> np.ndarray | None:
        try:
            result = DeepFace.represent(face_crop, detector_backend="skip", enforce_detection=False)
        except Exception:
            logger.debug("DeepFace face-embedding extraction failed for a detected face; skipping.", exc_info=True)
            return None
        if not result:
            return None

        payload = result[0] if isinstance(result, list) else result
        embedding = payload.get("embedding") if isinstance(payload, dict) else None
        if not embedding:
            return None

        vector = np.asarray(embedding, dtype=np.float64)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1e-9 else None

    def _face_crop(self, image: np.ndarray, person: DetectedPerson) -> np.ndarray | None:
        """A padded box around whichever head keypoints (eyes/ears/nose) are visible."""
        points = [person.visible_point(name, self._confidence_threshold) for name in HEAD_KEYPOINT_NAMES]
        points = [p for p in points if p is not None]
        if len(points) < 2:  # need at least a couple of face landmarks to trust a crop
            return None

        stacked = np.array(points)
        x0, y0 = stacked[:, 0].min(), stacked[:, 1].min()
        x1, y1 = stacked[:, 0].max(), stacked[:, 1].max()
        pad_x = max(x1 - x0, 1.0) * self._face_margin_ratio
        pad_y = max(y1 - y0, 1.0) * self._face_margin_ratio

        frame_height, frame_width = image.shape[:2]
        cx0, cy0 = int(max(0, x0 - pad_x)), int(max(0, y0 - pad_y))
        cx1, cy1 = int(min(frame_width, x1 + pad_x)), int(min(frame_height, y1 + pad_y))
        if cx1 - cx0 < 20 or cy1 - cy0 < 20:  # too small to be a useful face crop
            return None
        return image[cy0:cy1, cx0:cx1]

    def _warn_once(self) -> None:
        if not self._warned_missing_dependency:
            logger.warning(
                "Gender/emotion/face-similarity matching is enabled but the 'deepface' package isn't "
                "installed; skipping all of them (pose-only matching still works). "
                "Install with: pip install deepface"
            )
            self._warned_missing_dependency = True


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    """DeepFace returns 0-100 percentages; renormalize to a 0-1 probability distribution."""
    total = sum(scores.values())
    if total <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / total for key, value in scores.items()}
