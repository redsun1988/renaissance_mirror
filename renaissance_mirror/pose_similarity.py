"""Pose feature extraction and similarity/matching between people."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .body_parts import BodyPart
from .color_palette import ColorPalette
from .face_attributes import PersonAttributes
from .geometry import HEAD_KEYPOINT_NAMES, UP_VECTOR, angle_at, angular_difference, signed_angle_between
from .person import DetectedPerson

PoseFeatures = dict[BodyPart, float | None]


class PoseFeatureExtractor:
    """Computes one rotation- and scale-invariant angle per body part from keypoints.

    Every feature is `None` whenever a keypoint it depends on is missing or
    below the confidence threshold (out of frame / occluded), so that
    downstream comparisons naturally ignore body parts that aren't visible.
    """

    def __init__(self, confidence_threshold: float = 0.5):
        self._confidence_threshold = confidence_threshold

    def extract(self, person: DetectedPerson) -> PoseFeatures:
        def point(name: str) -> np.ndarray | None:
            return person.visible_point(name, self._confidence_threshold)

        left_shoulder, right_shoulder = point("left_shoulder"), point("right_shoulder")
        left_hip, right_hip = point("left_hip"), point("right_hip")
        shoulder_center = _midpoint(left_shoulder, right_shoulder)
        hip_center = _midpoint(left_hip, right_hip)
        head_center = _mean_point(point(name) for name in HEAD_KEYPOINT_NAMES)

        # The torso axis anchors every limb-orientation feature. Degrade gracefully as fewer
        # landmarks are visible instead of losing the whole torso/head/upper-limb group whenever
        # the hips are out of frame (a very common webcam framing).
        measured_torso_axis = _measured_torso_axis(shoulder_center, hip_center, left_shoulder, right_shoulder)
        reference_axis = UP_VECTOR if measured_torso_axis is None else measured_torso_axis

        return {
            # TORSO measures the axis itself, so it must stay None when no axis could be
            # measured at all - falling back to UP_VECTOR here would fabricate an "upright"
            # reading instead of honestly reporting "unknown".
            BodyPart.TORSO: signed_angle_between(measured_torso_axis, UP_VECTOR),
            BodyPart.HEAD: self._orientation(shoulder_center, head_center, reference_axis),
            BodyPart.LEFT_UPPER_ARM: self._orientation(left_shoulder, point("left_elbow"), reference_axis),
            BodyPart.RIGHT_UPPER_ARM: self._orientation(right_shoulder, point("right_elbow"), reference_axis),
            BodyPart.LEFT_LOWER_ARM: angle_at(left_shoulder, point("left_elbow"), point("left_wrist")),
            BodyPart.RIGHT_LOWER_ARM: angle_at(right_shoulder, point("right_elbow"), point("right_wrist")),
            BodyPart.LEFT_UPPER_LEG: self._orientation(left_hip, point("left_knee"), reference_axis),
            BodyPart.RIGHT_UPPER_LEG: self._orientation(right_hip, point("right_knee"), reference_axis),
            BodyPart.LEFT_LOWER_LEG: angle_at(left_hip, point("left_knee"), point("left_ankle")),
            BodyPart.RIGHT_LOWER_LEG: angle_at(right_hip, point("right_knee"), point("right_ankle")),
        }

    @staticmethod
    def _orientation(
        origin: np.ndarray | None, target: np.ndarray | None, reference_vector: np.ndarray | None
    ) -> float | None:
        if origin is None or target is None or reference_vector is None:
            return None
        return signed_angle_between(target - origin, reference_vector)


def _midpoint(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    return None if a is None or b is None else (a + b) / 2.0


def _mean_point(points) -> np.ndarray | None:
    values = [p for p in points if p is not None]
    return None if not values else np.mean(values, axis=0)


def _measured_torso_axis(
    shoulder_center: np.ndarray | None,
    hip_center: np.ndarray | None,
    left_shoulder: np.ndarray | None,
    right_shoulder: np.ndarray | None,
) -> np.ndarray | None:
    """The torso's "up" direction, degrading gracefully as landmarks go out of frame.

    Tier 1 (best): the real hip-to-shoulder vector.
    Tier 2: hips aren't visible, but both shoulders are - approximate the axis as the
    perpendicular to the shoulder line. Less robust to genuine forward/backward lean (which
    shoulders alone can't reveal), but a solid proxy for typical near-frontal poses.
    Returns None (tier 3, handled by the caller) if neither can be derived - i.e. there is no
    anatomical basis for a torso axis at all.
    """
    if shoulder_center is not None and hip_center is not None:
        return shoulder_center - hip_center
    if left_shoulder is not None and right_shoulder is not None:
        return _shoulder_line_perpendicular(left_shoulder, right_shoulder)
    return None


def _shoulder_line_perpendicular(left_shoulder: np.ndarray, right_shoulder: np.ndarray) -> np.ndarray:
    """Perpendicular to the shoulder line, oriented upward (image y grows downward)."""
    shoulder_line = right_shoulder - left_shoulder
    candidate = np.array([-shoulder_line[1], shoulder_line[0]])
    return candidate if candidate[1] < 0 else -candidate


def _distribution_distance(a: dict[str, float] | None, b: dict[str, float] | None) -> float | None:
    """Total-variation distance between two label -> probability distributions, in [0, 1].

    None if either distribution is unavailable, so the caller can drop this signal entirely
    rather than treating "unknown" as "maximally different". 0 means identical distributions
    (e.g. same gender split, or same emotion mix), 1 means fully disjoint.
    """
    if a is None or b is None:
        return None
    keys = set(a) | set(b)
    if not keys:
        return None
    return sum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in keys) / 2.0


def _embedding_distance(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Cosine distance between two unit-normalized face-recognition embeddings, rescaled to [0, 1].

    None if either embedding is unavailable. 0 means the two faces look identical to the
    recognition model, 1 means maximally dissimilar - this is about facial resemblance
    (identity), independent of the gender/emotion distributions above.
    """
    if a is None or b is None:
        return None
    cosine_similarity = float(np.dot(a, b))
    return float(np.clip((1.0 - cosine_similarity) / 2.0, 0.0, 1.0))


def _palette_distance(a: ColorPalette | None, b: ColorPalette | None) -> float | None:
    """Optimally pairs up two people's dominant colors (Hungarian algorithm, same tool used for
    matching whole scenes below) and averages the pair distances, weighted by how prominent each
    matched color is in either person - a lucky match on a tiny accent color counts for less than
    a match on each person's dominant color. Distance is normalized to [0, 1]; None if either
    palette is unavailable (e.g. no segmentation mask for that person).
    """
    if not a or not b:
        return None

    colors_a = np.array([color for color, _ in a])
    colors_b = np.array([color for color, _ in b])
    weights_a = np.array([weight for _, weight in a])
    weights_b = np.array([weight for _, weight in b])

    max_distance = 255.0 * (3.0**0.5)  # largest possible BGR Euclidean distance
    distances = np.linalg.norm(colors_a[:, None, :] - colors_b[None, :, :], axis=2) / max_distance

    row_indices, col_indices = linear_sum_assignment(distances)
    matched_distances = distances[row_indices, col_indices]
    pair_weights = np.minimum(weights_a[row_indices], weights_b[col_indices])

    if pair_weights.sum() <= 0:
        return float(matched_distances.mean())
    return float(np.average(matched_distances, weights=pair_weights))


@dataclass
class PersonPose:
    """A detected person paired with its precomputed pose features and (optional) face attributes."""

    person: DetectedPerson
    features: PoseFeatures
    attributes: PersonAttributes = field(default_factory=PersonAttributes)


@dataclass
class PersonMatch:
    """One camera person matched to one reference person, with per-part similarity."""

    camera_index: int
    reference_index: int
    part_similarity: dict[BodyPart, float | None]


@dataclass
class SceneMatch:
    """The result of matching every person in a camera frame to a reference image."""

    total_score: float  # lower is a better match; math.inf means "not comparable"
    assignments: list[PersonMatch] = field(default_factory=list)


class PoseComparator:
    """Compares individual poses and matches whole scenes (multiple people) optimally.

    Pose is always the dominant signal. Gender, facial-expression, face-similarity, and color
    agreement are optional, secondary adjustments - each mixed in at its own (much smaller)
    weight only when enabled and actually available for both people, via `combined_distance`.
    """

    def __init__(
        self,
        max_angle_difference_deg: float = 90.0,
        count_penalty_weight: float = 0.15,
        match_gender: bool = True,
        match_facial_expression: bool = True,
        match_face_similarity: bool = True,
        match_color: bool = True,
        pose_weight: float = 0.7,
        gender_weight: float = 0.225,
        emotion_weight: float = 0.15,
        face_similarity_weight: float = 0.15,
        color_weight: float = 0.15,
    ):
        self._max_angle_difference = max_angle_difference_deg
        self._count_penalty_weight = count_penalty_weight
        self._match_gender = match_gender
        self._match_emotion = match_facial_expression
        self._match_face_similarity = match_face_similarity
        self._match_color = match_color
        self._pose_weight = pose_weight
        self._gender_weight = gender_weight
        self._emotion_weight = emotion_weight
        self._face_similarity_weight = face_similarity_weight
        self._color_weight = color_weight

    def compare_parts(self, features_a: PoseFeatures, features_b: PoseFeatures) -> dict[BodyPart, float | None]:
        """Per-body-part similarity in [0, 1]; None where the part isn't comparable in both poses."""
        similarity: dict[BodyPart, float | None] = {}
        for part in BodyPart:
            angle_a, angle_b = features_a.get(part), features_b.get(part)
            if angle_a is None or angle_b is None:
                similarity[part] = None
                continue
            difference = angular_difference(angle_a, angle_b)
            similarity[part] = max(0.0, 1.0 - difference / self._max_angle_difference)
        return similarity

    def person_distance(self, features_a: PoseFeatures, features_b: PoseFeatures) -> float:
        """Pure pose distance: average dissimilarity over parts visible in both poses; 1.0 (max) if none overlap."""
        comparable = [s for s in self.compare_parts(features_a, features_b).values() if s is not None]
        if not comparable:
            return 1.0
        return 1.0 - sum(comparable) / len(comparable)

    def combined_distance(self, pose_a: PersonPose, pose_b: PersonPose) -> float:
        """Pose distance blended with optional gender/facial-expression/face-similarity/color
        distance, pose-weighted as the dominant signal. A disabled or unavailable signal (no
        face/mask, dependency missing) is simply left out and the remaining weights
        renormalized - so with all secondary signals off or unavailable, this is identical to
        `person_distance`.
        """
        components = [(self.person_distance(pose_a.features, pose_b.features), self._pose_weight)]

        if self._match_gender:
            gender_distance = _distribution_distance(pose_a.attributes.gender_scores, pose_b.attributes.gender_scores)
            if gender_distance is not None:
                components.append((gender_distance, self._gender_weight))

        if self._match_emotion:
            emotion_distance = _distribution_distance(
                pose_a.attributes.emotion_scores, pose_b.attributes.emotion_scores
            )
            if emotion_distance is not None:
                components.append((emotion_distance, self._emotion_weight))

        if self._match_face_similarity:
            face_distance = _embedding_distance(pose_a.attributes.face_embedding, pose_b.attributes.face_embedding)
            if face_distance is not None:
                components.append((face_distance, self._face_similarity_weight))

        if self._match_color:
            color_distance = _palette_distance(pose_a.attributes.color_palette, pose_b.attributes.color_palette)
            if color_distance is not None:
                components.append((color_distance, self._color_weight))

        total_weight = sum(weight for _, weight in components)
        if total_weight <= 0:
            return 1.0
        return sum(distance * weight for distance, weight in components) / total_weight

    def match_scene(self, camera_poses: list[PersonPose], reference_poses: list[PersonPose]) -> SceneMatch:
        """Optimally assigns camera people to reference people (Hungarian algorithm) and scores the scene."""
        if not camera_poses or not reference_poses:
            return SceneMatch(total_score=math.inf)

        cost = np.array([[self.combined_distance(cp, rp) for rp in reference_poses] for cp in camera_poses])
        row_indices, col_indices = linear_sum_assignment(cost)
        assignments = [
            PersonMatch(
                camera_index=int(row),
                reference_index=int(col),
                part_similarity=self.compare_parts(camera_poses[row].features, reference_poses[col].features),
            )
            for row, col in zip(row_indices, col_indices)
        ]
        mean_cost = float(cost[row_indices, col_indices].mean())
        count_penalty = abs(len(camera_poses) - len(reference_poses)) * self._count_penalty_weight
        return SceneMatch(total_score=mean_cost + count_penalty, assignments=assignments)
