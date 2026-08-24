"""Body-part taxonomy: the shared vocabulary for pose comparison and contour coloring."""
from __future__ import annotations

from enum import Enum

import numpy as np

from .geometry import Keypoint


class BodyPart(Enum):
    """A coarse body region, small enough to have one meaningful pose angle each."""

    HEAD = "head"
    TORSO = "torso"
    LEFT_UPPER_ARM = "left_upper_arm"
    LEFT_LOWER_ARM = "left_lower_arm"
    RIGHT_UPPER_ARM = "right_upper_arm"
    RIGHT_LOWER_ARM = "right_lower_arm"
    LEFT_UPPER_LEG = "left_upper_leg"
    LEFT_LOWER_LEG = "left_lower_leg"
    RIGHT_UPPER_LEG = "right_upper_leg"
    RIGHT_LOWER_LEG = "right_lower_leg"


# Literal COCO keypoints belonging to each part — used to locate a part inside a reference image
# (as opposed to `build_bone_segments` below, which also uses derived center points).
BODY_PART_KEYPOINTS: dict[BodyPart, tuple[str, ...]] = {
    BodyPart.HEAD: ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder"),
    BodyPart.TORSO: ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
    BodyPart.LEFT_UPPER_ARM: ("left_shoulder", "left_elbow"),
    BodyPart.LEFT_LOWER_ARM: ("left_elbow", "left_wrist"),
    BodyPart.RIGHT_UPPER_ARM: ("right_shoulder", "right_elbow"),
    BodyPart.RIGHT_LOWER_ARM: ("right_elbow", "right_wrist"),
    BodyPart.LEFT_UPPER_LEG: ("left_hip", "left_knee"),
    BodyPart.LEFT_LOWER_LEG: ("left_knee", "left_ankle"),
    BodyPart.RIGHT_UPPER_LEG: ("right_hip", "right_knee"),
    BodyPart.RIGHT_LOWER_LEG: ("right_knee", "right_ankle"),
}

_HEAD_KEYPOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")


def build_bone_segments(
    keypoints: dict[str, Keypoint], confidence_threshold: float
) -> dict[BodyPart, list[tuple[np.ndarray, np.ndarray]]]:
    """Builds the line segments used to assign segmentation-contour points to body parts.

    Head and torso use derived center points (not raw keypoints) so the whole
    head/neck/trunk area of the silhouette gets attributed sensibly, rather
    than only the thin lines between individual facial keypoints.
    A part is entirely absent from the result if none of its endpoints are
    visible, which is how "not in frame" keypoints get ignored downstream.
    """

    def resolve(name: str) -> np.ndarray | None:
        keypoint = keypoints.get(name)
        if keypoint is None or keypoint.confidence < confidence_threshold:
            return None
        return np.array([keypoint.x, keypoint.y], dtype=np.float64)

    def midpoint(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
        return None if a is None or b is None else (a + b) / 2.0

    left_shoulder, right_shoulder = resolve("left_shoulder"), resolve("right_shoulder")
    left_hip, right_hip = resolve("left_hip"), resolve("right_hip")
    head_points = [p for p in (resolve(name) for name in _HEAD_KEYPOINTS) if p is not None]

    shoulder_center = midpoint(left_shoulder, right_shoulder)
    hip_center = midpoint(left_hip, right_hip)
    head_center = np.mean(head_points, axis=0) if head_points else None

    segments: dict[BodyPart, list[tuple[np.ndarray, np.ndarray]]] = {}

    def add(part: BodyPart, a: np.ndarray | None, b: np.ndarray | None) -> None:
        if a is not None and b is not None:
            segments.setdefault(part, []).append((a, b))

    add(BodyPart.HEAD, head_center, shoulder_center)
    add(BodyPart.TORSO, left_shoulder, right_shoulder)
    add(BodyPart.TORSO, right_shoulder, right_hip)
    add(BodyPart.TORSO, right_hip, left_hip)
    add(BodyPart.TORSO, left_hip, left_shoulder)
    add(BodyPart.LEFT_UPPER_ARM, left_shoulder, resolve("left_elbow"))
    add(BodyPart.LEFT_LOWER_ARM, resolve("left_elbow"), resolve("left_wrist"))
    add(BodyPart.RIGHT_UPPER_ARM, right_shoulder, resolve("right_elbow"))
    add(BodyPart.RIGHT_LOWER_ARM, resolve("right_elbow"), resolve("right_wrist"))
    add(BodyPart.LEFT_UPPER_LEG, left_hip, resolve("left_knee"))
    add(BodyPart.LEFT_LOWER_LEG, resolve("left_knee"), resolve("left_ankle"))
    add(BodyPart.RIGHT_UPPER_LEG, right_hip, resolve("right_knee"))
    add(BodyPart.RIGHT_LOWER_LEG, resolve("right_knee"), resolve("right_ankle"))
    return segments
