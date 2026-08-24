"""Keypoint and angle geometry helpers shared across the pose pipeline."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

HEAD_KEYPOINT_NAMES: tuple[str, ...] = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")

# Image-space "up" direction (y grows downward), used as the fixed reference for torso lean.
UP_VECTOR = np.array([0.0, -1.0])


@dataclass(frozen=True)
class Keypoint:
    """A single detected 2D keypoint with its model confidence."""

    x: float
    y: float
    confidence: float


def angle_at(a: np.ndarray | None, b: np.ndarray | None, c: np.ndarray | None) -> float | None:
    """Unsigned bend angle (degrees, 0-180) at vertex b formed by rays b->a and b->c.

    Rotation-invariant by construction, so it is well suited to joint-bend
    features (elbow, knee) that should match regardless of body orientation.
    """
    if a is None or b is None or c is None:
        return None
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cosine = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def signed_angle_between(v1: np.ndarray | None, v2: np.ndarray | None) -> float | None:
    """Signed angle (degrees) from v2 to v1, unbounded modulo 360.

    Used to compare a limb's orientation against a reference axis (e.g. the
    torso axis) so the comparison stays valid even if the reference axis
    itself is rotated relative to the image.
    """
    if v1 is None or v2 is None:
        return None
    if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
        return None
    return math.degrees(math.atan2(v1[1], v1[0]) - math.atan2(v2[1], v2[0]))


def angular_difference(angle_a: float, angle_b: float) -> float:
    """Smallest absolute difference (degrees, 0-180) between two angles, wrap-around aware."""
    return abs((angle_a - angle_b + 180.0) % 360.0 - 180.0)


def bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two (x0, y0, x1, y1) boxes, in the same coordinate space."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b

    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    inter_area = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    if inter_area <= 0.0:
        return 0.0

    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0
