"""Paints a person's segmentation contour, colored per body part by pose similarity."""
from __future__ import annotations

import cv2
import numpy as np

from .body_parts import BodyPart, build_bone_segments
from .config import AppConfig
from .person import DetectedPerson

_RED = np.array([0, 0, 255], dtype=np.float64)
_YELLOW = np.array([0, 255, 255], dtype=np.float64)
_GREEN = np.array([0, 255, 0], dtype=np.float64)


def similarity_to_color(similarity: float) -> tuple[int, int, int]:
    """Maps similarity in [0, 1] to a red -> yellow -> green BGR color."""
    t = float(np.clip(similarity, 0.0, 1.0))
    if t < 0.5:
        color = _RED + (_YELLOW - _RED) * (t / 0.5)
    else:
        color = _YELLOW + (_GREEN - _YELLOW) * ((t - 0.5) / 0.5)
    return int(color[0]), int(color[1]), int(color[2])


class ContourPainter:
    """Draws each visible body part of a person's mask contour in its similarity color."""

    def __init__(self, config: AppConfig):
        self._confidence_threshold = config.keypoint_confidence_threshold
        self._thickness = config.contour_thickness
        self._unknown_color = config.unknown_part_color

    def paint(self, frame: np.ndarray, person: DetectedPerson, part_similarity: dict[BodyPart, float | None]) -> None:
        """Draws directly onto `frame`; does nothing if the person has no segmentation mask."""
        if person.mask is None:
            return
        contour = self._largest_contour(person.mask)
        if contour is None:
            return

        bone_segments = build_bone_segments(person.keypoints, self._confidence_threshold)
        starts, ends, parts = self._flatten_segments(bone_segments)
        if not parts:
            cv2.polylines(frame, [contour], True, self._unknown_color, self._thickness)
            return

        nearest = self._nearest_part_indices(contour.astype(np.float64), starts, ends)
        point_parts = [parts[i] for i in nearest]
        self._draw_runs(frame, contour, point_parts, part_similarity)

    @staticmethod
    def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea).reshape(-1, 2)

    @staticmethod
    def _flatten_segments(
        bone_segments: dict[BodyPart, list[tuple[np.ndarray, np.ndarray]]]
    ) -> tuple[np.ndarray, np.ndarray, list[BodyPart]]:
        starts, ends, parts = [], [], []
        for part, segments in bone_segments.items():
            for start, end in segments:
                starts.append(start)
                ends.append(end)
                parts.append(part)
        return np.array(starts), np.array(ends), parts

    @staticmethod
    def _nearest_part_indices(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Vectorized nearest-line-segment lookup for every contour point at once."""
        direction = ends - starts
        length_sq = np.clip(np.sum(direction**2, axis=1), 1e-9, None)
        diff = points[:, None, :] - starts[None, :, :]
        t = np.clip(np.sum(diff * direction[None, :, :], axis=2) / length_sq[None, :], 0.0, 1.0)
        projection = starts[None, :, :] + t[:, :, None] * direction[None, :, :]
        distances = np.linalg.norm(points[:, None, :] - projection, axis=2)
        return np.argmin(distances, axis=1)

    def _draw_runs(
        self,
        frame: np.ndarray,
        contour: np.ndarray,
        point_parts: list[BodyPart],
        part_similarity: dict[BodyPart, float | None],
    ) -> None:
        """Draws contiguous runs of the same body part as one polyline, colored by its similarity."""
        count = len(point_parts)
        start = 0
        for i in range(1, count + 1):
            if i == count or point_parts[i] != point_parts[start]:
                run = contour[start:i]
                if len(run) >= 2:
                    similarity = part_similarity.get(point_parts[start])
                    color = self._unknown_color if similarity is None else similarity_to_color(similarity)
                    cv2.polylines(frame, [run], False, color, self._thickness)
                start = i
