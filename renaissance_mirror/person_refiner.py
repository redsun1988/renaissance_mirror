"""Zoom-and-refine: re-detects each person on a tight, upscaled crop around them.

A person who is small or far from the camera often has several keypoints
whose confidence falls just below the threshold, even though the joint is
clearly visible - the model simply has too few pixels to be sure. Cropping
tightly around the person and upscaling before re-running detection gives
the model a much larger, cleaner view of exactly that person, which tends to
recover those borderline keypoints (and a cleaner mask) without touching
anything else. It can only help: the refined keypoint is kept only when it
is *more* confident than the original.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .geometry import Keypoint, bbox_iou
from .person import BoundingBox, DetectedPerson
from .pose_model import PersonDetector


@dataclass(frozen=True)
class _CropTransform:
    """Maps coordinates from the resized crop back into the original full-frame pixel space."""

    offset_x: float
    offset_y: float
    scale: float  # crop_pixels = (frame_pixels - offset) * scale

    def to_frame(self, point: np.ndarray) -> np.ndarray:
        return point / self.scale + np.array([self.offset_x, self.offset_y])


class PersonRefiner:
    """Re-runs pose+segmentation on a zoomed-in crop around each coarsely detected person."""

    def __init__(
        self,
        detector: PersonDetector,
        margin_ratio: float = 0.25,
        target_size: int = 640,
        min_match_iou: float = 0.3,
    ):
        self._detector = detector
        self._margin_ratio = margin_ratio
        self._target_size = target_size
        self._min_match_iou = min_match_iou

    def refine(self, frame: np.ndarray, people: list[DetectedPerson]) -> list[DetectedPerson]:
        return [self._refine_one(frame, person) for person in people]

    def _refine_one(self, frame: np.ndarray, person: DetectedPerson) -> DetectedPerson:
        crop_region = self._expand_bbox(person.bbox, frame.shape[:2])
        crop_image, transform = self._extract_crop(frame, crop_region)
        if crop_image is None:
            return replace(person, crop_region=crop_region)

        candidates = self._detector.detect(crop_image)
        best_candidate = self._best_match(candidates, person.bbox, transform)
        if best_candidate is None:
            return replace(person, crop_region=crop_region)

        refined = self._to_frame_space(best_candidate, transform, frame.shape[:2])
        merged = self._merge(person, refined)
        return replace(merged, crop_region=crop_region)

    def _expand_bbox(self, bbox: BoundingBox, frame_shape: tuple[int, int]) -> BoundingBox:
        x0, y0, x1, y1 = bbox
        pad_x, pad_y = (x1 - x0) * self._margin_ratio, (y1 - y0) * self._margin_ratio
        frame_height, frame_width = frame_shape
        return (
            max(0.0, x0 - pad_x),
            max(0.0, y0 - pad_y),
            min(float(frame_width), x1 + pad_x),
            min(float(frame_height), y1 + pad_y),
        )

    def _extract_crop(
        self, frame: np.ndarray, bbox: BoundingBox
    ) -> tuple[np.ndarray | None, _CropTransform | None]:
        x0, y0, x1, y1 = (int(v) for v in bbox)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None, None

        crop = frame[y0:y1, x0:x1]
        crop_height, crop_width = crop.shape[:2]
        scale = max(1.0, self._target_size / max(crop_height, crop_width))  # only ever zoom in, never out
        resized = cv2.resize(crop, (max(1, int(crop_width * scale)), max(1, int(crop_height * scale))))
        return resized, _CropTransform(offset_x=x0, offset_y=y0, scale=scale)

    def _best_match(
        self, candidates: list[DetectedPerson], original_bbox: BoundingBox, transform: _CropTransform
    ) -> DetectedPerson | None:
        """Picks whichever re-detected candidate best corresponds to the person we zoomed in on.

        A tight crop usually contains only that one person, but nearby people or noise can leak
        in - IoU against the original (full-frame) bbox disambiguates which candidate is "them".
        """
        best, best_iou = None, 0.0
        for candidate in candidates:
            candidate_bbox_in_frame = self._bbox_to_frame(candidate.bbox, transform)
            iou = bbox_iou(candidate_bbox_in_frame, original_bbox)
            if iou > best_iou:
                best, best_iou = candidate, iou
        return best if best_iou >= self._min_match_iou else None

    @staticmethod
    def _bbox_to_frame(bbox: BoundingBox, transform: _CropTransform) -> BoundingBox:
        x0, y0 = transform.to_frame(np.array([bbox[0], bbox[1]]))
        x1, y1 = transform.to_frame(np.array([bbox[2], bbox[3]]))
        return float(x0), float(y0), float(x1), float(y1)

    def _to_frame_space(
        self, candidate: DetectedPerson, transform: _CropTransform, frame_shape: tuple[int, int]
    ) -> DetectedPerson:
        keypoints = {}
        for name, keypoint in candidate.keypoints.items():
            x, y = transform.to_frame(np.array([keypoint.x, keypoint.y]))
            keypoints[name] = Keypoint(x=float(x), y=float(y), confidence=keypoint.confidence)

        mask = None
        if candidate.mask is not None:
            mask = self._mask_to_frame(candidate.mask, transform, frame_shape)

        return DetectedPerson(keypoints=keypoints, bbox=self._bbox_to_frame(candidate.bbox, transform), mask=mask)

    @staticmethod
    def _mask_to_frame(crop_mask: np.ndarray, transform: _CropTransform, frame_shape: tuple[int, int]) -> np.ndarray:
        crop_height, crop_width = crop_mask.shape
        original_width = max(1, int(round(crop_width / transform.scale)))
        original_height = max(1, int(round(crop_height / transform.scale)))
        shrunk = cv2.resize(
            crop_mask.astype(np.uint8), (original_width, original_height), interpolation=cv2.INTER_NEAREST
        )

        frame_height, frame_width = frame_shape
        full_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        x0, y0 = int(transform.offset_x), int(transform.offset_y)
        x1, y1 = min(frame_width, x0 + original_width), min(frame_height, y0 + original_height)
        full_mask[y0:y1, x0:x1] = shrunk[: y1 - y0, : x1 - x0]
        return full_mask.astype(bool)

    @staticmethod
    def _merge(coarse: DetectedPerson, refined: DetectedPerson) -> DetectedPerson:
        """Keeps whichever keypoint (coarse or refined) is more confident, part by part."""
        keypoints = {}
        for name, coarse_keypoint in coarse.keypoints.items():
            refined_keypoint = refined.keypoints.get(name)
            better = (
                refined_keypoint
                if refined_keypoint is not None and refined_keypoint.confidence > coarse_keypoint.confidence
                else coarse_keypoint
            )
            keypoints[name] = better
        mask = refined.mask if refined.mask is not None else coarse.mask
        return DetectedPerson(keypoints=keypoints, bbox=refined.bbox, mask=mask)
