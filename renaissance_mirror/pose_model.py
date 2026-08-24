"""Thin wrappers around the two YOLO11 task models, fused into one per-person detection.

YOLO11 does not ship a single model that outputs both pose keypoints and
instance masks - `*-pose.pt` and `*-seg.pt` are separate task heads. We run
both and associate their detections by bounding-box IoU. This doubles
inference cost per analysis cycle, which is acceptable because heavy
analysis only runs a few times a second (see `worker.BackgroundAnalyzer`).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from .geometry import COCO_KEYPOINT_NAMES, Keypoint, bbox_iou
from .person import BoundingBox, DetectedPerson


@dataclass
class _RawPoseDetection:
    bbox: BoundingBox
    keypoints: dict[str, Keypoint]


@dataclass
class _RawSegDetection:
    bbox: BoundingBox
    mask: np.ndarray  # boolean, full image resolution


class PoseEstimator:
    """Runs a YOLO11 `*-pose` model and returns per-person keypoints."""

    def __init__(self, model_path: str, device: str, confidence_threshold: float):
        self._model = YOLO(model_path)
        self._device = device
        self._confidence_threshold = confidence_threshold

    def infer(self, frame: np.ndarray) -> list[_RawPoseDetection]:
        result = self._model.predict(
            frame, device=self._device, conf=self._confidence_threshold, verbose=False
        )[0]
        if result.boxes is None or result.keypoints is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        points = result.keypoints.xy.cpu().numpy()
        confidences = result.keypoints.conf
        confidences = confidences.cpu().numpy() if confidences is not None else np.ones(points.shape[:2])

        detections = []
        for box, person_points, person_confidences in zip(boxes, points, confidences):
            keypoints = {
                name: Keypoint(float(x), float(y), float(conf))
                for name, (x, y), conf in zip(COCO_KEYPOINT_NAMES, person_points, person_confidences)
            }
            detections.append(_RawPoseDetection(bbox=tuple(box.tolist()), keypoints=keypoints))
        return detections


class InstanceSegmenter:
    """Runs a YOLO11 `*-seg` model, restricted to the person class, and rasterizes its masks."""

    PERSON_CLASS_ID = 0

    def __init__(self, model_path: str, device: str, confidence_threshold: float):
        self._model = YOLO(model_path)
        self._device = device
        self._confidence_threshold = confidence_threshold

    def infer(self, frame: np.ndarray) -> list[_RawSegDetection]:
        result = self._model.predict(
            frame,
            device=self._device,
            conf=self._confidence_threshold,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
        )[0]
        if result.masks is None or result.boxes is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        height, width = frame.shape[:2]

        detections = []
        for box, polygon in zip(boxes, result.masks.xy):
            mask = np.zeros((height, width), dtype=np.uint8)
            if len(polygon) >= 3:
                cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
            detections.append(_RawSegDetection(bbox=tuple(box.tolist()), mask=mask.astype(bool)))
        return detections


class PersonDetector:
    """Fuses pose and segmentation detections into complete `DetectedPerson` objects by IoU."""

    def __init__(self, pose_estimator: PoseEstimator, segmenter: InstanceSegmenter, min_iou: float = 0.3):
        self._pose_estimator = pose_estimator
        self._segmenter = segmenter
        self._min_iou = min_iou

    def detect(self, frame: np.ndarray) -> list[DetectedPerson]:
        pose_detections = self._pose_estimator.infer(frame)
        seg_detections = self._segmenter.infer(frame)

        matched_seg_indices: set[int] = set()
        people = []
        for pose_detection in pose_detections:
            best_index, best_iou = -1, 0.0
            for index, seg_detection in enumerate(seg_detections):
                if index in matched_seg_indices:
                    continue
                iou = bbox_iou(pose_detection.bbox, seg_detection.bbox)
                if iou > best_iou:
                    best_index, best_iou = index, iou

            mask = None
            if best_index >= 0 and best_iou >= self._min_iou:
                mask = seg_detections[best_index].mask
                matched_seg_indices.add(best_index)

            people.append(DetectedPerson(keypoints=pose_detection.keypoints, bbox=pose_detection.bbox, mask=mask))
        return people
