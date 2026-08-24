"""Builds the 'camera vs. reference' collage saved on SPACE."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .body_parts import BODY_PART_KEYPOINTS
from .config import AppConfig
from .drawing import draw_label
from .person import DetectedPerson
from .worker import AnalysisResult


class CollageBuilder:
    """Composes a clean (no contour overlay) camera panel next to a matching reference panel.

    Both panels are cropped in a matching spirit: the camera panel to the zoom-refine region
    around the detected person(s) (see `person_refiner.PersonRefiner`), the reference panel to
    the body-part region visible in the camera. Layout ("horizontal" side-by-side or "vertical"
    stacked) is configurable because the two panels can end up with very different aspect ratios
    - a tightly cropped pairing can produce a collage far wider (or taller) than the screen.
    """

    def __init__(self, config: AppConfig):
        self._layout = config.collage_layout
        self._panel_height = config.collage_panel_height
        self._panel_width = config.collage_panel_width
        self._padding_ratio = config.reference_crop_padding_ratio
        self._background_color = config.collage_background_color
        self._confidence_threshold = config.keypoint_confidence_threshold
        self._fit_preview_to_screen = config.collage_fit_preview_to_screen
        self._max_preview_width = config.collage_max_preview_width
        self._max_preview_height = config.collage_max_preview_height

    def build(self, camera_frame: np.ndarray, analysis: AnalysisResult | None) -> np.ndarray:
        """Builds the collage at full resolution - always the version that should be saved to disk."""
        camera_panel = self._camera_panel(camera_frame, analysis)
        reference_panel = self._reference_panel(analysis)
        reference_label = analysis.reference.name if analysis and analysis.reference else "No match"

        if self._layout == "vertical":
            return self._compose_vertical(camera_panel, reference_panel, reference_label)
        return self._compose_horizontal(camera_panel, reference_panel, reference_label)

    def fit_for_display(self, collage: np.ndarray) -> np.ndarray:
        """Scales a copy down to fit the configured preview bounds; never touches the saved file."""
        if not self._fit_preview_to_screen:
            return collage
        height, width = collage.shape[:2]
        scale = min(self._max_preview_width / width, self._max_preview_height / height, 1.0)
        if scale >= 1.0:
            return collage
        return cv2.resize(collage, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)

    def save(self, collage: np.ndarray, output_dir: Path, source_name: str | None = None) -> Path:
        """Saves the collage; `source_name` (e.g. a batch-mode photo's stem) makes the output
        filename traceable back to its source instead of just a timestamp."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        if source_name:
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in source_name)
            filename = f"collage_{safe_name}_{timestamp}.png"
        else:
            filename = f"collage_{timestamp}.png"
        path = output_dir / filename
        cv2.imwrite(str(path), collage)
        return path

    def _compose_horizontal(self, left_source: np.ndarray, right_source: np.ndarray, reference_label: str) -> np.ndarray:
        left = self._resize_to_height(left_source, self._panel_height)
        right = self._resize_to_height(right_source, self._panel_height)
        divider = np.full((self._panel_height, 4, 3), self._background_color, dtype=np.uint8)
        collage = np.hstack([left, divider, right])

        draw_label(collage, "Camera", (16, 36))
        draw_label(collage, reference_label, (left.shape[1] + divider.shape[1] + 16, 36))
        return collage

    def _compose_vertical(self, top_source: np.ndarray, bottom_source: np.ndarray, reference_label: str) -> np.ndarray:
        top = self._resize_to_width(top_source, self._panel_width)
        bottom = self._resize_to_width(bottom_source, self._panel_width)
        divider = np.full((4, self._panel_width, 3), self._background_color, dtype=np.uint8)
        collage = np.vstack([top, divider, bottom])

        draw_label(collage, "Camera", (16, 36))
        draw_label(collage, reference_label, (16, top.shape[0] + divider.shape[0] + 36))
        return collage

    def _camera_panel(self, camera_frame: np.ndarray, analysis: AnalysisResult | None) -> np.ndarray:
        if analysis is None or analysis.match is None:
            return camera_frame
        crop = self._crop_camera(camera_frame, analysis)
        return crop if crop is not None else camera_frame

    def _crop_camera(self, camera_frame: np.ndarray, analysis: AnalysisResult) -> np.ndarray | None:
        """Crops to the union of the zoom-refine regions of every matched person (see
        `person_refiner.PersonRefiner`), so the camera panel is framed about as tightly as the
        reference crop next to it. Falls back to the full frame when refinement is disabled or
        didn't record a region for anyone matched."""
        boxes = [
            analysis.camera_poses[match.camera_index].person.crop_region for match in analysis.match.assignments
        ]
        boxes = [box for box in boxes if box is not None]
        if not boxes:
            return None

        x0 = min(box[0] for box in boxes)
        y0 = min(box[1] for box in boxes)
        x1 = max(box[2] for box in boxes)
        y1 = max(box[3] for box in boxes)

        height, width = camera_frame.shape[:2]
        x0, y0 = int(max(0, x0)), int(max(0, y0))
        x1, y1 = int(min(width, x1)), int(min(height, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        return camera_frame[y0:y1, x0:x1]

    def _reference_panel(self, analysis: AnalysisResult | None) -> np.ndarray:
        if analysis is None or analysis.reference is None or analysis.match is None:
            return self._placeholder("No reference match yet")
        crop = self._crop_reference(analysis)
        return crop if crop is not None else analysis.reference.image_bgr

    def _crop_reference(self, analysis: AnalysisResult) -> np.ndarray | None:
        """Crops the reference to the union of body-part regions visible in the camera frame."""
        reference = analysis.reference
        boxes = []
        for match in analysis.match.assignments:
            camera_pose = analysis.camera_poses[match.camera_index]
            reference_pose = reference.people[match.reference_index]
            visible_parts = [part for part, angle in camera_pose.features.items() if angle is not None]
            box = self._parts_bounding_box(reference_pose.person, visible_parts)
            if box is not None:
                boxes.append(box)
        if not boxes:
            return None

        x0 = min(box[0] for box in boxes)
        y0 = min(box[1] for box in boxes)
        x1 = max(box[2] for box in boxes)
        y1 = max(box[3] for box in boxes)

        height, width = reference.image_bgr.shape[:2]
        pad_x = (x1 - x0) * self._padding_ratio
        pad_y = (y1 - y0) * self._padding_ratio
        x0 = int(max(0, x0 - pad_x))
        y0 = int(max(0, y0 - pad_y))
        x1 = int(min(width, x1 + pad_x))
        y1 = int(min(height, y1 + pad_y))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        return reference.image_bgr[y0:y1, x0:x1]

    def _parts_bounding_box(
        self, reference_person: DetectedPerson, visible_parts: list
    ) -> tuple[float, float, float, float] | None:
        points = []
        for part in visible_parts:
            for keypoint_name in BODY_PART_KEYPOINTS[part]:
                point = reference_person.visible_point(keypoint_name, self._confidence_threshold)
                if point is not None:
                    points.append(point)
        if not points:
            return None
        stacked = np.array(points)
        return (
            float(stacked[:, 0].min()),
            float(stacked[:, 1].min()),
            float(stacked[:, 0].max()),
            float(stacked[:, 1].max()),
        )

    @staticmethod
    def _resize_to_height(image: np.ndarray, target_height: int) -> np.ndarray:
        height, width = image.shape[:2]
        if height == target_height:
            return image
        scale = target_height / height
        return cv2.resize(image, (max(1, int(width * scale)), target_height))

    @staticmethod
    def _resize_to_width(image: np.ndarray, target_width: int) -> np.ndarray:
        height, width = image.shape[:2]
        if width == target_width:
            return image
        scale = target_width / width
        return cv2.resize(image, (target_width, max(1, int(height * scale))))

    def _placeholder(self, message: str) -> np.ndarray:
        size = self._panel_height if self._layout != "vertical" else self._panel_width
        panel = np.full((size, size, 3), self._background_color, dtype=np.uint8)
        draw_label(panel, message, (24, size // 2))
        return panel
