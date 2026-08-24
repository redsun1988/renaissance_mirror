"""Central configuration for the Renaissance Pose Mirror application."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    # Camera
    camera_index: int = 0
    frame_width: int | None = 1280
    frame_height: int | None = 720
    mirror_preview: bool = True

    # Models
    pose_model_path: str = "yolo11n-pose.pt"
    seg_model_path: str = "yolo11n-seg.pt"
    device: str = "auto"  # "auto", "cpu", or a CUDA device string like "cuda:0"

    # Detection thresholds
    detection_confidence_threshold: float = 0.4
    keypoint_confidence_threshold: float = 0.5
    mask_iou_threshold: float = 0.3

    # Pose matching
    max_angle_difference_deg: float = 90.0
    reference_count_penalty_weight: float = 0.15
    analysis_interval_seconds: float = 1.0

    # Optional gender/facial-expression/face-similarity/color matching, blended into the pose
    # match at a much lower weight each (pose always stays dominant). Gender/emotion/face need
    # `pip install deepface` (see requirements-optional.txt) - silently falls back to pose-only
    # matching if it's missing. Color needs no extra dependency (just the segmentation mask).
    # Face similarity and color are both weighted the same as facial expression by default;
    # gender is weighted 50% higher than the rest, per request.
    match_gender: bool = True
    match_facial_expression: bool = True
    match_face_similarity: bool = True
    match_color: bool = True
    pose_match_weight: float = 0.7
    gender_match_weight: float = 0.225  # 0.15 + 50%
    emotion_match_weight: float = 0.15
    face_similarity_match_weight: float = 0.15
    color_match_weight: float = 0.15
    face_crop_margin_ratio: float = 0.6
    color_palette_size: int = 4  # dominant colors extracted per person (3-5 is the sweet spot)

    # Persistent LRU cache of precomputed reference-image data (see reference_cache.py) - avoids
    # re-running detection on every reference image on every startup.
    reference_cache_dir: Path = Path(".cache") / "references"
    reference_cache_capacity: int = 500

    # Zoom-and-refine: re-detects each person on a tight, upscaled crop around them, recovering
    # keypoints that were too small/low-confidence in the full frame. Only ever improves a
    # keypoint's confidence, never worsens it. That same crop is also what's shown as the
    # "Camera" panel of the SPACE collage, instead of the full frame.
    refine_person_crops: bool = True
    crop_refine_margin_ratio: float = 0.25
    crop_refine_target_size: int = 640
    crop_refine_min_match_iou: float = 0.3

    # Paths
    references_dir: Path = Path("references")
    output_dir: Path = Path("output")

    # Live overlay
    contour_thickness: int = 4
    unknown_part_color: tuple[int, int, int] = (140, 140, 140)  # gray, for body parts not currently comparable

    # Collage
    collage_layout: str = "horizontal"  # "horizontal" (side by side) or "vertical" (stacked)
    collage_panel_height: int = 720  # panel height used for "horizontal" layout
    collage_panel_width: int = 960  # panel width used for "vertical" layout
    reference_crop_padding_ratio: float = 0.18  # 0.12 + 50%
    collage_background_color: tuple[int, int, int] = (24, 24, 24)

    # The saved PNG always keeps full resolution; these only cap the on-screen preview window,
    # since a wide/tall collage can otherwise open larger than the screen and get clipped.
    collage_fit_preview_to_screen: bool = True
    collage_max_preview_width: int = 1600
    collage_max_preview_height: int = 900

    window_name: str = "Renaissance Pose Mirror"

    def resolve_device(self) -> str:
        """Resolves 'auto' to an actual torch device string, at the last possible moment."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
